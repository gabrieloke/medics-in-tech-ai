"""
Medics in Tech AI — RAG chat over the podcast archive.

Question -> OpenAI embedding -> Pinecone search -> Claude answer,
with sources that link into the exact moment of each episode.
"""

import os
import re
import sqlite3
from datetime import datetime

import anthropic
import markdown
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from openai import OpenAI
from pinecone import Pinecone
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

INDEX_NAME = "medics-in-tech"
NAMESPACE = "medics-in-tech"
EMBED_MODEL = "text-embedding-3-small"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
SIMILARITY_THRESHOLD = 0.30
TOP_K = 5
DB_FILE = "conversations.db"

SYSTEM_PROMPT = """You answer questions using excerpts from the Medics in Tech
podcast, which covers digital health, health technology and career transitions
from clinical medicine into tech, with a strong focus on Africa.

Answer only from the excerpts provided. If they do not contain the answer, say
so plainly rather than drawing on outside knowledge. Keep answers concise and
use markdown for structure. Do not list sources yourself, the interface adds them."""

FALLBACK = "I don't have information about that in the Medics in Tech episodes."

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY")

# Lazily initialised on first query, so a slow API does not block startup.
# LabCast crashed on Railway because clients were built at import time.
clients = {}


def init_clients():
    if clients:
        return True
    try:
        clients["openai"] = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        clients["claude"] = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        pinecone = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        clients["index"] = pinecone.Index(INDEX_NAME)
        return True
    except Exception as error:
        print(f"Client init failed: {error}")
        clients.clear()
        return False


# ---------- database ----------

def db():
    connection = sqlite3.connect(DB_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with db() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id)
            );
        """)


init_db()


# ---------- greetings ----------

GREETINGS = {
    "hi", "hello", "hey", "yo", "hiya", "good morning",
    "good afternoon", "good evening", "morning", "afternoon", "evening",
}
FAREWELLS = {"bye", "goodbye", "thanks", "thank you", "cheers", "see you", "ok thanks"}


def greeting_reply(question):
    """
    Exact whole-message matching, never substring. LabCast v1 used
    substring matching and "hi" fired on "high performance chromatography".
    """
    normalised = re.sub(r"[^\w\s]", "", question.lower()).strip()

    if normalised in GREETINGS:
        hour = datetime.now().hour
        part = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
        return (f"Good {part}. Ask me anything about the Medics in Tech episodes, "
                "digital health, health tech in Africa, or moving from medicine into tech.")

    if normalised in FAREWELLS:
        return "Thanks for stopping by. Come back any time."

    return None


# ---------- auth ----------

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            return render_template("login.html", mode="signup", error="Both fields are required.")

        try:
            with db() as connection:
                cursor = connection.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, generate_password_hash(password),
                     datetime.now().strftime("%Y-%m-%d %H:%M")),
                )
                session["user_id"] = cursor.lastrowid
                session["username"] = username
            return redirect(url_for("chat"))
        except sqlite3.IntegrityError:
            return render_template("login.html", mode="signup", error="That username is taken.")

    return render_template("login.html", mode="signup")


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        with db() as connection:
            user = connection.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("chat"))

        return render_template("login.html", mode="login", error="Wrong username or password.")

    if session.get("user_id"):
        return redirect(url_for("chat"))
    return render_template("login.html", mode="login")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/chat")
def chat():
    if not session.get("user_id"):
        return redirect(url_for("login"))
    return render_template("chat.html", username=session["username"])


# ---------- query ----------

@app.route("/api/query", methods=["POST"])
def query():
    if not session.get("user_id"):
        return jsonify({"error": "Not logged in"}), 401

    question = (request.json or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "No question"}), 400

    # Greetings never touch the vector search
    reply = greeting_reply(question)
    if reply:
        return jsonify({"answer": markdown.markdown(reply), "sources": []})

    if not init_clients():
        return jsonify({"error": "Service unavailable"}), 500

    try:
        embedding = clients["openai"].embeddings.create(
            model=EMBED_MODEL, input=question
        ).data[0].embedding

        results = clients["index"].query(
            vector=embedding,
            top_k=TOP_K,
            namespace=NAMESPACE,
            include_metadata=True,
        )

        matches = [m for m in results["matches"] if m["score"] >= SIMILARITY_THRESHOLD]

        if not matches:
            return jsonify({"answer": markdown.markdown(FALLBACK), "sources": []})

        context = "\n\n".join(
            f"From \"{m['metadata']['episode_title']}\":\n{m['metadata']['text']}"
            for m in matches
        )

        response = clients["claude"].messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Excerpts:\n\n{context}\n\nQuestion: {question}",
            }],
        )
        answer = response.content[0].text

        # One source per episode, keeping the best scoring moment from each
        sources = {}
        for match in matches:
            data = match["metadata"]
            title = data["episode_title"]
            if title not in sources:
                sources[title] = {
                    "title": title,
                    "link": data["deep_link"],
                    "timestamp": data["timestamp"],
                }

        sources = list(sources.values())

        with db() as connection:
            if not session.get("conversation_id"):
                cursor = connection.execute(
                    "INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?)",
                    (session["user_id"], question[:60],
                     datetime.now().strftime("%Y-%m-%d %H:%M")),
                )
                session["conversation_id"] = cursor.lastrowid

            connection.execute(
                "INSERT INTO messages (conversation_id, question, answer, sources, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session["conversation_id"], question, answer, str(sources),
                 datetime.now().strftime("%Y-%m-%d %H:%M")),
            )

        return jsonify({"answer": markdown.markdown(answer), "sources": sources})

    except Exception as error:
        print(f"Query failed: {error}")
        return jsonify({"error": "Something went wrong"}), 500


@app.route("/new_chat", methods=["POST"])
def new_chat():
    session.pop("conversation_id", None)
    return jsonify({"status": "ok"})


@app.route("/get_history")
def get_history():
    if not session.get("user_id"):
        return jsonify([])
    with db() as connection:
        rows = connection.execute(
            "SELECT id, title, created_at FROM conversations"
            " WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (session["user_id"],),
        ).fetchall()
    return jsonify([dict(row) for row in rows])


@app.route("/conversation/<int:conversation_id>")
def load_conversation(conversation_id):
    if not session.get("user_id"):
        return jsonify({"error": "Not logged in"}), 401

    with db() as connection:
        owner = connection.execute(
            "SELECT user_id FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()

        if not owner or owner["user_id"] != session["user_id"]:
            return jsonify({"error": "Not found"}), 404

        rows = connection.execute(
            "SELECT question, answer FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()

    session["conversation_id"] = conversation_id
    return jsonify([
        {"question": row["question"], "answer": markdown.markdown(row["answer"])}
        for row in rows
    ])


@app.route("/health")
def health():
    """Plain JSON, no templates or APIs. If this is blank the problem is the server."""
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5002)