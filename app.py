"""
Medics in Tech AI — RAG chat over the podcast archive.

Question -> OpenAI embedding -> Pinecone search -> Claude answer,
with sources that link into the exact moment of each episode.
"""

import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta

import anthropic
import markdown
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, render_template_string, request, session, url_for
from openai import OpenAI
from pinecone import Pinecone
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv()

def env_int(name, default):
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default

# Everything a new client might change is a Railway variable, so a new deployment needs no code changes.
# See CLIENT_SETUP.md for the full list.
APP_NAME = os.getenv("APP_NAME", "Medics in Tech AI")
APP_TAGLINE = os.getenv("APP_TAGLINE", "Ask questions across the podcast archive.")
APP_SUBTITLE = os.getenv("APP_SUBTITLE", "23 episodes")
BRAND_COLOUR = os.getenv("BRAND_COLOUR", "#4a9eff")
WELCOME_TITLE = os.getenv("WELCOME_TITLE", "Ask about the episodes")
WELCOME_TEXT = os.getenv("WELCOME_TEXT", "Digital health, health tech in Africa, moving from medicine into tech.")
SUGGESTED_QUESTIONS = [q.strip() for q in os.getenv(
    "SUGGESTED_QUESTIONS",
    "How can a doctor move into tech?|"
    "What tech skills should medical students learn?|"
    "What is the future of mobile health in Africa?|"
    "How do I find a mentor in health tech?").split("|") if q.strip()]
DATA_CONTROLLER = os.getenv("DATA_CONTROLLER", "Trivesfere CIC")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")

# Spending protection: messages per day (greetings are always answered but still count)
DAILY_LIMIT_USER = env_int("DAILY_LIMIT_USER", 30)
DAILY_LIMIT_GUEST = env_int("DAILY_LIMIT_GUEST", 10)
DAILY_LIMIT_TOTAL = env_int("DAILY_LIMIT_TOTAL", 300)

# Data retention: chats older than this are deleted automatically; idle guest accounts sooner
RETENTION_DAYS = env_int("RETENTION_DAYS", 365)
GUEST_RETENTION_DAYS = env_int("GUEST_RETENTION_DAYS", 30)

INDEX_NAME = os.getenv("PINECONE_INDEX", "medics-in-tech")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "medics-in-tech")
EMBED_MODEL = "text-embedding-3-small"
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
SIMILARITY_THRESHOLD = 0.30
TOP_K = 5
HISTORY_TURNS = 3  # previous question/answer pairs sent with each new question

# Put DB_PATH on a Railway volume (e.g. /data/conversations.db) so accounts survive redeploys
DB_FILE = os.getenv("DB_PATH", "conversations.db")
# Comma separated usernames allowed to open /insights
ADMIN_USERNAMES = {u.strip().lower() for u in os.getenv("ADMIN_USERNAMES", "").split(",") if u.strip()}

DEFAULT_SYSTEM_PROMPT = """You answer questions using excerpts from the Medics in Tech
podcast, which covers digital health, health technology and career transitions
from clinical medicine into tech, with a strong focus on Africa.

Base your answer on the excerpts provided. If they do not cover part of the
question, you may add brief, widely accepted general knowledge, but label it
clearly, for example: "This isn't covered in the episodes, but generally...".
Never invent what a guest said.

The excerpts come from automatic captions, so silently correct obvious misheard
words, and if a name looks garbled say "one guest" instead of repeating it.

Use the earlier conversation to understand follow-up questions such as "why"
or "tell me more". Keep answers concise and use markdown for structure. Do not
give personal medical advice. Do not list sources yourself, the interface adds them."""
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

GREETING_MESSAGE = os.getenv("GREETING_MESSAGE", "Ask me anything about the Medics in Tech episodes, "
                             "digital health, health tech in Africa, or moving from medicine into tech.")

FRIENDLY_ERROR = "Sorry, I couldn't answer that just now. Please try again in a moment."

FALLBACK = os.getenv("FALLBACK_MESSAGE", "I don't have information about that in the Medics in Tech episodes.")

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
    folder = os.path.dirname(DB_FILE)
    if folder:
        os.makedirs(folder, exist_ok=True)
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
            CREATE TABLE IF NOT EXISTS feedback (
                message_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                rating INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
        """)


init_db()


def is_guest_name(username):
    return (username or "").lower().startswith("guest-")


def delete_user_data(connection, user_id, delete_account):
    """Remove a user's chats, messages and ratings, and optionally the account itself."""
    connection.execute(
        "DELETE FROM feedback WHERE user_id = ? OR message_id IN ("
        " SELECT m.id FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = ?)",
        (user_id, user_id),
    )
    connection.execute(
        "DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE user_id = ?)", (user_id,)
    )
    connection.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
    if delete_account:
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))


def purge_old_data():
    """Apply the retention policy: old chats go, and idle guest accounts go with all their data."""
    chat_cutoff = (datetime.now() - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%d %H:%M")
    guest_cutoff = (datetime.now() - timedelta(days=GUEST_RETENTION_DAYS)).strftime("%Y-%m-%d %H:%M")
    with db() as connection:
        old = [r["id"] for r in connection.execute("SELECT id FROM conversations WHERE created_at < ?", (chat_cutoff,))]
        for conversation_id in old:
            connection.execute(
                "DELETE FROM feedback WHERE message_id IN (SELECT id FROM messages WHERE conversation_id = ?)",
                (conversation_id,),
            )
            connection.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            connection.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        guests = connection.execute(
            "SELECT u.id FROM users u WHERE u.username LIKE 'guest-%' AND u.created_at < ?"
            " AND NOT EXISTS (SELECT 1 FROM conversations c WHERE c.user_id = u.id AND c.created_at >= ?)",
            (guest_cutoff, guest_cutoff),
        ).fetchall()
        for row in guests:
            delete_user_data(connection, row["id"], delete_account=True)


last_purge = {"at": None}


def purge_if_due():
    if not last_purge["at"] or datetime.now() - last_purge["at"] > timedelta(hours=6):
        last_purge["at"] = datetime.now()
        try:
            purge_old_data()
        except Exception as error:
            print(f"Purge failed: {error}")


def questions_today(user_id=None):
    start = datetime.now().strftime("%Y-%m-%d") + " 00:00"
    with db() as connection:
        if user_id is None:
            return connection.execute("SELECT COUNT(*) FROM messages WHERE created_at >= ?", (start,)).fetchone()[0]
        return connection.execute(
            "SELECT COUNT(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id"
            " WHERE c.user_id = ? AND m.created_at >= ?",
            (user_id, start),
        ).fetchone()[0]


def limit_message(user_id, username):
    """Return a message if this question would go over a daily limit, otherwise None."""
    if questions_today() >= DAILY_LIMIT_TOTAL:
        return (f"Lots of people are using {APP_NAME} today and it has reached its daily limit. "
                "Please come back tomorrow.")
    if is_guest_name(username):
        if questions_today(user_id) >= DAILY_LIMIT_GUEST:
            return (f"You've reached the guest limit of {DAILY_LIMIT_GUEST} questions today. "
                    '<a href="/signup">Create a free account</a> for more, or come back tomorrow.')
    elif questions_today(user_id) >= DAILY_LIMIT_USER:
        return f"You've reached today's limit of {DAILY_LIMIT_USER} questions. Please come back tomorrow."
    return None


purge_if_due()


@app.before_request
def scheduled_purge():
    purge_if_due()


@app.context_processor
def inject_brand():
    return {"brand": {
        "name": APP_NAME, "tagline": APP_TAGLINE, "subtitle": APP_SUBTITLE, "colour": BRAND_COLOUR,
        "welcome_title": WELCOME_TITLE, "welcome_text": WELCOME_TEXT,
        "suggestions": SUGGESTED_QUESTIONS, "controller": DATA_CONTROLLER,
        "contact": CONTACT_EMAIL, "retention_days": RETENTION_DAYS,
        "guest_retention_days": GUEST_RETENTION_DAYS,
    }}


# ---------- greetings ----------

GREETINGS = {
    "hi", "hello", "hey", "yo", "hiya", "good morning",
    "good afternoon", "good evening", "morning", "afternoon", "evening",
}
FAREWELLS = {"bye", "goodbye", "thanks", "thank you", "cheers", "see you", "ok thanks"}

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")

def recent_turns(conversation_id, limit=HISTORY_TURNS):
    """Last few question/answer pairs, oldest first."""
    if not conversation_id:
        return []
    with db() as connection:
        rows = connection.execute(
            "SELECT question, answer FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
    return [(row["question"], row["answer"][:1500]) for row in reversed(rows)]

def owns_conversation(conversation_id, user_id):
    with db() as connection:
        row = connection.execute("SELECT user_id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return bool(row) and row["user_id"] == user_id

def save_exchange(question, answer, sources):
    """Store one question and answer in the current conversation and return the message id."""
    with db() as connection:
        conversation_id = session.get("conversation_id")
        if not conversation_id or not owns_conversation(conversation_id, session["user_id"]):
            cursor = connection.execute(
                "INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?)",
                (session["user_id"], question[:60], now()),
            )
            conversation_id = cursor.lastrowid
            session["conversation_id"] = conversation_id
        cursor = connection.execute(
            "INSERT INTO messages (conversation_id, question, answer, sources, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (conversation_id, question, answer, str(sources), now()),
        )
        return cursor.lastrowid


LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s")

def fix_lists(text):
    """Markdown needs a blank line before a list and 4-space nesting; Claude often gives neither."""
    out = []
    for line in text.split("\n"):
        match = LIST_ITEM.match(line)
        if match:
            indent = len(match.group(1).expandtabs(4))
            if 0 < indent < 4:
                line = "    " + line.lstrip()
            if out and out[-1].strip() and not LIST_ITEM.match(out[-1]):
                out.append("")
        out.append(line)
    return "\n".join(out)


def greeting_reply(question):
    """
    Exact whole-message matching, never substring. LabCast v1 used
    substring matching and "hi" fired on "high performance chromatography".
    """
    normalised = re.sub(r"[^\w\s]", "", question.lower()).strip()

    if normalised in GREETINGS:
        hour = datetime.now().hour
        part = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
        return f"Good {part}. " + GREETING_MESSAGE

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
        if is_guest_name(username):
            return render_template("login.html", mode="signup", error="Please choose a different username.")

        try:
            with db() as connection:
                cursor = connection.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, generate_password_hash(password),
                     datetime.now().strftime("%Y-%m-%d %H:%M")),
                )
                session.clear()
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
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("chat"))

        return render_template("login.html", mode="login", error="Wrong username or password.")

    if session.get("user_id"):
        return redirect(url_for("chat"))
    return render_template("login.html", mode="login")


@app.route("/guest")
def guest():
    """Try the app without an account. A throwaway user is created for this browser."""
    username = "guest-" + secrets.token_hex(4)
    with db() as connection:
        cursor = connection.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, generate_password_hash(secrets.token_urlsafe(24)), now()),
        )
    session.clear()
    session["user_id"] = cursor.lastrowid
    session["username"] = username
    session["guest"] = True
    return redirect(url_for("chat"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/chat")
def chat():
    if not session.get("user_id"):
        return redirect(url_for("login"))
    with db() as connection:
        exists = connection.execute("SELECT 1 FROM users WHERE id = ?", (session["user_id"],)).fetchone()
    if not exists:
        session.clear()
        return redirect(url_for("login"))
    return render_template("chat.html", username=session["username"], is_guest=session.get("guest", False))


# ---------- account and privacy ----------

def current_user_exists():
    if not session.get("user_id"):
        return False
    with db() as connection:
        return connection.execute("SELECT 1 FROM users WHERE id = ?", (session["user_id"],)).fetchone() is not None


@app.route("/privacy")
def privacy():
    return render_template("privacy.html", logged_in=bool(session.get("user_id")),
                           deleted=request.args.get("deleted") == "1")


@app.route("/account")
def account():
    if not current_user_exists():
        return redirect(url_for("login"))
    return render_template("account.html", username=session["username"],
                           is_guest=is_guest_name(session["username"]),
                           message=request.args.get("message", ""), error=request.args.get("error", ""))


@app.route("/account/password", methods=["POST"])
def change_password():
    if not current_user_exists() or is_guest_name(session["username"]):
        return redirect(url_for("login"))
    current = request.form.get("current_password", "")
    new = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")
    with db() as connection:
        user = connection.execute("SELECT password_hash FROM users WHERE id = ?", (session["user_id"],)).fetchone()
        if not check_password_hash(user["password_hash"], current):
            return redirect("/account?error=Your+current+password+is+not+right")
        if len(new) < 6:
            return redirect("/account?error=New+password+must+be+at+least+6+characters")
        if new != confirm:
            return redirect("/account?error=New+passwords+do+not+match")
        connection.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                           (generate_password_hash(new), session["user_id"]))
    return redirect("/account?message=Password+changed")


@app.route("/account/delete", methods=["POST"])
def delete_account():
    if session.get("user_id"):
        with db() as connection:
            delete_user_data(connection, session["user_id"], delete_account=True)
    session.clear()
    return redirect("/privacy?deleted=1")


# ---------- query ----------

def history_messages(turns):
    messages = []
    for previous_question, previous_answer in turns:
        messages.append({"role": "user", "content": previous_question})
        messages.append({"role": "assistant", "content": previous_answer})
    return messages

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
        return jsonify({"answer": markdown.markdown(reply), "sources": [],
                        "message_id": save_exchange(question, reply, [])})

    if not init_clients():
        return jsonify({"answer": FRIENDLY_ERROR, "sources": [], "retry": True}), 500

    over_limit = limit_message(session["user_id"], session.get("username"))
    if over_limit:
        return jsonify({"answer": over_limit, "sources": [], "limit": True}), 429

    conversation_id = session.get("conversation_id")
    turns = recent_turns(conversation_id) if conversation_id and owns_conversation(conversation_id, session["user_id"]) else []

    try:
        # Short follow-ups ("why?", "tell me more") are searched together with the previous question
        search_text = question
        if turns and len(question.split()) <= 8:
            search_text = turns[-1][0] + " " + question

        embedding = clients["openai"].embeddings.create(
            model=EMBED_MODEL, input=search_text
        ).data[0].embedding

        results = clients["index"].query(
            vector=embedding,
            top_k=TOP_K,
            namespace=NAMESPACE,
            include_metadata=True,
        )

        matches = [m for m in results["matches"] if m["score"] >= SIMILARITY_THRESHOLD]

        if not matches:
            return jsonify({"answer": markdown.markdown(FALLBACK), "sources": [],
                            "message_id": save_exchange(question, FALLBACK, [])})

        context = "\n\n".join(
            f"From \"{m['metadata']['episode_title']}\":\n{m['metadata']['text']}"
            for m in matches
        )

        response = clients["claude"].messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT,
            messages=history_messages(turns) + [{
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

        message_id = save_exchange(question, answer, sources)

        return jsonify({"answer": markdown.markdown(fix_lists(answer), extensions=["sane_lists"]),
                        "sources": sources, "message_id": message_id})

    except Exception as error:
        print(f"Query failed: {error}")
        return jsonify({"answer": FRIENDLY_ERROR, "sources": [], "retry": True}), 500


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
            "SELECT m.id, m.question, m.answer, f.rating FROM messages m"
            " LEFT JOIN feedback f ON f.message_id = m.id"
            " WHERE m.conversation_id = ? ORDER BY m.id",
            (conversation_id,),
        ).fetchall()

    session["conversation_id"] = conversation_id
    return jsonify([
        {"id": row["id"], "rating": row["rating"], "question": row["question"],
         "answer": markdown.markdown(fix_lists(row["answer"]), extensions=["sane_lists"])}
        for row in rows
    ])


# ---------- feedback and insights ----------

@app.route("/feedback", methods=["POST"])
def feedback():
    if not session.get("user_id"):
        return jsonify({"error": "Not logged in"}), 401
    data = request.json or {}
    message_id = data.get("message_id")
    rating = data.get("rating")
    if rating not in (1, -1) or not isinstance(message_id, int):
        return jsonify({"error": "Bad request"}), 400
    with db() as connection:
        owner = connection.execute(
            "SELECT c.user_id FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ?",
            (message_id,),
        ).fetchone()
        if not owner or owner["user_id"] != session["user_id"]:
            return jsonify({"error": "Not found"}), 404
        connection.execute(
            "INSERT OR REPLACE INTO feedback (message_id, user_id, rating, created_at) VALUES (?, ?, ?, ?)",
            (message_id, session["user_id"], rating, now()),
        )
    return jsonify({"status": "ok"})

INSIGHTS_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{{ brand.name }} insights</title>
<style>body{font-family:-apple-system,sans-serif;margin:24px;background:#0f1419;color:#e6e6e6}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #232c36;padding:8px;text-align:left;
font-size:14px;vertical-align:top}a{color:#4a9eff}.stats span{display:inline-block;margin-right:24px}</style></head><body>
<h1>{{ brand.name }} insights</h1>
<p class="stats"><span>Users: <b>{{ users }}</b></span><span>Guests: <b>{{ guests }}</b></span>
<span>Questions: <b>{{ questions }}</b></span><span>Today: <b>{{ today }}</b></span><span>👍 <b>{{ ups }}</b></span><span>👎 <b>{{ downs }}</b></span></p>
<p><a href="/chat">Back to chat</a></p>
<form method="POST" action="/insights/reset" style="margin:16px 0">
<label>Reset a user's password: <input name="username" placeholder="username" required></label>
<button type="submit">Reset</button></form>
{% if reset_user %}<p style="background:#2b2410;padding:10px">Temporary password for <b>{{ reset_user }}</b>:
<code>{{ reset_password }}</code>. Send it to them privately; they can change it under Account.</p>{% endif %}
{% if reset_error %}<p style="color:#ff9b9b">{{ reset_error }}</p>{% endif %}
<table><tr><th>When</th><th>User</th><th>Question</th><th>Rating</th></tr>
{% for r in rows %}<tr><td>{{ r.created_at }}</td><td>{{ r.username }}</td><td>{{ r.question }}</td>
<td>{{ "👍" if r.rating == 1 else ("👎" if r.rating == -1 else "") }}</td></tr>{% endfor %}</table></body></html>"""

def is_admin():
    return (session.get("username") or "").lower() in ADMIN_USERNAMES


@app.route("/insights/reset", methods=["POST"])
def insights_reset():
    if not is_admin():
        return redirect(url_for("login"))
    username = request.form.get("username", "").strip()
    with db() as connection:
        user = connection.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if not user or is_guest_name(username):
            return insights(reset_error="No account called " + username)
        temporary = secrets.token_urlsafe(8)
        connection.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                           (generate_password_hash(temporary), user["id"]))
    return insights(reset_user=username, reset_password=temporary)


@app.route("/insights")
def insights(reset_user=None, reset_password=None, reset_error=None):
    if not is_admin():
        return redirect(url_for("login"))
    with db() as connection:
        rows = connection.execute(
            "SELECT m.created_at, u.username, m.question, f.rating FROM messages m"
            " JOIN conversations c ON c.id = m.conversation_id JOIN users u ON u.id = c.user_id"
            " LEFT JOIN feedback f ON f.message_id = m.id ORDER BY m.id DESC LIMIT 300"
        ).fetchall()
        users = connection.execute("SELECT COUNT(*) FROM users WHERE username NOT LIKE 'guest-%'").fetchone()[0]
        guests = connection.execute("SELECT COUNT(*) FROM users WHERE username LIKE 'guest-%'").fetchone()[0]
        questions = connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        ups = connection.execute("SELECT COUNT(*) FROM feedback WHERE rating = 1").fetchone()[0]
        downs = connection.execute("SELECT COUNT(*) FROM feedback WHERE rating = -1").fetchone()[0]
    return render_template_string(INSIGHTS_PAGE, rows=rows, users=users, guests=guests,
                                  questions=questions, today=questions_today(), ups=ups, downs=downs,
                                  reset_user=reset_user, reset_password=reset_password, reset_error=reset_error)

@app.route("/health")
def health():
    """Plain JSON, no templates or APIs. If this is blank the problem is the server."""
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5002)
