# Setting up this chatbot for a new client

Each client gets their own copy of the app on Railway. No code changes are needed: everything
client specific is a Railway variable.

## 1. Before you start

- [ ] Signed agreement and data processing agreement (DPA) with the client
- [ ] Client content collected (video links, transcripts or documents)
- [ ] Content processed and uploaded to a Pinecone index for this client
- [ ] Decide who pays for OpenAI, Anthropic and Pinecone (your keys or theirs)

## 2. Create the service on Railway

1. In the Railway project, choose **Add**, then **GitHub Repository**, and pick this repo.
2. Right click the empty canvas, choose **Volume**, attach it to the new service, mount path `/data`.
3. Open the service, then **Variables**, and add the variables below.
4. Open **Settings**, then **Networking**, then **Generate Domain** (port 8080).
5. Press **Deploy** and open the link.

## 3. Variables

### Required

| Variable | What it is |
|---|---|
| `OPENAI_API_KEY` | Used to search the content |
| `ANTHROPIC_API_KEY` | Used to write the answers |
| `PINECONE_API_KEY` | Access to the content index |
| `FLASK_SECRET_KEY` | Long random text, different for every client (`python3 -c "import secrets; print(secrets.token_hex(32))"`) |
| `DB_PATH` | `/data/conversations.db` so accounts survive redeploys |
| `PINECONE_INDEX` | The client's index name |
| `PINECONE_NAMESPACE` | The namespace inside that index |

### Branding

| Variable | Example |
|---|---|
| `APP_NAME` | `Acme Clinic AI` |
| `APP_TAGLINE` | `Answers from the Acme Clinic training library` |
| `APP_SUBTITLE` | `40 videos` (shown under the name in the sidebar) |
| `BRAND_COLOUR` | `#0b7a75` |
| `WELCOME_TITLE` | `Ask about our training videos` |
| `WELCOME_TEXT` | `Try one of these:` |
| `SUGGESTED_QUESTIONS` | Questions separated by a vertical bar: `How do I...?|What is...?` |
| `GREETING_MESSAGE` | Reply when someone just says hi |
| `FALLBACK_MESSAGE` | Reply when nothing relevant is found |
| `SYSTEM_PROMPT` | Full instructions for the AI (optional, the default suits Medics in Tech) |

### Privacy and limits

| Variable | Default | What it does |
|---|---|---|
| `DATA_CONTROLLER` | `Trivesfere CIC` | Name shown on the privacy page |
| `CONTACT_EMAIL` | none | Email shown on the privacy page; set this |
| `RETENTION_DAYS` | `365` | Chats older than this are deleted automatically |
| `GUEST_RETENTION_DAYS` | `30` | Unused guest accounts are deleted after this |
| `DAILY_LIMIT_USER` | `30` | Messages per signed in user per day |
| `DAILY_LIMIT_GUEST` | `10` | Messages per guest per day |
| `DAILY_LIMIT_TOTAL` | `300` | Messages across the whole app per day |
| `ADMIN_USERNAMES` | none | Usernames that can open `/insights` (comma separated) |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | Change when Anthropic retires a model |

## 4. After launch

- [ ] Sign up with an admin username and check `/insights`
- [ ] Ask five test questions and check the answers and sources
- [ ] Check `/privacy` shows the right name and email
- [ ] Add the `/health` link to the uptime monitor
- [ ] Set spending limits on the OpenAI and Anthropic accounts used
- [ ] Turn on volume backups in Railway if available

## Useful pages

- `/` sign in, `/signup`, `/guest` try without an account
- `/account` change password or delete data
- `/privacy` privacy notice
- `/insights` questions, ratings and password resets (admins only)
- `/health` returns `{"status": "ok"}` when the app is running
