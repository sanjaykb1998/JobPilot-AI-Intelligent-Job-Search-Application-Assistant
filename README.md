# JobPilot AI

JobPilot AI is an early-development job-search and application assistant for
finding jobs, tailoring resumes based on actual experience, reviewing drafts and
tracking applications.

## Current status

What works today:

- **Job search.** Public Greenhouse and Lever company boards (guests can search
  without an account), plus an optional India-wide search across employers
  through the Adzuna API for signed-in users.
- **Resume.** Upload PDF, DOCX or TXT. PDFs can optionally be read by Azure AI
  Document Intelligence, which also handles scanned and multi-column files.
- **Resume-based ranking.** Optional local ChromaDB ranking orders board jobs by
  similarity to the saved resume, using a persistent index of job embeddings.
- **Application tracker.** Signed-in users track jobs and update status and
  notes by hand.
- **AI preparation.** Four LangGraph agents extract the job requirements,
  analyze the match, draft a tailored resume and fact-check it against the
  original resume, with one revision loop, streamed live to the UI. The
  workflow then pauses for human review.
- **Career chat.** Persistent chat threads. With permission, the chat model
  acts as a tool-using agent that can look up the user's tracked jobs, saved
  preparations and current India job adverts.
- **Caching.** Optional Redis caching of public job-board results for two
  minutes.

What does not exist:

- **No real job submission.** Approval records a **mock submission only**;
  nothing is sent to an employer. The user applies on the employer's site.
- **No automatic status updates** from employers. Tracker status is manual.
- **No verified public deployment.** Development runs against a hosted
  PostgreSQL database; the Render blueprint and Docker setup are provided but
  the full deployment has not been verified.

The generated draft must be checked for accuracy before use. This is a
development build without production controls such as login rate limiting and
multi-instance coordination: do not deploy it publicly in its present form.

## Architecture

```text
Streamlit UI (streamlit_app.py, port 8501)
   |  HTTP + bearer token, SSE for streamed answers
   v
FastAPI backend (backend/jobpilot, port 8000)
   |-- PostgreSQL        users, boards, applications, resume, chat, workflow checkpoints
   |-- Redis             two-minute cache of public job-board listings
   |-- ChromaDB          on-disk index of job embeddings for resume ranking
   |-- Groq              LLM calls for the agents and the chat
   |-- Azure AI Document Intelligence   optional PDF resume reading
   |-- Greenhouse / Lever / Adzuna      job sources
   `-- LangSmith         optional status-and-timing traces only
```

The UI never talks to the database or to Groq directly. Every action goes
through the API, so the same backend could serve another client later.

| Module | Responsibility |
|---|---|
| `main.py` | App start-up, job search endpoints, resume ranking endpoint |
| `accounts.py`, `security.py` | Registration, login, JWT checks, saved boards |
| `jobs.py`, `adzuna.py` | Fetching and filtering jobs from each source |
| `job_cache.py` | Redis cache for board listings |
| `semantic.py` | ChromaDB index and resume-to-job ranking |
| `resumes.py`, `document_intelligence.py` | Resume upload and text extraction |
| `applications.py` | Application tracker |
| `workflow.py`, `preparations.py` | The four-agent preparation graph and its streaming API |
| `chat.py` | Career chat and its lookup tools |
| `models.py`, `database.py` | SQLAlchemy tables and sessions |

## Technology choices and why

| Technology | What it does here | Why it was chosen |
|---|---|---|
| **FastAPI** | REST API and streaming endpoints | Async support for slow LLM and job-provider calls, request validation with Pydantic, and automatic API docs at `/docs` |
| **Streamlit** | The only user interface | A complete UI in one Python file, with no separate front-end build; enough for a single-developer project |
| **PostgreSQL** (SQLAlchemy) | All permanent data and the workflow checkpoints | Handles many users writing at once and is available as a hosted service; SQLite is still supported for a quick local start |
| **LangGraph** | Runs the agents as a graph with saved state | Gives conditional routing (the revision loop), `interrupt()` for human review, and checkpoints so a run can pause and resume after a restart |
| **LangChain** | Model and message abstractions, tool calling | One interface for chat models and tools, so the provider can change without rewriting the agents |
| **Groq** | The LLM provider | Fast responses and a free tier; the workflow retries when the free tier's tokens-per-minute limit is reached |
| **Server-sent events (SSE)** | Streams agent output and chat answers | LLM answers take seconds; streaming shows text and progress as they happen over a plain HTTP response |
| **ChromaDB** | Embeds jobs and ranks them against the resume | Bundles a local embedding model (`all-MiniLM-L6-v2`), so no resume text leaves the machine for ranking, and keeps job vectors on disk so unchanged jobs are not embedded again |
| **Redis** | Short-lived cache of board listings | A board can hold hundreds of jobs; caching the download serves repeat searches quickly and can be shared by several backend instances |
| **Azure AI Document Intelligence** | Optional OCR for PDF resumes | Reads scanned and multi-column PDFs that the local reader cannot |
| **Adzuna API** | India-wide job search | An official, free API across many employers; job sites such as Naukri offer no public API and scraping them is not permitted |
| **LangSmith** | Optional traces | Records only action, outcome and duration, never resume or job text |
| **JWT + Argon2** | Sign-in | Stateless one-hour tokens with account-wide sign-out, and a modern password hash |
| **Docker, Render blueprint** | Packaging and deployment | One image runs either the API or the UI |

PostgreSQL and ChromaDB answer different questions. PostgreSQL does exact
lookups ("this user's applications"). ChromaDB does similarity ("which jobs are
closest in meaning to this resume"), so a resume that says "built REST APIs"
can rank a job asking for "backend web services" highly without sharing a keyword.

## Agent design

### Preparation workflow: four agents with a review loop

`workflow.py` defines a LangGraph graph. Each agent is a separate Groq call
with its own instructions, and they pass work through one shared state object.

```text
job_analyst -> match_agent -> resume_agent -> review_agent -> human approval
                                   ^               |
                                   `--- revise ----'
```

| Agent | Reads | Writes | Why it exists |
|---|---|---|---|
| `job_analyst` | Job description | Requirements list | Turns a long advert into must-haves and nice-to-haves, so later steps work from a clean list |
| `match_agent` | Resume, requirements | Match analysis | Shows supported matches and gaps with evidence, so the user sees why a job fits |
| `resume_agent` | Resume, job, analysis, reviewer feedback | Tailored draft | Writes the draft using only facts in the resume |
| `review_agent` | Resume, draft | Verdict and notes | An independent fact-check for invented employers, dates, skills or numbers |

How it behaves:

- **Sequential with shared state.** Each agent needs the previous agent's
  output, so they run in order. They do not talk to each other directly.
- **Review loop.** If the reviewer replies `VERDICT: REVISE`, the draft returns
  to `resume_agent` with the feedback, at most `MAX_REVISIONS` (1) time. The
  reviewer deliberately does not see the match analysis, so it judges the draft
  against the resume alone.
- **Human in the loop.** LangGraph's `interrupt()` pauses the graph for the
  user to edit, approve or reject. An unresolved or unclear review still reaches
  the user, with the reviewer's notes shown as a warning.
- **Checkpoints.** State is saved after every agent. A failed or interrupted
  run continues from the failed step, not from the beginning.
- **Rate limits.** A run makes four to six Groq calls. When Groq refuses a call
  for its tokens-per-minute limit, the agent waits the time Groq asks for and
  retries.
- **Streaming.** FastAPI streams each agent's tokens and progress over SSE.

Limits: routing is decided by the reviewer's verdict, not by a supervisor
model, and these four agents do not call tools. The reviewer is itself an LLM
and can miss errors; the human review is the final check. Approval records a
mock result only.

### Career chat: a tool-using agent

`chat.py` streams answers in persistent threads. When the user allows lookups
for a turn, the model can call read-only tools, scoped to the signed-in user,
for at most three rounds: `list_tracked_jobs`, `list_preparations` and, when
Adzuna is configured, `search_india_jobs`. The model decides whether and when
to call them. The tools cannot change data.

LangGraph checkpoints are workflow state, not the same thing as chat threads.

## Embeddings and vector search

Used only for the optional resume ranking, in `semantic.py`.

| Item | Value |
|---|---|
| Embedding model | `all-MiniLM-L6-v2`, the ONNX version bundled with ChromaDB (about 83 MB) |
| Where it runs | Locally on the backend CPU; no text is sent to an embedding service |
| Vector size | 384 numbers (dimensions) per text, 32-bit floats, normalized to length 1 |
| Model input limit | 256 tokens per text; anything longer is cut off by the model |
| Job text embedded | One vector per job: the title plus the first 1,200 characters of the description |
| Resume chunking | Fixed 1,000-character chunks with no overlap, at most 10 (the first 10,000 characters), one vector per chunk |
| Distance measure | Cosine distance, in a ChromaDB collection named `jobpilot-jobs` with an HNSW index |
| Scoring | Each job's score is its smallest distance to any resume chunk; jobs are sorted by that score |
| Stored | Job vectors, job text and a SHA-256 fingerprint, keyed `provider:company:job id` |
| Not stored | Resume chunks and their vectors, which are created for each search and discarded |

A job is embedded again only when its key is new or its fingerprint changed.
The search is restricted to the jobs in the current result, at most 100 per
board. Fixed-size chunks can split a sentence or a skills list; chunking by
resume section would be a better strategy and is not implemented.

## What is stored where

| Data | Where | Notes |
|---|---|---|
| Accounts, boards, tracked jobs, resume text, chat messages | PostgreSQL | Resume and chat are stored as plain text; restrict database access |
| Workflow state of each preparation | PostgreSQL (LangGraph checkpoint tables) | Deleted when the preparation is deleted |
| Job embeddings | `backend/.chroma` on disk | Public job text only; the resume is embedded per search and never saved there |
| Board listings | Redis, for two minutes | Public data only; search terms are not stored |
| Secrets and keys | `backend/jobpilot/.env` | Ignored by Git |

Data leaves the machine only with explicit consent in the UI: resume and job
text to Groq for a preparation or chat turn, a PDF to Azure when that option is
ticked, and search keywords to Adzuna.

## Getting started

Requirements: Python 3.11 or later. Run the following from the repository root
in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:DATABASE_URL = 'sqlite:///./jobpilot.db'
$env:JOBPILOT_JWT_SECRET = .\.venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"
.\.venv\Scripts\python -m jobpilot.init_db
.\.venv\Scripts\python -m jobpilot
```

The commands create `jobpilot.db` in the repository root for accounts,
applications, resumes, chat and workflow checkpoints. It is ignored by Git.
Run from the repository root and set the variables again in each new backend
terminal. The generated secret changes each time you run that command, so
existing login tokens are invalidated when you restart with a new secret.
The database contains personal information in plaintext; restrict access to
the file and use synthetic data for testing.

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.
Guest job search does not require an API key or database. Groq features also
require `GROQ_API_KEY`, as described below.
HTTPS connections use the operating system's certificate store and retain
certificate verification.
The development launcher uses a selector event loop required by async
PostgreSQL on Windows. It does not automatically reload after code changes.
Both `python -m jobpilot` and `python -m jobpilot.init_db` read the optional,
Git-ignored `backend\jobpilot\.env` file. Variables already set in the terminal
take precedence. Direct ASGI launches do not load this file automatically.
Check the configured database before running `init_db`: it creates tables in
whichever database URL is selected.

### Database configuration

`init_db` creates missing tables; it is not a migration tool. Without
`DATABASE_URL` and `JOBPILOT_JWT_SECRET`, guest job search still works but
account features are unavailable. The Streamlit UI keeps the one-hour access token
in memory; refreshing requires signing in again.
Signing out revokes all current tokens for that account; if the revocation
request fails, the UI warns that a discarded token may remain valid until expiry.
Already-authorized requests or streams are not interrupted by sign-out. Tokens
issued before token-version support was added must be replaced by signing in again.

PostgreSQL is used for development against a hosted database. To use it, set `DATABASE_URL` to a
project-specific PostgreSQL connection URL, then run `init_db` as above. For
a Render-hosted backend use the database's internal URL in the same region;
for local connections use its external URL with TLS. Set credentials privately
in the environment, not in source files or chat.
`init_db` creates tables only; **it does not copy existing SQLite data**.
Do not use SQLite on Render's ephemeral filesystem for persistent data.

Back up existing databases before schema changes. For an older development
database, run each applicable statement **once** only
if its column is missing, before starting the updated application (works with
SQLite and PostgreSQL):

```sql
ALTER TABLE preparations ADD COLUMN trace_metadata BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0;
```

Fresh databases created with the current `init_db` already have both columns.
Rerun `init_db` to create the new chat tables in an existing database; it will
not add missing columns. General schema migrations are not yet implemented.

Tracked applications are isolated by user. Changing a status to `applied`
requires an explicit confirmation that you submitted it yourself. The app does
not yet submit applications or retrieve status updates from employers.
Resume uploads accept PDF, DOCX and UTF-8 TXT up to 5 MB.
Only extracted text is saved in the database. By default PDFs are read locally
and need selectable text; scanned PDFs need the optional Azure reader below.

### Optional: read PDF resumes with Azure AI Document Intelligence

Set both values in `backend\jobpilot\.env` (or the service environment):

```text
DOCUMENT_INTELLIGENCE_ENDPOINT=https://<resource>.cognitiveservices.azure.com
DOCUMENT_INTELLIGENCE_API_KEY=<key>
```

The Resume page then shows a consent checkbox. Only when it is ticked is the
uploaded PDF sent to your Azure resource (`prebuilt-read` model), which also
reads scanned and multi-column PDFs. DOCX and TXT files are always read
locally. The Azure free (F0) tier reads only the first two pages, so when Azure
returns fewer pages than the PDF has and the local reader finds text, the
local text is kept. If Azure fails, the local reader is used.

### Optional: semantic job matching with ChromaDB

The feature is off by default. From the project root, download the public
embedding model once, then enable matching in the backend terminal:

```powershell
.\.venv\Scripts\python -m jobpilot.init_semantic
$env:JOBPILOT_SEMANTIC_MATCHING = 'true'
```

The setup downloads Chroma's approximately 83 MB MiniLM model using the system
trust store and verifies its expected checksum. Start or restart the backend
after setting the variable. In the UI, sign in, upload a resume, add company
boards and tick **Rank by saved resume using local ChromaDB**, then consent to
local matching and search.
The backend ranks at most 100 jobs per board after keyword and location filters;
narrow the filters if a board exceeds that limit.

The embedded model processes at most the first 10,000 resume characters in
1,000-character chunks, and each job's title and first 1,200 description
characters; the model may truncate text further at its token limit. Rankings
are approximate and must be reviewed.

Chroma keeps a persistent index of public job embeddings on disk, in
`backend\.chroma` by default or in the folder named by `JOBPILOT_CHROMA_PATH`.
Each search embeds only jobs that are new or whose text changed, reuses the
rest, and removes saved jobs that are no longer on the board. The index
survives backend restarts; delete the folder to rebuild it. Only public job
text is stored: the resume is embedded for each search and never saved in the
index. `GET /api/jobs/semantic-index` reports how many jobs are saved.
The model runs locally on the backend, so the resume is not sent to an
embedding provider. Model files are stored in the user's Chroma cache.
The index is opened by one backend process; do not share the folder between
several backend instances.

### Optional: public job cache with Redis

The backend connects to `REDIS_URL` when it is set. Otherwise, for a hosted
database such as Redis Cloud, it builds the address from three separate values:

```dotenv
REDIS_ENDPOINT=<host>:<port>
REDIS_USER=default
REDIS_PASSWORD=<password>
```

Add `REDIS_TLS=true` if the database requires TLS. If Redis cannot be reached,
searches still work: the cache is skipped for 60 seconds after a failed
connection, then tried again. Some company networks block the non-standard
ports hosted Redis uses; `python -m jobpilot.redis_check` tells you whether the
connection works from where you are.

For local development, start the repository's Redis service with Docker Desktop:

```powershell
docker compose up -d redis
```

It binds Redis only to `127.0.0.1`, persists cache data in a Docker volume,
uses an all-keys-LRU limit of 128 MB and includes a health check. Put this in
the backend's Git-ignored `backend\jobpilot\.env`:

```dotenv
REDIS_URL=redis://127.0.0.1:6379/0
```

Then verify it without showing the URL or credentials:

```powershell
.\.venv\Scripts\python -m jobpilot.redis_check
docker compose ps redis
```

Stop it with `docker compose down`. Add `-v` only when you intentionally want to
delete the Redis volume. For a hosted service, use its private `REDIS_URL`
instead; enable authentication and TLS. Never commit or share URLs containing
passwords. Redis stores only public board
results, keyed by provider and company, for 120 seconds. Resume data, user
identities and individual search terms are not cached. If Redis is unavailable
or an entry is invalid, the backend logs a warning and fetches the provider
again. Job descriptions can therefore be up to two minutes old.

The cache does **not** implement distributed rate limiting, distributed
workflow locks, or durable storage. A live Redis server has not yet been
verified in this environment.

### Run the full stack in Docker

The repository image has two runtime modes:

- `SERVICE=backend` runs FastAPI on `PORT`.
- `SERVICE=streamlit` runs the Python UI on `PORT`.

With Docker Desktop running and `backend\jobpilot\.env` configured, first
initialize the selected database:

```powershell
.\.venv\Scripts\python -m jobpilot.init_db
docker compose --profile app build
docker compose --profile app up -d
```

This starts Redis, FastAPI and Streamlit together. Open
`http://127.0.0.1:8501`; the UI calls the backend at its internal Compose
address. The Compose configuration overrides `REDIS_URL` with
`redis://redis:6379/0`.

For Azure Container Apps or Render, publish this same image and create two web
services from it:

1. FastAPI: set `SERVICE=backend`, and expose `/health`.
2. Streamlit: set `SERVICE=streamlit` and set `JOBPILOT_API_URL` to the FastAPI
   public HTTPS URL.

Supply database, JWT, Groq, LangSmith and Redis values as service environment
variables; they are intentionally excluded from the image. Run database
initialization as a controlled one-time deployment task, or temporarily set
`RUN_DB_INIT=true` for the backend service and remove it after the tables exist.
Use one backend instance until Redis-backed distributed workflow locks and
rate limiting are implemented. Render's free web filesystem is ephemeral, so
use PostgreSQL for durable data and a hosted Redis-compatible service instead
of the local Compose Redis container.

### Render Blueprint

`render.yaml` is prepared for a future Git-backed Render deployment in the
Ohio region. It defines:

- a free Render Key Value instance named `jobpilot-cache`;
- a free FastAPI web service built from `Dockerfile` in backend mode;
- a free Streamlit web service built from the same image in UI mode.

Render supplies the Key Value internal connection string automatically to the
backend, so `REDIS_URL` does not need to contain the local `127.0.0.1` URL in
the hosted backend. During Blueprint creation, enter the existing Render
PostgreSQL internal `DATABASE_URL`, the Groq key and the deployed API URL for
`JOBPILOT_API_URL`. Render generates the hosted JWT secret.

The Key Value service is not a Redis container. It is a managed
Redis-compatible Valkey service. Free Key Value instances have no durable
persistence and are suitable for this expendable two-minute job cache, but
should not hold source-of-truth data. Do not enable external Key Value access
unless the local machine genuinely needs to connect to it; Render services in
the same region use the private network.

The Blueprint is deliberately not deployed or synced automatically. Before
using it, finish PostgreSQL integration testing, initialize the database,
validate real Redis connectivity with `jobpilot.redis_check`, and review
Render's current free-tier limits.

### Deploy to Azure Container Apps

Live deployment (Azure region South India):

- UI: <https://jobpilot-ui.thankfulisland-f7cea5fe.southindia.azurecontainerapps.io>
- API: <https://jobpilot-api.thankfulisland-f7cea5fe.southindia.azurecontainerapps.io>
  (health at `/health`, interactive documentation at `/docs`)

Creating an account there needs an invite code. Both apps scale to zero when
idle, so the first request can take around 40 seconds. The deployment runs on
a time-limited Azure trial and may be removed.

The deployment has three parts: GitHub builds one container image, Azure runs
that image twice (once as the API, once as the UI), and both use the hosted
PostgreSQL database.

```text
git push to main
   -> GitHub Actions: run tests, build image
   -> ghcr.io/sanjaykb1998/jobpilot:latest
        |-- Container App "backend"  SERVICE=backend    port 8000
        `-- Container App "UI"       SERVICE=streamlit  port 8501
                                     JOBPILOT_API_URL -> backend URL
```

#### How one image runs either the backend or the UI

Both Container Apps use the same image. The `SERVICE` environment variable
decides what each one starts:

1. `Dockerfile` ends with `ENTRYPOINT ["/usr/local/bin/jobpilot-entrypoint"]`,
   so every container starts by running `docker-entrypoint.sh`.
2. `docker-entrypoint.sh` reads `SERVICE` (default `backend`) and `PORT`
   (default `8000`), then starts one of two programs:

   | `SERVICE` | Command the script runs |
   |---|---|
   | `backend` | `python -m uvicorn jobpilot.main:app --host 0.0.0.0 --port $PORT --workers 1` |
   | `streamlit` | `python -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port $PORT` |

   Any other value stops the container with an error.
3. If `RUN_DB_INIT=true`, the script first runs `python -m jobpilot.init_db` to
   create missing tables.

So the only difference between the two Container Apps is their environment
variables and the port their ingress points at. The UI finds the API through
`JOBPILOT_API_URL`, which `streamlit_app.py` reads at start-up.

#### Step 1: build the image (automatic)

Every push to `main` runs `.github/workflows/container.yml`. It runs the tests
and, only if they pass, builds the image and publishes it as
`ghcr.io/sanjaykb1998/jobpilot:latest` (and a tag with the commit id). The
image includes the embedding model and contains no secrets; `.env` files are
excluded from the build by `.dockerignore`.

The package is public because the repository is public, so Azure can pull it
without credentials. If a pull is ever refused, open the `jobpilot` package
under the repository owner's **Packages** and check that its visibility is
**Public**.

#### Step 2: create the backend Container App

In the Azure portal, create a resource group, then a Container App (this also
creates the Container Apps environment):

- Image source: Docker Hub or other registries, public, registry `ghcr.io`,
  image and tag `sanjaykb1998/jobpilot:latest`.
- Size: 0.5 vCPU and 1 Gi memory. Scale: minimum 0, maximum 1.
- Ingress: enabled, accept traffic from anywhere, target port `8000`.
- Environment variables:

| Name | Value |
|---|---|
| `SERVICE` | `backend` |
| `PORT` | `8000` |
| `DATABASE_URL` | PostgreSQL URL (secret) |
| `JOBPILOT_JWT_SECRET` | A new random string of at least 32 characters (secret) |
| `JOBPILOT_REGISTRATION_CODE` | An invite code of your choice (secret) |
| `GROQ_API_KEY` | Groq key (secret) |
| `RUN_DB_INIT` | `true` for the first start against an empty database, then `false` |
| `JOBPILOT_SEMANTIC_MATCHING` | `true` to enable resume ranking |
| `REDIS_ENDPOINT`, `REDIS_USER`, `REDIS_PASSWORD` | Optional cache (secret password) |
| `DOCUMENT_INTELLIGENCE_ENDPOINT`, `DOCUMENT_INTELLIGENCE_API_KEY` | Optional Azure PDF reading |

Check it: open `<backend application URL>/health`, which should return
`{"status":"ok"}`. The interactive API documentation is at `/docs`.

#### Step 3: create the UI Container App

Create a second Container App in the same environment with the same image and
size. Ingress: enabled, accept traffic from anywhere, target port `8501`.

| Name | Value |
|---|---|
| `SERVICE` | `streamlit` |
| `PORT` | `8501` |
| `JOBPILOT_API_URL` | The backend app's `https://...` application URL, without a trailing path |

Open the UI app's application URL and sign in. Accounts and data are the ones
in the PostgreSQL database the backend points at.

#### Step 4: update after a code change

Push to `main` and wait for the GitHub Actions run to finish. Then, for each
Container App, create a new revision so it pulls the new `latest` image.

#### Troubleshooting

| Symptom | Likely cause |
|---|---|
| UI shows "The JobPilot backend could not be reached" | `JOBPILOT_API_URL` is wrong, or the backend ingress is disabled or on the wrong port |
| Both apps show the API, or both show the UI | `SERVICE` is missing or the same on both apps |
| Page never loads | Ingress target port does not match `PORT` (8000 for backend, 8501 for UI) |
| "Authentication is not configured" | `JOBPILOT_JWT_SECRET` is missing or shorter than 32 characters |
| "Database is not configured" | `DATABASE_URL` is missing on the backend |
| First request is very slow | The app was scaled to zero and is starting |

The Container App's **Log stream** shows the start-up output and any error.

#### Limits of this deployment

Keep the backend at one replica: workflow and chat locks are held in process
memory. The ChromaDB index lives in the container and is rebuilt after a
restart. Set `JOBPILOT_REGISTRATION_CODE`, or anyone who finds the site can
create an account and use your API quotas; login attempts are not rate limited.
Leave the Adzuna keys out of a public deployment unless you hold a licence that
allows listings behind a login.

### Prepare and review a draft

Set `$env:GROQ_API_KEY` in the backend terminal, then start the backend.
Optionally set `GROQ_MODEL`; the default is `openai/gpt-oss-120b`. Upload a
resume and track a job. On the AI preparations page, paste the job description
(the tracker does not store it), review
and edit the description, then explicitly consent to sending both texts to Groq.
The resume's content fingerprint binds consent to the version shown in the UI;
if it changed elsewhere, refresh the resume and consent again.
The workflow streams each agent's output (requirements, analysis, draft and
fact check), revises the draft once if the reviewer finds unsupported claims,
and pauses
until you approve or reject it. A run makes four to six Groq calls. Approval is a mock: it does not contact the
employer or change the real application status. After interruption or refresh,
sign in and open the saved preparation to inspect its checkpoint. Deleting a
preparation deletes its checkpoint; delete preparations before deleting the
associated resume or application.

The workflow uses in-process locks and is not safe for multiple server workers
or instances. Use a single development worker; do not deploy publicly.

### Career chat

Create a thread from the UI, type a message and consent before each turn.
Groq receives the new message and up to 20 recent saved messages, capped at
24,000 characters of complete prior turns. The saved resume is included only
when explicitly selected for that turn. It is not stored as a separate chat
message, although the assistant's saved response may contain information from it.
The message and answer are saved together only after a complete
response. If a stream is interrupted, reopen the chat and check its saved
messages before retrying; a completed turn may have been saved even if the
browser missed the completion event. Delete a thread to remove its messages.
Chat uses the same single-process locking limitation as preparations.

With **Let the assistant look up...** ticked for a turn (`allow_lookups`), the
chat model becomes a tool-using agent. It can call three read-only tools, at
most three rounds per turn, always scoped to the signed-in user:

- `list_tracked_jobs`: tracked jobs with status, notes and link.
- `list_preparations`: the five most recent preparations with status,
  fact-check verdict and match analysis.
- `search_india_jobs`: current Adzuna adverts (only when Adzuna is configured).

Whatever the tools return is sent to Groq as part of that turn, so the consent
checkbox covers it. Tool results are not saved as chat messages; only the
question and the final answer are. The tools cannot change any data.

### Optional LangSmith metadata

Tracing is off by default. To enable the option, set
`JOBPILOT_LANGSMITH_METADATA=true` and `LANGSMITH_API_KEY` in the backend
environment. An individual user must additionally check the LangSmith option
when creating each preparation. It records only the operation (`start` or
`decision`), workflow outcome and elapsed time; it does not intentionally send
resume text, job descriptions, drafts, credentials or application identifiers.
LangChain/LangGraph content tracing remains disabled. LangSmith receives these
metrics under the configured account and may receive ordinary network metadata.
Disabling `JOBPILOT_LANGSMITH_METADATA` prevents subsequent summary traces.

To run the Streamlit UI, start the FastAPI backend in one PowerShell terminal,
then open another terminal:

```powershell
.\.venv\Scripts\python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Set `JOBPILOT_API_URL` in the Streamlit process if
FastAPI is not running at `http://127.0.0.1:8000`. Streamlit is the only UI.

## Search a company board

`POST /api/jobs/search` accepts a provider and the company's board token or
site name. Optional `query` and `location` are case-insensitive, and commas
separate alternatives. `query` matches whole words in job titles and full
descriptions: `python, java` returns jobs mentioning either, with jobs matching
more alternatives first, while `machine learning` requires both words.
`location` matches the primary location text; common city aliases such as
Bangalore and Bengaluru are treated as the same place.

### Optional: India-wide search with Adzuna

Company boards cover one employer at a time. For a search across many
employers, register for a free id and key at `developer.adzuna.com` and set:

```text
ADZUNA_APP_ID=<id>
ADZUNA_APP_KEY=<key>
```

Restart the backend. Signed-in users can then choose **All India (Adzuna)** on
the Job search page, or call `POST /api/jobs/adzuna-search` with `query` and
`location`. Commas in `query` mean "any of these". Results (up to 50) can be
tracked like board jobs. Adzuna returns only a short part of each description,
so open the advert and paste the full text before creating an AI preparation;
resume ranking with ChromaDB is not applied to Adzuna results. Set
`ADZUNA_COUNTRY` to another two-letter code to search a different country
(default `in`). The search requires sign-in because it uses the owner's quota.

```json
{
  "provider": "greenhouse",
  "company": "company-board-token",
  "query": "software engineer",
  "location": "Bengaluru"
}
```

For Lever, set `provider` to `lever` and provide its company site name. Search
is limited to the requested company, not all employers on the platform. Lever
results are paginated; searches that exceed the current page limit return an
error rather than silently returning incomplete results.

The public listing APIs do not grant application-submission access. Direct
submission requires appropriate employer authorization and credentials; the
approval workflow records a mock result only. For tracked Greenhouse jobs, the
question preview shows returned general, location and demographic questions and
flags returned compliance requirements. It may still be incomplete; always
check the employer's actual form for all requirements and consent terms.
Greenhouse states that its submission API does not validate required fields,
so a future authorized integration must validate them before submission.

## Running tests

From the repository root:

```powershell
.\.venv\Scripts\python -m pip install -e ".\backend[test]"
.\.venv\Scripts\python -m pytest backend
```

The PostgreSQL integration test is skipped unless
`JOBPILOT_TEST_POSTGRES_URL` points to a dedicated test database whose user can
create schemas. It creates and drops a uniquely named temporary schema. For
PGlite's single-session multiplexer only, also set `JOBPILOT_TEST_PGLITE=true`;
that test uses unprepared statements and does not replace a real PostgreSQL test.

For a dedicated test database, an optional local setup is to place only its URL
in a restricted-access `.env.postgres` file at the project root (this file is
Git-ignored), then run:

```powershell
$env:JOBPILOT_TEST_POSTGRES_URL = (Get-Content .\.env.postgres -Raw).Trim()
.\.venv\Scripts\python -m pytest backend\tests\test_postgres_integration.py -q
```

This test creates and drops a temporary schema; never point it at a database
you cannot safely test. Remove the URL from the terminal environment and the
local file when it is no longer needed. Do not send database credentials in chat.

## Security and privacy

Do not commit API keys, resumes, credentials, or `.env` files. No credentials
are needed for public job search. Groq receives the resume and job description
for preparation only after consent, or a saved resume in chat when selected and
consented to for that turn. Check provider terms and retention policies before sending
personal data; LangSmith metadata tracing is separately opt-in. The database
contains resume text, job descriptions, drafts, checkpoint state and chat
messages in plaintext at the application level; protect database access and use
appropriate encryption and backups before handling real personal information.
