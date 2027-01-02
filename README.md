# ChatCV - Your Resume, Now Conversational

Ever wished recruiters could just *ask* your resume questions instead of skimming through bullet points? That's exactly what ChatCV does.

[![CI](https://github.com/FinnBehrendt/ChatCV/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/FinnBehrendt/ChatCV/actions/workflows/ci.yml)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](./Dockerfile)

## Demo

<p align="center">
  <img src="ChatCV_Demo.gif" alt="ChatCV Demo" width="500"/>
</p>

## What it does
ChatCV lets you stand out by turning your resume into a conversation. Instead of hoping recruiters notice the right details, you give them a tool to dig deeper when something catches their interest.

---

## Who's This For?

**Job Seekers & Professionals**
- Stand out from the pile of identical PDFs
- Let interested recruiters explore your background in depth
- Show off your technical skills by adpating (and enhancing) this solution for your CV
- Provide a memorable, interactive experience
- Be available to answer questions 24/7

**Recruiters & Hiring Managers**
- When a candidate catches your interest, dig deeper instantly
- Get specific answers instead of guessing from bullet points
- AI-powered job fit analysis for promising candidates
- **Coming soon**: A tool to compare multiple candidate's CVs for a certain job description

---

## What You Get

**Chat with Resume**: Natural conversation about any aspect of a candidate's background
**Smart Job Matching**: Upload a job description, get detailed fit analysis
**Optional Security**: Deploy publicly or lock it down with invite codes
**Built-in Safety**: Keeps conversations professional and on-topic
**Docker Ready**: Deploy anywhere in minutes


---

## Local development with Pixi

Use [Pixi](https://pixi.sh/) 0.64.0 or newer to manage the Python 3.12 environment.
The manifest and lockfile cover Apple silicon macOS, Linux x86-64 and Linux ARM64. Pixi
installs Python and dependencies into the ignored `.pixi/` directory; your
system Python is not used.

`pixi.lock` pins the resolved package versions for each platform. Commit it with
dependency changes and use `pixi install --locked` to reproduce that resolution;
the manifest specifies compatibility constraints, not a second list of exact pins.

From the repository root:

```bash
pixi install --locked
pixi run test
```

The default environment includes development tools. Tests disable external
LangSmith tracing and do not require model-server access. To run the app, copy
`.env.example` to `.env`, configure your model credentials and documents, then run:

```bash
pixi run dev
```

| Command | Purpose |
| --- | --- |
| `pixi run test` | Run non-browser tests; no browser download required |
| `pixi run web-install` | Install locked frontend dependencies before running browser tests |
| `pixi run web-build` | Build the preview for FastAPI |
| `pixi run browser-install` | Download headless Chromium for UI tests |
| `pixi run test-browser` | Run only browser tests |
| `pixi run test-full` | Run all tests, including browser tests |
| `pixi run test-cov` | Run all tests, including browser tests, with coverage |
| `pixi run lint` | Check with Ruff |
| `pixi run format-check` | Check formatting without editing files |
| `pixi run format` | Apply Black formatting |
| `pixi run typecheck` | Run Mypy |
| `pixi run security` | Run Bandit |
| `pixi run check` | Run non-browser tests, lint, formatting, type and security checks |
| `pixi run check-full` | Run the same checks with all tests, including browser tests |
| `pixi run dev` | Start the app with automatic reload |
| `pixi run start` | Start the app without reload |

For an individual test, use
`pixi run python -m pytest tests/test_guardrails.py -v`.
`pixi shell` opens an interactive shell inside the environment.

The `runtime` environment omits development tools:

```bash
pixi install --locked -e runtime
pixi run -e runtime start
```

Update dependencies through Pixi and review `pixi.toml` and `pixi.lock` together.
Keep both files in version control; never commit `.pixi/`. The LangChain
dependencies remain on the 0.3-compatible API family used by this application.
Starlette stays below 1.0 while the app uses the older `TemplateResponse`
calling convention. These compatibility bounds avoid an API migration as part
of environment setup.

## Profile preview

The existing chat stays at `/`. Build the preview before starting FastAPI
or running browser tests. Pixi supplies Node.js for development.

```bash
pixi install --locked
pixi run --locked web-install
pixi run --locked web-build
pixi run start
```

Open [the preview](http://127.0.0.1:8000/v2). No model, documents or
credentials are needed to explore the profile. Stop the server and run
`ENVIRONMENT=studio pixi run start` to try the second synthetic profile.
Restart without the override to return to the default. Docker builds the
preview in a separate stage. If you persist conversations, stop the old
process and back up the database before startup automatically upgrades
schema versions 1 and 2 to version 3. See the [storage guide](docs/conversations.md).

Edit `candidate` in your deployment's YAML file under `config/`. Environment
files override `base.yml` recursively, so review inherited values and replace
lists with `[]` to clear them. Restart after editing. See `config/studio.yml`
for a working example. The public endpoint `GET /api/v1/profile` exposes
`candidate.name` and the following fields from `candidate.profile` even if
the chat requires an invite.

- Set `role`, `bio`, `topics` and `accent` (`jade` or `indigo`).
- Use HTTPS URLs without credentials for `photo` and each `links` entry
  (`label`, `url`). Omit the photo to show initials. External photo hosts
  receive a request from the visitor's browser.
- Enable `overview` or `projects` in `actions` and provide matching text.
  Disabled details return null. These texts and the bio support Markdown
  paragraphs, emphasis, inline code, bullet lists and HTTPS links.
  Raw HTML and embedded images are disabled. Keep all copy public.
- Set `candidate.profile.architecture_panel: true` to show the collapsed
  “How it works” section in V2. It is off by default in both example profiles.
  Its examples work without chat or MLflow. Opening it makes no API calls.
- Enable `skills` to show the curated profile topics as a local skill card.
- Enable `summary` alongside `chat` to offer a confirmed professional summary.
  The preview sends `action: summary` with `style: bullet` to the message API.
  The shared generator asks for 4–6 concise, evidence-based bullets, or fewer
  when the documents are sparse. The preview renders Markdown lists without
  enabling generated links, images or HTML. The model may return plain text.
  Completed summaries count toward the conversation limit and inform follow-ups.
  They and their follow-ups are excluded from live RAG scoring.
- Enable `chat` to ask questions inline. The new conversation and message
  routes enforce this setting. The original page, its routes and `/resume`
  remain available independently.
- For selectable projects, enable both `chat` and `projects`. Add a public
  mapping under `candidate.profile`, for example
  `project_options: {route-watch: Route Watch}`. IDs use lowercase letters,
  digits and internal or trailing hyphens (up to 64 characters). Overriding
  `projects` or `project_options` replaces inherited project IDs. Include
  the matching evidence in your indexed documents.

Run `pixi run web-types` after API changes and commit `frontend/src/api.ts`.
`pixi run web-check` verifies generated types, lint, components, TypeScript
and the build. Follow with `pixi run browser-install` and `pixi run check-full`.
To roll back the preview, stop the app and restore the previous version,
its YAML configuration and its matching pre-upgrade conversation backup
if storage was enabled. Changes since that backup will be lost.

For frontend development, run `pixi run dev` and, in a second terminal,
`pixi run npm --prefix frontend run dev`. Open the Vite URL at `/v2/`.
Vite forwards the profile API, the original chat page and its requests
to FastAPI on port 8000.

## Message API

The preview at `/v2` and the original chat at `/` use the same authentication,
visitor cookie, retrieval pipeline, validation and conversation storage.
When invitations are configured, sign in through `POST /auth/login` first.
The server checks the HTTP-only visitor cookie and, for invited visitors,
the owning login session. A conversation ID or a shared invite alone never grants access.

| Method and path | Result |
| --- | --- |
| `POST /api/v1/conversations` | Create an empty chat (201) and establish the visitor cookie before inference. |
| `GET /api/v1/history` | List owned chats newest first, with short question previews, storage mode and configured retention limits. |
| `GET /api/v1/conversations` | List this visitor's active IDs in creation order. |
| `GET /api/v1/conversations/{id}` | Read the bounded list of completed turns, including public sources. |
| `PUT /api/v1/conversations/{id}/review` | Update sharing for one question or the chat (204). An unavailable scope returns 409. |
| `DELETE /api/v1/conversations/{id}` | Delete that chat and invalidate pending answers (204). |
| `POST /api/v1/messages` | Submit a question or confirmed summary and receive a completed turn. |

For example, replace the conversation ID below with the returned `id`.
Keep the cookie between requests and generate a fresh `client_message_id`
for each new question. Reuse it if the connection drops before you receive
the answer.

```json
{
  "action": "question",
  "conversation_id": "id-from-creation",
  "client_message_id": "example-1",
  "text": "Which tools did the team use?",
  "project_id": "route-watch"
}
```

The optional `project_id` must match an enabled project. The server adds
the configured name to the question for retrieval and generation. Input rules
apply to the visitor's text only, not to that name. Removing
the project chip stops adding it to new questions. Earlier turns remain in
context until cleared or aged out. Extra fields such as model names, system
instructions or file paths are rejected.

For a confirmed summary, send the same two IDs with a fresh message ID for
each new generation. The request uses the candidate documents directly.

```json
{
  "action": "summary",
  "conversation_id": "id-from-creation",
  "client_message_id": "example-2",
  "style": "bullet"
}
```

A successful summary returns `type: summary` with an empty source list.
A failed generation returns 502 and leaves the message ID available for retry.

The answer contains `type`, `request_id`, `client_message_id`, `project_id`,
`question`, `text` and `sources`. The server also returns the request ID in
`X-Request-ID`. Only the configured resume can link to `/resume`. Candidate
notes have a label only. Retrieval indicates which documents were available
to the model. It does not verify each claim. If no recognized passage has
text, the preview reports missing evidence instead of publishing a generated
claim. The model can still make mistakes when passages are present.

Open **Chat history** above the V2 conversation to switch chats. The check mark
identifies the current selection. **New chat** creates a separate empty conversation.
Use the trash button and confirm **Delete chat** to remove just that conversation,
including any pending answer. The [storage guide](docs/conversations.md)
explains expiry and what survives a reload. The original interface at `/`
keeps its own selection and clear action.

Tabs use Web Locks for initial setup and broadcast
change notifications without sending text or cookies. Login and logout
invalidate all chats for that visitor. Each conversation counts toward
`CONVERSATION_CAPACITY`. The default in-memory store loses this state at restart.

Handle 401 by signing in, 403 as disabled chat, 404 as an unavailable
conversation and 422 as invalid input. When a question breaks an input rule
such as the length limit, the 422 `detail` is a sentence to show the visitor.
Malformed requests return a list of field errors instead. A 409 can indicate
a busy, expired or reset chat, or a duplicate submission. Check
`X-Conversation-Status` and reload the conversation after an acknowledged
duplicate. For V2 questions and summaries, send the displayed full-chat
sharing state as `expected_full` (defaults to `false`). On 409 with
`X-Conversation-Status: review_changed`, reload and let the visitor review
the new sharing state before resubmitting. A 502 indicates an unsuccessful generation or a rejected answer
and 503 indicates capacity pressure.
Retry manually after reviewing the draft. Only completed turns consume a
client message ID.

### V2 message streams

V2 requests `Accept: application/x-ndjson` on the same POST. Omit the
header, send a wildcard or give JSON equal or higher explicit weight to
receive the usual JSON response. A zero stream weight disables streaming.
The body, visitor checks, sharing snapshot and retry ID are identical.

Read UTF-8 lines incrementally. A network chunk can split a character or
contain several lines. Each line is a JSON object with an `event` field.

| Event | Meaning |
| --- | --- |
| `start` | `request_id` matches the response header. |
| `progress` | Optional status update before `content`. Contains no model text or percentage. |
| `content` | `turn` is the complete public JSON turn, including sources, after validation and storage. |
| `complete` | Success. V2 reloads the transcript and review state. |
| `error` | Terminal failure with `status`, optional conversation `code` and a visitor-facing `detail` for rejected input. |

Before the stream opens, HTTP errors keep their usual status. After the
200 headers, check the terminal event. Treat a missing terminal event as
uncertain and reuse the same client message ID on retry. Only a complete
turn consumes the ID. For questions and summaries, the server validates
the whole result before sending it. It never streams token fragments.

By default, the server sends one `{"event":"progress"}` notification.
With `X-ChatCV-Progress: stages`, it sends multiple [stage updates](#how-it-works)
on the same stream. Clients should accept zero or more progress events
between `start` and `content`. A successful stream still requires both
`content` and `complete`.

The server awaits each write and holds at most one answer per stream.
A buffering proxy can delay feedback or disconnect detection.

**Stop answer** sends `DELETE /api/v1/conversations/{identifier}/streams/{request_id}`
for the current visitor's request and cancels the browser fetch. A disconnect
also releases admission. Cancellation or reset before the atomic commit
discards the pending result. The provider may keep computing until it returns
or times out. A completed turn survives a late stop or a lost final frame.
Check history after reconnecting. First-turn scoring requires a successful
response and uses the existing sampling and sharing rules.

The stop registry is local to the existing single worker. Forward DELETE and
disable proxy buffering for streams. No data migration or new settings are
required. Clients can revert to JSON by dropping the stream preference.

## Evaluation

ChatCV includes a local MLflow workflow for benchmarking RAG configurations on
a synthetic CV. It records answers and retrieved passages per run, supports
human review, and can score new runs with a judge selected against those reviews.

Start with the [local evaluation guide](docs/evaluation.md) for the commands
and MLflow views. The [evaluation code map](docs/evaluation.md#evaluation-code-map)
shows where to find the datasets, judges, review tools and trace exports.

## Optional live monitoring

The [local monitoring pilot](docs/live-monitoring.md) records outcomes for
`/chat` and `/api/v1/messages` in a separate MLflow experiment. It is off by
default. Start with synthetic data and inspect a first turn and a follow-up.
Selected first turns include the answer and retrieved passages. Project
questions and follow-ups receive technical reports only. An experimental
Ollama judge can score
them later. ChatCV keeps serving requests if the tracker goes offline.

## Continuous Integration

Pull requests targeting `main` and pushes to `main` or `develop` run Ruff,
Black, Mypy, Bandit and pytest with coverage using the locked Pixi environment.

Pushes to `main` additionally build the Docker image and verify that its
`/health` endpoint responds successfully. The Docker job is skipped in pull
requests. Images are not automatically published or deployed.

Run the same code-quality checks locally before opening a pull request:

```bash
pixi run --locked check
```

## Getting Started with Docker

**What you need:**
- Docker & Docker Compose
- A model endpoint: OpenAI, Ollama, or an OpenAI-compatible server/API

### 1. Get the Code
```bash
git clone https://github.com/FinnBehrendt/ChatCV.git
cd ChatCV
cp .env.example .env
```

### 2. Configure Your Model Endpoints

The copied `.env.example` uses `openai_compatible` for both chat and embeddings,
initially pointing to OpenAI's hosted API. Add the endpoint-specific keys:

```bash
# For the default hosted endpoints, both can contain the same OpenAI API key.
LLM_API_KEY="your_openai_api_key_here"
EMBEDDING_API_KEY="your_openai_api_key_here"

# Optional extras (leave empty if you don't need them)
LANGSMITH_API_KEY="your_langsmith_key"     # For advanced analytics
LANGSMITH_TRACING=false

GUARDRAILS_TOKEN="your_guardrails_token"   # Extra safety (slower build)
```

For a local model server, change the corresponding base URL and model instead.
Clear that role's API key if the local server does not require authentication.
See [Model endpoints](#model-endpoints) for short Ollama and vLLM examples.
`OPENAI_API_KEY` alone does not authenticate the compatible provider.
Keep comments on a separate line for empty values: use `LLM_API_KEY=`, not
`LLM_API_KEY= # comment`. Compose can interpret that comment as the actual key.

**Pro tip**: The app works fine without the optional stuff. Only add them if you actually need the features.

### 3. Make It Yours
- Swap out `data/CV_Demo.pdf` with your actual resume
- Edit `data/about_me.md` with extra info not in your CV (or delete it)
- Edit `config/base.yml` if you want to change file paths or naming
- replace `/static/default-avatar.png` with your profile picture

Set `data.cv_path` in `config/base.yml` to your PDF's filesystem path, for example
`data/my_cv.pdf`. The configured CV is publicly downloadable at `/resume` through
the **Download CV** link, including when invite-code authentication is enabled.
When using Docker, rebuild the image after replacing the PDF.

### 4. Start the App
```bash
docker compose up --build -d
```
Or build and run the image directly, without Compose:

```bash
docker build -t chatcv:local .
docker run --rm --env-file .env -p 8000:8000 chatcv:local
```

The multi-stage Dockerfile uses Pixi 0.64.0 and
`pixi install --locked -e runtime`. Only the installed runtime environment and
application files are copied into the final stage: no development tools,
installer caches, local planning notes or `.env` files. The app runs as a
non-root user and starts without installing or resolving dependencies.

Both `linux/amd64` and `linux/arm64` are covered by the lockfile. Docker uses the
host architecture by default. For an x86-64 cloud server, build explicitly with
`docker build --platform linux/amd64 -t chatcv:local .`.

Optional Guardrails Hub validators can still be installed using a build secret:

```bash
# GUARDRAILS_TOKEN must already be exported in your shell.
docker build --secret id=guardrails_token,env=GUARDRAILS_TOKEN -t chatcv:local .
```

These extra Hub packages and their model downloads are **not** locked by Pixi.
The token is mounted only during installation; the temporary configuration is
not copied into the runtime image. Downloaded model caches are not copied either,
so validators may need to download models again at runtime. Without this secret,
the app uses its existing basic validation fallback.

For development without Docker, use `pixi run dev` as described above.

### 5. Try It Out
Head to `http://localhost:8000` and start chatting with your resume!

## Model endpoints

The default `.env.example` uses OpenAI's hosted API. For local servers, select
one case below. `HOST` means `host.docker.internal` for ChatCV in Docker Desktop,
or `localhost` for local Pixi. Replace it before starting.

| Case | `LLM_PROVIDER` | URL setting | Model / timeout |
| --- | --- | --- | --- |
| Ollama compatible | `openai_compatible` | `LLM_BASE_URL=http://HOST:11434/v1` | `LLM_MODEL=qwen2.5:0.5b`, `LLM_TIMEOUT=120` |
| Ollama native | `ollama` | `OLLAMA_ENDPOINT=http://HOST:11434` | `LLM_MODEL=qwen2.5:0.5b`, `OLLAMA_TIMEOUT=120` |
| vLLM compatible | `openai_compatible` | `LLM_BASE_URL=http://HOST:8001/v1` | `LLM_MODEL=chatcv-model`, `LLM_TIMEOUT=120` |

Native Ollama **ignores `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_TIMEOUT`**.
Compatible APIs use `/v1` (API version), not `/api/chat`; the client adds the
request path. Clear `LLM_API_KEY` for keyless local servers; otherwise set that
endpoint's own key. Compatible clients never inherit `OPENAI_API_KEY`.

For **Ollama**, install it and run `ollama serve` if it is not already running.
In another terminal, download a model with `ollama pull qwen2.5:0.5b`.

For **vLLM**, install it in a suitable separate environment and start a server:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --served-model-name chatcv-model --port 8001 --host 127.0.0.1
```

These small models are setup examples, not quality recommendations. ChatCV starts
neither server. Compose has no `ollama` service: `http://ollama:11434` will not
resolve, and Ollama logs are in its own terminal, not `docker compose logs ollama`.
For remote servers use a reachable, protected hostname/interface. Never expose
an unauthenticated model API publicly.

Embeddings stay independent (`EMBEDDING_PROVIDER`, `EMBEDDING_BASE_URL`,
`EMBEDDING_MODEL`, `EMBEDDING_API_KEY`). Local chat alone does not make the app
offline. Apply `.env` changes with `docker compose up -d`, not `restart`.

CPU/GPU choices, Docker and native Mac options belong to the optional
[model-server tutorial](docs/tutorials/model-servers.md). The client contract is
text Chat Completions and text-input embeddings; see
[endpoint details](docs/model-endpoints.md) for compatibility limits.

## Starting ChatCV

Start Docker, then run Compose from the repository root. It automatically reads
`docker-compose.yml` and `.env`; Pixi is not required on the host:

```bash
docker compose up --build -d
docker compose ps -a
docker compose logs --tail 100 --follow chatcv
docker compose stop
```

Compose manages only ChatCV, not model servers or their hardware configuration.
The project name remains `chatcv` for existing deployments. `stop` does not remove
containers or volumes. Use `docker compose config --quiet` to validate the
configuration without printing secrets.

## Model configuration

### Existing adapter configurations

`LLM_PROVIDER=ollama` or `EMBEDDING_PROVIDER=ollama` uses `OLLAMA_ENDPOINT`
(no `/v1`) and `OLLAMA_TIMEOUT`. Neither uses the compatible URL settings.

Likewise, `openai` keeps the official endpoint and can use the shared
`OPENAI_API_KEY`. Role-specific keys override that shared key for this adapter.
The Python/YAML defaults retain this older configuration for compatibility;
the new `.env.example` explicitly selects the preferred compatible path.

### Configuration precedence

For model settings: process environment overrides `.env`, which overrides the
merged environment-specific and base YAML settings. Blank model variables leave
the YAML/default value unchanged. Supported variables are `LLM_PROVIDER`,
`LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_TIMEOUT`, `LLM_BASE_URL`, `OLLAMA_ENDPOINT`,
`OLLAMA_TIMEOUT`, `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_BASE_URL`
and `EMBEDDING_TIMEOUT`. Configure keys (`OPENAI_API_KEY`, `LLM_API_KEY`,
`EMBEDDING_API_KEY`) through process environment or `.env`, not public YAML files.

`LLM_TIMEOUT` configures OpenAI/compatible chat requests; `EMBEDDING_TIMEOUT`
configures OpenAI/compatible embeddings. `OLLAMA_TIMEOUT` configures native Ollama
chat and embedding requests. `OLLAMA_MODELS` is an Ollama server storage-directory
setting, **not** the name of the chat model. Use `LLM_MODEL` for model selection.

### Troubleshooting

Inspect the application without changing its files:

```bash
docker compose ps -a
docker compose logs --tail 100 chatcv
docker compose exec chatcv sh
```

Inside that shell, the application is in `/app`. Leave with `exit`. Changes inside
the container are not changes to your checkout and may be lost on recreation.
Do not share full `env`, `printenv`, `docker inspect` or resolved Compose output:
they can contain API keys. Do not install debugging packages into the runtime;
prefer its existing Python interpreter or debug locally with Pixi.

After editing environment variables, run `docker compose up -d` to recreate the
app with its updated configuration. A container restart alone does not reload `.env`.
An HTTP 401 from a model API indicates an authentication/configuration problem;
check the correct role key and ensure it is not an inline comment. Reaching
`/health` only verifies the web process, not a successful model request.

`docker compose logs` shows app logs only. Inspect model-server logs separately when needed.
Increasing the timeout may help with cold model loads, but does not fix an
incorrect endpoint or a missing model.

---

## Deploy to the Cloud

The Docker container runs anywhere. Deploy it to your favorite cloud platform - AWS, Azure, GCP, whatever works for you.

**Coming soon**: Step-by-step Azure deployment guide (because that's what I use).

---

## Access Control

Configure `INVITE_CODES` as one line of JSON in the environment or local
`.env`. Compose forwards the same setting. Replace any demo invites before
deployment. A shared active code grants access and shares a generation
budget. Each visit still owns its own conversations.

```dotenv
INVITE_CODES='{"replace-with-a-random-code":{"company":"Example","active":true}}'
```

Use `INVITE_CODES={}` for **intentional anonymous access**. The production
profile no longer ships an active invite. With the shipped production YAML,
omitting this setting now stops startup. Development without configured
invites remains anonymous. Invalid JSON, empty code names and missing or
non-boolean active flags fail startup. The process environment replaces
the entire list from `.env`, which takes precedence over profile and base
YAML. Lists never merge. Fix any malformed `.env` declarations before startup.
Check `GET /auth/status` in a fresh browser after changing access.

### Shared generation budget

One server-side token bucket covers `POST /chat`, `/summary`, `/job-match`
and `/api/v1/messages` (questions and summaries, JSON and NDJSON). It is
keyed by a digest of the authenticated invite, or by the ASGI client host
for anonymous traffic. Changing chats, cookies, ports or response formats
does not replenish a bucket. Anonymous clients sharing an IP compete for
one budget. A missing client address has a shared fallback bucket.

| Setting | Default | Effect |
| --- | --- | --- |
| `RATE_LIMIT_ENABLED` | `true` | Enforce admission. Disabling **removes** the quota. |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | 20 in production, 100 in development | Positive integer refill rate, continuous over time. |
| `RATE_LIMIT_BURST` | 5 | Positive integer capacity, initially full. |
| `JOB_MATCHING_ENABLED` | `true` | Set to `false` to hide the original job form and reject direct calls with 403. |

The two numeric settings override `rate_limit.requests_per_minute` and
`rate_limit.burst_limit`. The legacy `rate_limit_ms` is not a second server
limit. At production defaults five attempts can start immediately, then
one token returns every three seconds. This is a sustained rate with a
burst allowance, not a fixed count in every sliding minute.

A denied attempt returns [HTTP 429](https://www.rfc-editor.org/rfc/rfc6585#section-4)
with JSON `detail` and `Retry-After` in whole seconds before a stream opens
or inference starts. Wait at least that long before retrying. Other callers
may spend the next token first. A denial writes no turn and leaves the
client message ID available. Each admitted attempt costs one token even if
later validation, reservation or inference fails or the visitor stops it.
Reading history, signing in, deleting chats and stopping streams do not
spend tokens. Those endpoints need independent perimeter protection.

### Deployment limits and verification

- Run **one instance with one worker**. Restarting clears the in-memory
  budgets, including when chat history is persistent. The limiter tracks
  at most 4,096 identities. At capacity, new callers wait for a slot
  instead of evicting an active budget.
- The app uses the host supplied by ASGI. Configure [Uvicorn proxy trust](https://uvicorn.dev/settings/#http)
  only for your forwarding proxies. Overwrite untrusted forwarding headers
  at the edge and prevent direct access to the backend. Otherwise clients
  may all appear as the proxy or supply their own apparent IP.
- Default input ceilings are 1,000 characters for visitor questions and
  5,000 for job text. The legacy summary style allows 64 characters.
  Limit total body size at the proxy before JSON parsing.
- One attempt may trigger multiple provider calls. Distinct callers can
  generate concurrently. Set provider spending caps and upstream concurrency
  limits separately. In an emergency, block all four generation routes at
  the ingress or stop the app. Apply configuration changes by restarting
  Pixi or recreating the Compose service with `docker compose up -d`.
- Run `pixi run --locked python -m pytest -q tests/test_rate_limit.py tests/test_generation_limits.py`
  for virtual-clock saturation and recovery tests. The HTTP load test sends
  three waves of 60 requests through 12 client threads with a mocked model.
  It checks admission counts, not real provider or network throughput.

---

## How It Works

**The Stack:**
- FastAPI backend for the API
- Retrieval Augmented Generation (RAG):
  - ChromaDB as Database
  - OpenAI-compatible API for local or hosted chat and embedding models
- LangChain connecting the dots
- Guardrails to keep things professional and save

**Three paths in the preview**

- Skills reads public topics in the browser. It saves no turn and runs no model.
- A question uses recent history to search Chroma for relevant passages.
  The assistant validates the answer and stores the turn with public sources.
- After confirmation, Summary reads the candidate documents directly and
  stores the validated result. It skips Chroma and leaves the draft in place.

The index serves retrieval. Conversation history stores turns for follow-ups.
[Optional monitoring](docs/live-monitoring.md) can sample eligible requests.
[Evaluation](docs/evaluation.md) assesses quality separately from serving.

The panel opts into `X-ChatCV-Progress: stages` on the existing NDJSON
message request. Each progress frame carries only an event name, stage
(`request`, `retrieval`, `answer`, `summary`, `history`) and status
(`active`, `completed`, `skipped`, `failed`, `cancelled`). The display lasts
until another submission, conversation switch, reset or reload. The panel
falls back to examples if progress is missing, a step remains active at the
end of the request, or a retry recovers an already saved turn. No monitoring
service, judge or extra inference runs for the panel.

By default, conversations and logins live in memory and disappear at restart.
To retain full questions, summaries, answers and public sources across restarts,
set `CONVERSATION_DB=data/history/chat.sqlite3` locally or use the optional
`docker-compose.history.yml` override. Read the [storage guide](docs/conversations.md)
for cookie requirements, privacy, expiry, backup, restore and rollback.
Both modes require one process with one worker and no replicas. Tabs in the
same browser profile use `BroadcastChannel` change signals to refresh history.
Clear and successful login/logout reset context. External provider records
and diagnostic traces have separate lifecycles.

Pixi and container entrypoints explicitly select `--workers 1`. Startup rejects
other worker counts in `WEB_CONCURRENCY`, `UVICORN_WORKERS`, recognized CLI worker
flags and `GUNICORN_CMD_ARGS`. Keep ASGI lifespan enabled. These are practical
configuration checks, not detection of independently launched replicas: run only
one application instance. Distributed state remains out of scope.

Compose forwards the `CONVERSATION_*` settings below. Apply `.env` changes
with `docker compose up -d` to recreate the app when needed; `restart` alone
keeps the existing container environment.

Model context and the displayed transcript retain only the latest 20 completed
question/answer pairs. Set `CONVERSATION_MAX_TURNS` to a positive integer in
`.env` to change this window; restart the app after changing it.

Only successfully generated, validated answers enter conversation history.
Failed attempts appear as notices, not assistant turns, and retain the question
for editing or manual retry without changing earlier successful context.

Idle context expires after 30 minutes (`CONVERSATION_IDLE_MINUTES`, positive
integer). Successful turns and explicit resets renew the idle period; passive
reads and cookie preparation do not. Expiry is checked on access and before
accepting generated answers. A background sweep runs every minute.
Even active chats expire after 24 hours by default
(`CONVERSATION_RETENTION_HOURS`). The browser explains
the reset and preserves a submitted question for manual resubmission, without
automatically generating an answer using empty context.

At most 100 visitor conversations are tracked (`CONVERSATION_CAPACITY`, positive
integer; restart after changes). Creating a conversation first reclaims expired
entries; active histories are never evicted to admit another visitor. If still
full, new visitors receive HTTP 503 and keep their draft for a later manual
retry. Returning visitors whose state was reclaimed receive the expiry notice
before starting fresh. This limits tracked state, not already-running inference.

Only one chat generation may run per conversation. Overlapping requests receive
HTTP 409; the browser keeps the question for an explicit retry instead of
automatically resending it. Clear invalidates pending output but does not cancel
inference, so the conversation may remain busy until that request finishes.
A request reserves its conversation before waiting for a worker. Clear and
authentication changes invalidate queued work before model inference begins.
Browser session setup uses [Web Locks](https://www.w3.org/TR/web-locks/) to avoid
two fresh tabs creating different sessions. Use a browser supporting Web Locks
over HTTPS (or localhost for development); otherwise setup stops with a notice
and preserves the question.

---

## Want to Contribute?

Got ideas? Found bugs? Want to add features?

Just open an issue or send a PR. I'm always looking to make this better.

### Local commit checks

The test suite includes Chromium UI tests against a temporary local app with
synthetic documents and model responses (no API keys or model server needed).
From a fresh checkout, install the locked dependencies and headless browser
before running the full checks:

```bash
pixi install --locked
pixi run --locked web-install
pixi run --locked browser-install
pixi run --locked web-check
pixi run --locked check-full
```

The browser test tasks rebuild the preview automatically. For a direct
pytest invocation, run `pixi run --locked web-build` first. Repeat
`web-install` after the frontend lockfile changes.

On Linux, use `pixi run --locked browser-install-ci` if browser system libraries
are also needed (may require administrator access). CI performs this setup and
runs the full suite with coverage. Browser downloads are explicit, not an
installation or test side effect; repeat setup after a Playwright upgrade.
Playwright is development-only; the application Docker image does not include it.

After installing the Pixi environment, activate the Git hook once per clone so the CI doesn't yell at you:

```bash
pixi run --locked pre-commit install
```
To run all hooks manually:

```bash
pixi run --locked pre-commit run --all-files
```

Pixi must be available on the `PATH` of the terminal or Git client creating the
commit. The hook runs `check` without browser tests; run `check-full` before
opening a PR. CI always includes browser tests.

---

## Thanks To

- [LangChain](https://langchain.com/) for LLM magic
- [ChromaDB](https://www.trychroma.com/) for vector search
- [Guardrails AI](https://www.guardrailsai.com/) for keeping it safe

---

**Like this project? Give it a ⭐ - it helps more people find it!**
