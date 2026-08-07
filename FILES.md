# File Reference

What every file in this repo does, grouped by area. See `CLAUDE.md` for
architecture/commands and `README.md` for run instructions.

## Root

| File | What it does |
|---|---|
| `docker-compose.yml` | Local dev stack: redis, gateway, stt-service, tts-service, mock-booking-api, and the frontend (via nginx), wired together with env vars so the gateway points at the in-compose services instead of real ones. |
| `.env.example` | Template for the gateway's environment variables (Anthropic key, Redis host, service URLs, cache tuning). Copy to `.env`; never commit the filled-in version. |
| `.gitignore` | Excludes venvs, caches, `.env`, and any `secret-*.yaml` (except the `.example.yaml` templates) from version control. |
| `README.md` | Run instructions: local dev loop, backend tests, minikube/k3s deployment sequence, and the open integration questions. |
| `CLAUDE.md` | Guidance for Claude Code sessions working in this repo: commands and the architecture facts that need multiple files to piece together. |

## `backend/` — gateway service

### Project files

| File | What it does |
|---|---|
| `pyproject.toml` | Package metadata and dependencies (FastAPI, LangGraph, langchain-anthropic, redis, fastembed, httpx, pydantic) plus the `[dev]` extra (pytest, pytest-asyncio, fakeredis) and pytest config. |
| `Dockerfile.gateway` | Builds the gateway image: installs the package, copies `app/`, runs `uvicorn app.main:app`. |
| `Dockerfile.mock-booking` | Builds a standalone image that serves `tests/fixtures/mock_booking_api.py` on its own — used by docker-compose and the optional k8s mock deployment so the real booking API isn't required for local dev. |

### `backend/app/` — application code

| File | What it does |
|---|---|
| `main.py` | FastAPI entrypoint. Defines the app, wires the startup/shutdown lifespan to init/close the Redis checkpointer, adds permissive CORS (tighten before production), and exposes `/healthz` and the `/ws/voice` WebSocket route (delegates to `ws_handler.handle_voice_session`). |
| `config.py` | `pydantic-settings` `Settings` class — every env var the gateway reads (Anthropic key/model, Redis connection, STT/TTS service URLs, booking API base URL/key, cache TTLs and the semantic-cache similarity threshold) plus a `redis_url` property. Single `settings` instance imported everywhere else. |
| `ws_handler.py` | The whole WebSocket session lifecycle for one browser tab. Accepts the connection, assigns/reads `session_id` (doubles as the LangGraph `thread_id`), then loops: receive one binary audio frame per turn → transcribe (STT) → send transcript → run the LangGraph agent → send agent text → synthesize speech (TTS, cache-aware) → send audio → send `turn_end`. Catches STT/graph/TTS failures individually so one failing dependency degrades gracefully instead of killing the connection. |

#### `backend/app/agent/` — the LangGraph agent

| File | What it does |
|---|---|
| `state.py` | `ConversationState` TypedDict — the graph's shared state: `session_id`, `patient_id`, `messages` (reduced with `add_messages`), `user_utterance`, `route`, `cache_hit`/`cache_answer`, `booking_context`, `final_response_text`. |
| `graph.py` | Builds and compiles the StateGraph: registers every node, wires the conditional edges (`_route_after_intent`, `_route_after_cache_check`, `_route_after_booking_agent`), and exposes `get_compiled_graph()` (lazily compiles once, attaching the Redis checkpointer). |
| `llm.py` | Two cached factory functions: `get_llm()` (plain `ChatAnthropic`, model from `settings.llm_model`, used for routing and FAQ answers) and `get_booking_llm()` (same client with `BOOKING_TOOLS` bound, used by `booking_agent`). |
| `checkpointer.py` | Sets up the Redis-backed LangGraph checkpointer (`AsyncRedisSaver`) via an `AsyncExitStack` so it can be opened at FastAPI startup and closed cleanly at shutdown; `get_checkpointer()` returns the live instance. |
| `nodes/intent_router.py` | First node on every turn. Rule-based keyword match (booking verbs/doctor references) decides `faq` vs `booking` without an LLM call; only falls back to a one-word Haiku classification if no keyword matches. If `booking_context` shows a booking already in progress, skips straight to `booking` regardless of wording. Also the *only* node that appends the turn's `HumanMessage` to `messages`. |
| `nodes/semantic_cache_check.py` | `faq`-route only. Looks up the user's question in the Redis semantic cache; on a hit, sets `final_response_text` directly (no LLM call); on a miss, hands off to `faq_answer`. |
| `nodes/faq_answer.py` | Calls Claude Haiku 4.5 with the FAQ system prompt (company info + booking-process copy, cache-controlled for Anthropic prompt caching), then writes the new question/answer pair into the semantic cache. |
| `nodes/booking_agent.py` | Calls Claude Haiku 4.5 with the booking tools bound. If the reply has no tool calls, it's treated as the final turn: `final_response_text` is set and `booking_context` is cleared only if a terminal tool (`create_appointment`/`cancel_appointment`/`reschedule_appointment`) just ran — otherwise it's marked `{"in_progress": True}` so the next turn's `intent_router` stays on this branch. |
| `nodes/tool_executor.py` | Thin wrapper exposing LangGraph's prebuilt `ToolNode` over `BOOKING_TOOLS`, kept as its own module so the node list in `graph.py` matches the documented topology 1:1. |
| `nodes/response_finalizer.py` | Single exit point for every branch. Trims `final_response_text`, substitutes a fallback line if it's ever empty, and hands control back to the WebSocket handler for TTS. |
| `prompts/system_prompt.py` | Builds the three static system prompts (`FAQ_SYSTEM_PROMPT`, `BOOKING_SYSTEM_PROMPT`, `INTENT_ROUTER_SYSTEM_PROMPT`) once at import time — kept byte-identical across calls so Anthropic's prompt caching actually hits. |
| `prompts/faq_corpus.md` | The company/FAQ copy (about us, how booking works, policies, hours) injected verbatim into `FAQ_SYSTEM_PROMPT`. Placeholder content — replace with real company copy before launch. |
| `tools/booking_tools.py` | The five `@tool`-decorated functions bound to the booking LLM: `list_doctors`, `get_availability`, `create_appointment` (generates its own idempotency key), `cancel_appointment`, `reschedule_appointment`. Each is a thin pass-through to a module-level `BookingClient` instance. |

#### `backend/app/audio/` — STT/TTS clients

| File | What it does |
|---|---|
| `stt_client.py` | `STTClient.transcribe()` — POSTs the raw audio bytes to the STT service's `/transcribe` endpoint (as `audio.webm`, matching the browser's MediaRecorder output) and returns the transcript string. |
| `tts_client.py` | `TTSClient.synthesize()` — checks the Redis-backed `TTSCache` first; on a miss, POSTs text+voice to the TTS service's `/synthesize` endpoint, caches the returned WAV bytes, and returns them. |

#### `backend/app/services/` — shared infrastructure

| File | What it does |
|---|---|
| `redis_client.py` | `get_redis()` — a cached factory returning the single async Redis connection pool used across the process. |
| `booking_client.py` | `BookingClient` — the swappable REST client for the company's booking API. Assumes a conventional shape (`GET /doctors`, `GET /doctors/{id}/availability`, `POST /appointments`, `.../cancel`, `.../reschedule`) documented in its own docstring, since the real contract wasn't available when this was built. Accepts an optional `transport` so tests can point it at an in-process ASGI app instead of the network. Raises `BookingAPIError` on non-2xx responses. |
| `semantic_cache.py` | `SemanticCache` — embeds questions with `fastembed` (`BAAI/bge-small-en-v1.5`, CPU-only, no torch) and does a brute-force cosine-similarity search over entries stored in Redis (a set of entry IDs plus one JSON blob per entry). `lookup()` returns the best match above `settings.semantic_cache_similarity_threshold` (default 0.75, calibrated against this model); `store()` writes a new entry with a TTL. |
| `tts_cache.py` | `TTSCache` — exact-match cache keyed by `sha256(cache_version:voice:text)`, storing raw audio bytes in Redis with a TTL. Independent of the semantic cache; catches repeated response text regardless of which graph branch produced it. |

#### `backend/app/models/`

| File | What it does |
|---|---|
| `schemas.py` | Pydantic models shared across the booking integration: `Doctor`, `AvailabilitySlot`, `Appointment`, `CreateAppointmentRequest`, `RescheduleAppointmentRequest`, `CachedAnswer`. |

### `backend/tests/`

| File | What it does |
|---|---|
| `conftest.py` | Adds `backend/` to `sys.path` so `tests/` can import `app.*` without installing the package. |
| `fixtures/mock_booking_api.py` | Standalone FastAPI app stubbing the assumed booking contract in-memory (doctors list, availability slots, appointment create/cancel/reschedule, idempotency-key dedup, a `/_reset` test helper). Used by docker-compose, the optional k8s mock deployment, and `test_booking_tools.py`. |
| `test_booking_tools.py` | Exercises `BookingClient` against the mock booking API over `httpx.ASGITransport` (no real network): listing/filtering doctors, availability for an unknown doctor (404 → `BookingAPIError`), creating an appointment, idempotent create, cancel, reschedule. |
| `test_graph_routing.py` | Tests `intent_router`'s keyword routing and booking-in-progress short-circuit, its LLM fallback (with `get_llm` monkeypatched so no real API call happens), and the three pure conditional-edge functions from `graph.py`. |
| `test_semantic_cache.py` | Exercises `SemanticCache` against `fakeredis`: miss on an empty cache, exact-repeat hit, paraphrase hit, and an unrelated-question miss — the similarity threshold used here (0.72) is deliberately a hair below the production default (0.75) for a safety margin against embedding-version drift. |

## `stt-service/` — self-hosted speech-to-text

| File | What it does |
|---|---|
| `main.py` | FastAPI app wrapping `faster-whisper`. Loads the model (`base.en` by default, `int8` compute type) once at startup, exposes `/healthz` and `/transcribe` (writes the uploaded audio to a temp file, since faster-whisper's ffmpeg-based decoder needs a file path, then returns the joined segment text). |
| `requirements.txt` | `fastapi`, `uvicorn`, `faster-whisper`, `python-multipart`. |
| `Dockerfile` | Installs `ffmpeg` (needed for decoding) plus the Python deps, then bakes the Whisper model into the image at build time so pods don't need network access to Hugging Face at startup. |

## `tts-service/` — text-to-speech (Microsoft edge-tts)

| File | What it does |
|---|---|
| `main.py` | FastAPI app wrapping the `edge-tts` package. `/synthesize` calls `edge_tts.Communicate(text, voice).stream()`, concatenates the audio chunks, and returns them as `audio/mpeg` (mp3). No model loaded at startup — unlike stt-service, this pod calls out to Microsoft's Edge TTS service over the network on every request, rather than running anything locally. Default voice `en-IN-NeerjaNeural`, overridable via `TTS_VOICE` env var or the `voice` field in the request body. |
| `requirements.txt` | `fastapi`, `uvicorn`, `edge-tts`. |
| `Dockerfile` | Installs deps and copies `main.py` — no build-time model download needed since edge-tts has nothing to bake in. |

## `frontend/` — browser client

| File | What it does |
|---|---|
| `index.html` | The single page: a status line, a scrolling conversation panel, and the push-to-talk button. Sets `window.GATEWAY_WS_URL` (defaulting to the gateway's compose port or k8s NodePort based on the current page's port) before loading `main.js`. |
| `src/main.js` | All client logic, no build step: opens the WebSocket (auto-reconnects), handles push-to-talk recording via `MediaRecorder` (records on press, sends the full blob as one binary frame on release), renders incoming JSON control frames as chat bubbles, and queues/plays incoming binary audio frames one at a time. |
| `src/styles.css` | Chat-bubble layout, light/dark theming via `prefers-color-scheme`, and the recording-state style for the talk button. |
| `Dockerfile` | Serves the static files with `nginx:alpine`. |

## `deploy/k8s/` — Kubernetes manifests (minikube/k3s)

| File | What it does |
|---|---|
| `namespace.yaml` | Creates the `voice-booking` namespace everything else deploys into. |
| `configmap-app-config.yaml` | Non-secret env vars shared by the gateway: LLM model name, Redis host/port, STT/TTS service URLs, TTS voice, cache thresholds/TTLs, log level. |
| `secret-anthropic.example.yaml` | Template for the `ANTHROPIC_API_KEY` secret — copy to `secret-anthropic.yaml`, fill in, apply; never commit the real one. |
| `secret-booking-api.example.yaml` | Template for the booking API base URL/key secret — same copy-and-fill pattern; point at `mock-booking-api` for local testing. |
| `redis-pvc.yaml` | 2Gi `PersistentVolumeClaim` for Redis so cached state/data survives pod restarts. |
| `redis-deployment.yaml` | Single-replica Redis deployment (`Recreate` strategy, since the PVC is `ReadWriteOnce`), with a `redis-cli ping` readiness probe. |
| `redis-service.yaml` | ClusterIP service exposing Redis at `redis:6379` to the rest of the cluster. |
| `gateway-deployment.yaml` | The gateway Deployment: pulls config from the ConfigMap and both Secrets, `/healthz` readiness/liveness probes, resource requests/limits sized for a local cluster. |
| `gateway-service.yaml` | NodePort service (30800) exposing the gateway outside the cluster for local access. |
| `gateway-hpa.yaml` | CPU-based HPA for the gateway (min 1, max 3) — capped conservatively since a single-node local cluster has no cluster autoscaler. |
| `stt-deployment.yaml` | STT service Deployment with a longer readiness probe delay (model load on startup) and CPU/memory sized for faster-whisper. |
| `stt-service.yaml` | ClusterIP service for the STT pod. |
| `stt-hpa.yaml` | CPU-based HPA for STT (min 1, max 2). |
| `tts-deployment.yaml` | TTS service Deployment, sized much lighter than STT since edge-tts is I/O-bound (an outbound call per request) rather than running a local model. |
| `tts-service.yaml` | ClusterIP service for the TTS pod. |
| `tts-hpa.yaml` | CPU-based HPA for TTS (min 1, max 2). |
| `frontend-deployment.yaml` | Static frontend Deployment (nginx serving the built image). |
| `frontend-service.yaml` | NodePort service (30080) exposing the frontend for local access. |
| `mock-booking-api-deployment.yaml` | Optional Deployment + Service for the mock booking API stub, so the full booking flow can be smoke-tested in-cluster before real credentials exist. |
| `ingress.yaml` | Optional nginx Ingress routing `/` to the frontend and `/ws` to the gateway — noted as a second pass after NodePort access works, since mic access needs a secure context (TLS) once you're past `localhost`. |
