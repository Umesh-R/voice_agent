# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A voice AI agent for a Bangalore-based online doctor-appointment-booking
company. Browser mic in/out over a WebSocket, a LangGraph agent that either
answers company/FAQ questions or drives a booking flow against the company's
REST API, budget-friendly STT/TTS (self-hosted faster-whisper + free
Microsoft edge-tts), and Redis doing triple duty as the LangGraph
checkpointer, FAQ semantic cache, and TTS audio cache. Designed to run on a
local Kubernetes cluster (minikube/k3s).

## Commands

All backend work happens inside `backend/`.

```bash
# Install (editable, with test deps)
cd backend
pip install -e ".[dev]"

# Run the full test suite
pytest

# Run a single test file / test
pytest tests/test_graph_routing.py
pytest tests/test_booking_tools.py::test_create_appointment_idempotent -v
```

`tests/test_semantic_cache.py` downloads a small embedding model
(`BAAI/bge-small-en-v1.5` via `fastembed`) on first run and caches it locally
afterwards -- it needs network access once. Everything else in `tests/` runs
fully offline against `tests/fixtures/mock_booking_api.py`.

```bash
# Fast local loop: redis + gateway + stt + tts + mock booking API + frontend
cp .env.example .env   # fill in ANTHROPIC_API_KEY
docker compose up --build
# frontend: http://localhost:8080, gateway ws: ws://localhost:8000/ws/voice

# Deploy to minikube/k3s -- see README.md for the full build+apply sequence
minikube start
eval $(minikube docker-env)
docker build -f backend/Dockerfile.gateway -t voice-booking-gateway:local backend/
kubectl apply -f deploy/k8s/
```

There is no separate lint/typecheck config in this repo yet -- don't invent
commands for tools that aren't wired up.

## Architecture

### Process topology

Five deployable units, each independently scalable in `deploy/k8s/`:
`frontend` (static nginx), `gateway` (FastAPI, hosts the LangGraph agent
in-process), `stt-service` (faster-whisper), `tts-service` (edge-tts),
`redis`. There is no separate "agent" service -- LangGraph runs inside the
gateway process; conversation state lives in Redis so the gateway itself is
stateless and can scale horizontally.

WebSocket protocol (`backend/app/ws_handler.py`, `frontend/src/main.js`) is
deliberately push-to-talk, not continuous streaming: one binary WS message
per user utterance (a full recorded audio blob), server replies with JSON
control frames (`transcript`, `agent_text`, `booking_update`, `error`,
`turn_end`) interleaved with one binary WS message carrying the synthesized
reply audio. `session_id` (query param, generated client-side and persisted
in `sessionStorage`) doubles as the LangGraph `thread_id`.

### The LangGraph agent (`backend/app/agent/`)

Graph wiring lives in `graph.py`; state schema in `state.py`. Node flow:

```
intent_router -> (faq) semantic_cache_check -> [hit: response_finalizer | miss: faq_answer -> response_finalizer]
              -> (booking) booking_agent <-> tool_executor (loop until no tool_calls) -> response_finalizer
```

Key things that aren't obvious from any single file:

- **`intent_router` is the only node that appends the current turn's
  `HumanMessage` to state.** `faq_answer` and `booking_agent` only ever
  append their own response message(s). This avoids double-appending the
  user's message across a `booking_agent <-> tool_executor` loop -- don't
  add message-appending logic to those other nodes.
- **Routing is rule-based first** (keyword match in `intent_router.py`),
  falling back to a one-word Haiku classification only on ambiguous input,
  specifically to avoid paying an LLM call just to route every turn.
- **`booking_context` is a coarse in-progress marker**, not structured
  slot data (no doctor/date/time fields tracked there). It's set to
  `{"in_progress": True}` whenever `booking_agent` responds without a tool
  call but no terminal tool (`create_appointment`/`cancel_appointment`/
  `reschedule_appointment`) has just completed, so `intent_router` can
  short-circuit straight back to the booking branch on the next turn
  instead of re-classifying (see `_TERMINAL_TOOLS` in `booking_agent.py`).
- **Mid-booking interruptions are handled entirely in `intent_router`**,
  never by the booking LLM: an off-topic question during a booking gets a
  canned "exit the booking?" confirmation (route `finalize` goes straight
  to `response_finalizer`, zero LLM calls). A yes resets `booking_context`
  and answers the question on the faq branch prefixed with a reset notice;
  a no (or anything unclear -- never reset without an explicit yes) marks
  the booking `paused`, and every subsequent faq answer is suffixed with an
  offer to continue until the user resumes booking. The flow's state
  (`awaiting_exit_confirmation`, `pending_question`, `paused`) lives inside
  `booking_context`; the wrapping text is applied via `response_prefix` /
  `response_suffix` in `response_finalizer`.
- **The semantic cache is only ever read/written on the `faq` branch.**
  Booking answers are user- and date-specific and must never be cached.
- **Prompt caching**: both `FAQ_SYSTEM_PROMPT` and `BOOKING_SYSTEM_PROMPT`
  (`agent/prompts/system_prompt.py`) are attached to their `SystemMessage`
  with `cache_control: {"type": "ephemeral"}` and built once at import time.
  Keep them byte-identical across calls -- only append new content after
  them -- or Anthropic's prompt cache won't hit.
- **TTS caching happens outside the graph entirely**, in
  `app/audio/tts_client.py`, keyed by a hash of (text, voice, cache
  version). It's orthogonal to the semantic cache and catches repeats
  across different response paths.

### Booking API integration (`backend/app/services/booking_client.py`)

The company's real booking API contract was not available when this was
built. `BookingClient` assumes a conventional REST shape (documented in its
docstring: `GET /doctors`, `GET /doctors/{id}/availability`,
`POST /appointments`, `POST /appointments/{id}/cancel`, etc.) and isolates
that assumption in this one file plus `app/models/schemas.py`. LangGraph
tools in `agent/tools/booking_tools.py` only depend on `BookingClient`'s
method signatures, not on the wire format, so swapping in the real API
should only require editing these two files.

`tests/fixtures/mock_booking_api.py` is a standalone FastAPI stub
implementing the assumed contract (with idempotency-key dedup on
`create_appointment`) -- used by `docker-compose.yml`, the optional
`deploy/k8s/mock-booking-api-deployment.yaml`, and `test_booking_tools.py`
(via `httpx.ASGITransport`, no real network).

### Semantic cache (`backend/app/services/semantic_cache.py`)

Embeddings via `fastembed`'s `BAAI/bge-small-en-v1.5` (CPU, no torch
dependency, kept lightweight deliberately for a budget local-cluster pod).
Similarity search is brute-force cosine over cached entries in Python, not
a Redis vector index -- plain `redis:7-alpine` is enough at FAQ-corpus scale;
swap to RedisVL/Redis Stack only if the corpus grows large.

**The similarity threshold (`semantic_cache_similarity_threshold`, default
0.75 in `config.py`) is calibrated against this specific embedding model**:
real paraphrases of FAQ questions score ~0.75-0.78 cosine similarity here,
unrelated questions ~0.65-0.70. If the embedding model ever changes,
re-measure and re-tune this threshold rather than assuming a "generic"
value like 0.9 -- that was tried first and was too strict to ever catch a
paraphrase.

### STT/TTS services (`stt-service/`, `tts-service/`)

**STT is self-hosted and CPU-only** (faster-whisper `base.en`/`small.en`) to
keep marginal cost near zero. Its Dockerfile bakes the model into the image
at build time, so the pod doesn't depend on outbound network access at
startup or per-request.

**TTS is `edge-tts`** -- Microsoft's free online neural voices, no API key.
Unlike STT, this is *not* self-hosted: `tts-service/main.py` calls out to
Microsoft's Edge TTS endpoint on every `/synthesize` request, so the pod
needs outbound network access and synthesis latency includes a network
round trip. It's free and near-zero-maintenance (no model/voice to bake in
or update), which is why it was chosen over self-hosting something like
Piper -- but it's a different tradeoff (external dependency, not offline)
worth knowing about if this ever needs to run somewhere without egress.
Default voice is `en-IN-NeerjaNeural` (`TTS_VOICE` env var / `config.py`).

`app/audio/stt_client.py` / `tts_client.py` are the swap points if either
service is ever replaced (Groq Whisper, Deepgram, Google/Amazon TTS,
self-hosted Piper again, etc.) -- keep their method signatures stable so
that's a config change, not a rewrite.
