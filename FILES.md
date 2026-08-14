# File Reference

What every file in this repo does, grouped by area. See `CLAUDE.md` for
architecture/commands and `README.md` for run instructions.

Two conventions worth knowing before reading the tables:

- **Handoff is currently disabled.** `nodes/handoff.py` and
  `services/handoff_log.py` are still here and still work standalone, but
  nothing calls them: every call site is commented out and marked
  `handoff (disabled)`. Rows below say "dormant" where that applies.
- **Push-to-talk is legacy.** `/ws/voice` (`ws_handler.py`) predates the
  chatbot conversion and is kept for backwards compatibility; live work
  goes through `/ws/session/{thread_id}` (`session_ws.py` +
  `voice_pipeline.py`).

## Root

| File | What it does |
|---|---|
| `docker-compose.yml` | Local dev stack: redis, gateway, stt-service, tts-service, mock-booking-api, and the frontend (nginx), wired with env vars so the gateway points at the in-compose services. |
| `.env.example` | Template for the gateway's environment variables — every field of `app/config.py`, grouped and commented. Copy to `.env`; never commit the filled-in version. |
| `.gitignore` | Excludes venvs, caches, `.env`, and any `secret-*.yaml` (except the `.example.yaml` templates). |
| `README.md` | Run instructions: local dev loop, backend tests, minikube/k3s build+apply sequence, open integration questions. |
| `CLAUDE.md` | The one doc kept current: commands plus the architecture facts that take several files to piece together. |
| `FILES.md` | This file. |

## `backend/` — gateway service

### Project files

| File | What it does |
|---|---|
| `pyproject.toml` | Package metadata and dependencies (FastAPI, LangGraph + Redis checkpointer, langchain-anthropic, redis, fastembed, dateparser, numpy, prometheus-client, OpenTelemetry), the `[dev]` extra (pytest, pytest-asyncio, fakeredis), the `[voice]` extra (silero-vad + torch, optional), and pytest config (`asyncio_mode = "auto"`). |
| `Dockerfile.gateway` | Builds the gateway image. Installs `.[voice]` from the PyTorch **CPU** wheel index (the default index would pull gigabytes of CUDA packages this pod can never use), copies `app/`, runs uvicorn. |
| `Dockerfile.mock-booking` | Standalone image serving `tests/fixtures/mock_booking_api.py`, so docker-compose and the optional k8s mock deployment can run the booking flow without the real API. |

### `backend/app/` — application code

| File | What it does |
|---|---|
| `main.py` | FastAPI entrypoint. Lifespan inits tracing + the Redis checkpointer and installs a SIGTERM handler that flips the pod into draining. Routes: `/healthz`, `/readyz` (503 while draining), `/metrics`, `/internal/audit`, `/internal/cache-samples`, `/internal/sessions/{id}/replay`, the legacy `/ws/voice`, and `/ws/session/{thread_id}`. (`/internal/handoffs` is commented out — dormant.) |
| `config.py` | `pydantic-settings` `Settings` — every env var the gateway reads (LLM, Redis, STT/TTS URLs and transport, booking API, idempotency, slot validation, confirmation, cache tuning, confidence gating, ws limits, VAD segmentation, audit, observability) plus a `redis_url` property. One `settings` instance imported everywhere. |
| `session_ws.py` | The live transport, `/ws/session/{thread_id}`. Owns all turn state; processes messages inline off the receive loop, which caps concurrent turns per session at 1 structurally. Handles `text_input`, `audio_frame` (validated, rate-limited, fed to a lazily built `VoicePipeline`), `mode_change`, the `playback_*` acks (forwarding `playback_complete` to the pipeline), and advisory `barge_in`. Emits `state`, `token`, `transcript_final`, `turn_complete`, `error`. Reads `patient_id` / `tz` off the query string into graph state. |
| `voice_pipeline.py` | Continuous-voice turn machine for open-mic mode: frames → `Segmenter` → soft/hard endpointing → STT → confirmation-safety gate → graph turn with streamed sentence TTS. Owns barge-in (cancels playback, TTS, and the LLM stream, then truncates history to what was actually heard) and the `speaking` flag that gates it. The graph is never told any of this exists. |
| `ws_handler.py` | Legacy `/ws/voice` push-to-talk lifecycle: one binary blob per utterance → STT → graph → `agent_text` → synthesized audio. Also owns the per-session tool-error streak in Redis and the `show_text_input` fallback frame. |
| `streaming.py` | ContextVar token sink. The handler installs an async sink for the turn; only response-generating LLM calls opt in via `traced_llm_invoke(..., stream_to_client=True)`. Degrades to a plain `ainvoke` with no sink or a non-streaming LLM. Streamed tokens are a UX preview — `turn_complete` carries the authoritative text. |

#### `backend/app/agent/` — the LangGraph agent

| File | What it does |
|---|---|
| `WORKFLOW.md` | Narrative walkthrough of the graph: topology, state table, per-route LLM-call cost. |
| `state.py` | `ConversationState` TypedDict: identity (`session_id`, `patient_id`, `modality`, `turn_id`, `user_timezone`), `messages` (reduced with `add_messages`), routing (`route`, `cache_hit`/`cache_answer`, `booking_context`), response assembly (`final_response_text`, `response_prefix`/`suffix`), gating (`input_confidence`, `stt_gate`, `consecutive_low_confidence`, streak counters), confirmation (`pending_action`, `rejected_slots`, `confirm_outcome`, `confirmation_audit`, `prompt_playback`), and the dormant handoff flags. |
| `graph.py` | Builds and compiles the StateGraph: node registration, the pure conditional-edge functions (`_route_after_gate`, `_route_after_intent`, `_route_after_cache_check`, `_route_after_booking_agent`, `_route_after_prepare`, `_route_after_resolve`), and `get_compiled_graph()` (compiles once, attaching the Redis checkpointer). The handoff node and its edge are commented out. |
| `llm.py` | Cached factories `get_llm()` (routing/FAQ) and `get_booking_llm()` (tools bound), plus `message_text()` — flattens Anthropic content blocks to plain text, which streamed and tool-calling responses always are. |
| `checkpointer.py` | Redis-backed `AsyncRedisSaver` opened via an `AsyncExitStack` at FastAPI startup and closed at shutdown; state is keyed by `thread_id == session_id`, which is what lets the gateway stay stateless. |
| `nodes/confidence_gate.py` | First node on every turn. Gates STT confidence against a stake-dependent tier table (stake derived from `booking_context`), with bounded escalation via `consecutive_low_confidence`: re-prompt, then an offer to spell/say digits. Re-prompt turns carry their canned text straight to `response_finalizer` — zero LLM calls. The degradation triggers that used to escalate to a human are commented out (dormant). |
| `nodes/intent_router.py` | Rule-based keyword routing (`faq` vs `booking`) with a one-word Haiku fallback only on ambiguous input; short-circuits to `booking` while `booking_context` is live. Owns the whole mid-booking interruption flow (canned exit-confirmation, reset-vs-pause, the prefix/suffix wrapping) and is the only node that appends the turn's `HumanMessage`. |
| `nodes/semantic_cache_check.py` | `faq`-route only. Looks the question up in the semantic cache; a hit sets `final_response_text` with no LLM call. Turns carrying user state (active/paused booking, pending confirmation) skip the cache entirely. |
| `nodes/faq_answer.py` | Answers with Claude Haiku 4.5 under the FAQ system prompt (ephemeral cache breakpoint, one variant per modality), then writes the Q/A pair into the semantic cache. |
| `nodes/booking_agent.py` | Drives the booking conversation with the booking tools bound; loops with `tool_executor` until the model replies without a tool call. Maintains `booking_context` (`{"in_progress": True}` unless a terminal tool just completed — see `_TERMINAL_TOOLS`) and appends the session's identity message *after* the cached system prompt so the prompt cache still hits. |
| `nodes/confirmation.py` | `confirmation_prepare` validates a proposed terminal tool call before asking (slot parse + `BookingSlots` + availability), auto-rejects anything in `rejected_slots`, answers the pending `tool_call` with a `ToolMessage` to keep the tool-use protocol valid, and reads back only the discriminating fields. `confirmation_resolve` is pure token matching (zero LLM calls) with a stricter bar for cancellations — the user must state the appointment's date. |
| `nodes/tool_executor.py` | Thin wrapper over LangGraph's prebuilt `ToolNode` for `BOOKING_TOOLS`, kept as its own module so the node list matches the documented topology 1:1. Tool failures become error `ToolMessage`s rather than aborting the turn. |
| `nodes/response_finalizer.py` | Single exit point for every branch. Normalizes the text, applies `response_prefix`/`response_suffix` and the gate's readback prefix, and substitutes a fallback line if the text is ever empty. |
| `nodes/handoff.py` | **Dormant.** Packaged the transcript plus all partial booking state into the handoff log and set `handed_off`. Still importable and still tested standalone in principle, but unreachable from the graph. |
| `prompts/system_prompt.py` | The four static prompt variants (`{FAQ,BOOKING}_SYSTEM_PROMPT_{TEXT,VOICE}`) plus the router's classifier prompt, built once at import from a shared `_FAQ_CORE` / `_BOOKING_CORE` with only a formatting suffix differing. Byte-stability here is what makes Anthropic's prompt cache hit. |
| `prompts/faq_corpus.md` | Company/FAQ copy injected verbatim into the FAQ prompt (no retrieval step at this size). **Placeholder content** — replace before launch; editing it changes both the prompt-cache prefix and the semantic cache's version hash. |
| `tools/booking_tools.py` | The five `@tool` functions bound to the booking LLM: `list_doctors`, `get_availability`, `create_appointment`, `cancel_appointment`, `reschedule_appointment`. Enforces the structural rules at the boundary: dates resolved locally with `dateparser` in the user's timezone, `BookingSlots` validation before any network call, idempotency keys derived from the proposal, `patient_id` from the session preferred over anything the model supplies, and audit records for state-changing calls. |

#### `backend/app/audio/` — the voice adapter (transport side, never imported by nodes)

| File | What it does |
|---|---|
| `segmenter.py` | VAD-driven utterance segmenter: a state machine over frame-level speech probabilities emitting SOFT and HARD endpoint events. Keeps a pre-roll ring buffer (VAD fires *after* onset, so without it short confirmations lose their first phoneme). VAD is injected, so tests drive it with scripted probabilities. Also `pcm_to_wav`. |
| `endpointing.py` | `looks_incomplete(text, agent_state)` — the completeness check run at a soft endpoint. Rules first, deliberately: inspectable, free, and every verdict is logged with its interim text, which is the eval set if this ever needs a model. |
| `sentence_stream.py` | `SentenceBuffer` accumulates tokens to speakable boundaries so synthesis starts before generation finishes. Every `AudioChunk` carries the `char_start`/`char_end` of the response text it represents — load-bearing, because barge-in history truncation has no other way to know what was heard. |
| `confirmation_safety.py` | Transport-side gate on confirmation-shaped utterances: allowed through only if the readback's playback completed *before* the user started speaking and STT confidence clears the floor. Otherwise playback stops and the proposal is re-read unchanged. A rejected confirmation never reaches the graph. |
| `speech_text.py` | Sanitizes text for TTS. The structural guarantee that markdown never reaches the synthesizer — needed because the semantic cache is modality-independent, so an answer written for chat can later be spoken. |
| `stt_client.py` | The STT swap point. Two transports selected by `STT_TRANSPORT`: `http` (direct POST) and `queue` (audio blob + options in Redis keys, only the job id through `stt:queue`, reply via BLPOP on `stt:result:{id}`). Returns the stable `TranscriptionResult`. |
| `stt_prompt.py` | Builds the decoder `initial_prompt` from the checkpointed booking state — free accuracy on short utterances, and the reason `condition_on_previous_text` stays off (it hallucination-loops across segments). |
| `tts_client.py` | The TTS swap point: checks the exact-hash TTS cache, then POSTs to the TTS service on a miss. (Its module docstring still says "Piper" — the service has been edge-tts since.) |

#### `backend/app/models/`

| File | What it does |
|---|---|
| `schemas.py` | Pydantic models for the booking integration: `Doctor`, `AvailabilitySlot`, `Appointment`, `CreateAppointmentRequest`, `RescheduleAppointmentRequest`, `CachedAnswer`. |
| `slots.py` | `BookingSlots` — tz-aware validation at the tool boundary before any network call (minimum lead time, clinic business hours, open weekdays), with *speakable* error messages so the agent can ask the right follow-up. "now" and the tunables are injectable via pydantic validation context, so tests are deterministic. `speakable_errors()` renders failures for the model. |

#### `backend/app/observability/`

| File | What it does |
|---|---|
| `__init__.py` | The public surface: the `traced_*` wrappers, `record_*` helpers, metric observers, and tracing setup, re-exported so call sites import from one place. |
| `instrument.py` | `traced_node`, `traced_tool`, `traced_llm_invoke` — each opens an OTel child span *and* records timings into the active collector, degrading to plain execution when neither is configured. |
| `metrics.py` | Every Prometheus metric, rendered at `/metrics`. Counters are declared without the `_total` suffix because `prometheus_client` appends it — that is the wire contract, not a bug. |
| `tracing.py` | Exporter-driven tracer setup (`OTEL_EXPORTER`: `none` / `console` / `otlp`); `none` leaves the global no-op tracer in place, so spans cost almost nothing. Documents the per-turn span layout. |
| `turn_context.py` | `TurnCollector` plus the ContextVar that holds it and the module-level `record_*` helpers. Keeps observability entirely out of LangGraph state (which is checkpointed and must stay JSON-serializable); every helper no-ops with no collector active. |
| `turn_trace.py` | `TurnTrace`, built from the collector at end of turn and emitted twice: as Prometheus observations and as one structured JSON log line (`turn_trace`) that works as a flight recorder with no OTLP backend. |

#### `backend/app/services/` — shared infrastructure

| File | What it does |
|---|---|
| `WORKFLOW.md` | Narrative comparison of the three Redis caches (semantic FAQ, TTS audio, checkpointer). |
| `redis_client.py` | `get_redis()` — the one cached async connection pool for the process. |
| `booking_client.py` | The swappable REST client for the company's booking API and the single place its assumed contract lives (the real one wasn't available at build time). Accepts an injected `transport` so tests can target an in-process ASGI app. Raises `BookingAPIError` on non-2xx. |
| `semantic_cache.py` | `SemanticCache`: fastembed `BAAI/bge-small-en-v1.5` embeddings, brute-force cosine over Redis-stored entries. Entries are namespaced and versioned by a content hash of the FAQ source, so a corpus edit orphans stale answers instantly; near-threshold lookups are sampled for tuning; `cache_eligible()` keeps user-state-conditioned turns out. |
| `lexical_guard.py` | The precision guard in front of every semantic hit: query and cached question must agree on negation, the exact set of numbers, and policy-term *classes* (money/refund/penalty/insurance). Classes, not raw tokens, so real paraphrases survive. |
| `cache_tuning.py` | Pure threshold-sweep math over labeled question pairs → precision/recall curve. Unit-testable with a fake embedder; the CLI wrapper is `scripts/cache_threshold_sweep.py`. Writes no config — a human picks the threshold. |
| `tts_cache.py` | Exact-match audio cache keyed by `sha256(cache_version:voice:speed:text)` (currently `v2`), with a week-long TTL. Orthogonal to the semantic cache; catches repeated response text from any branch, and in streaming mode caches per sentence. |
| `slot_parser.py` | Resolves relative date/time expressions ("next Thursday", "tomorrow at 2") with `dateparser` against an explicit `RELATIVE_BASE` in the user's timezone — the LLM never does calendar math. Parses in the user's zone, stores and transmits UTC. |
| `idempotency.py` | Two-layer idempotency: a Redis claim keyed on the *semantic content* of the operation (never a fresh UUID), plus the same key sent as an `Idempotency-Key` header. Also what makes LangGraph checkpoint replays safe. Read its docstring on the residual crash window before changing key derivation. |
| `audit_log.py` | Capped Redis list of one record per state-changing operation, written from two halves (the confirmation node's decision half, the tool's execution half) so an operator can reconstruct a booking decision from logs alone. Served at `GET /internal/audit`. |
| `session_replay.py` | Per-turn {audio, transcript, agent state} in Redis, **off by default** (recorded audio is user data). Audio blobs live in sibling keys so fetching transcripts doesn't drag megabytes through Redis. Its `next_turn_idx` runs regardless of the flag — it's the per-session turn counter behind `TurnTrace`, kept in Redis so numbering survives reconnects and scaling. |
| `latency_report.py` | Pure fit of STT latency against audio duration: encoder floor (intercept) vs decoder slope, plus percentiles, short-utterance stats, and SVG rendering. Tells you whether `max_segment_ms` is set right. CLI wrapper: `scripts/stt_latency_report.py`. |
| `handoff_log.py` | **Dormant.** Capped Redis list of handoff packages (reason + transcript + partial slots), meant to be grouped by reason in weekly review. Nothing writes it while handoff is disabled. |

### `backend/scripts/` — offline analysis (human-in-the-loop, writes no config)

| File | What it does |
|---|---|
| `cache_threshold_sweep.py` | CLI over `services/cache_tuning.py`: labeled pairs in, precision/recall curve out, against a precision target of ~0.98. |
| `stt_latency_report.py` | CLI over `services/latency_report.py`: reads `turn_metrics` JSON log lines, prints the fit and renders an SVG scatter + fitted line. |
| `data/labeled_pairs.example.jsonl` | Example input format for the sweep: `{"a": ..., "b": ..., "duplicate": bool}` per line. |

### `backend/tests/`

| File | What it does |
|---|---|
| `conftest.py` | Puts `backend/` on `sys.path` so `tests/` can import `app.*` without installing the package. |
| `dates.py` | Always-future date helpers (a Monday at least three days out). The tool boundary validates against the real clock, so hardcoded calendar dates rot — never write one in a booking test. |
| `fixtures/mock_booking_api.py` | Standalone FastAPI stub of the assumed booking contract, in memory, with idempotency-key dedup and a `/_reset` helper. Used by docker-compose, the optional k8s mock deployment, and `test_booking_tools.py` over `httpx.ASGITransport`. |
| `test_booking_tools.py` | `BookingClient` against the mock API over ASGI transport: doctors, availability 404 → `BookingAPIError`, create, idempotent create, cancel, reschedule. |
| `test_graph_routing.py` | `intent_router` keyword routing, booking short-circuit, LLM fallback with `get_llm` patched, and the pure conditional-edge functions. |
| `test_booking_interrupt.py` | The mid-booking interruption flow: exit-confirmation question, yes resets, no pauses and keeps offering to resume. |
| `test_confidence_gate.py` | Stake resolution, the tier table, bounded escalation, and the structural guarantee that gated turns reach no LLM. |
| `test_confirmation.py` | Confirmation as graph structure: terminal tools reachable only via the `confirmed` edge, validation before asking, rejected-slot refusal, the stricter cancel bar, and a full propose→confirm→execute run through the compiled graph. |
| `test_confirmation_safety_and_audit.py` | The safety rules themselves plus proof that every state-changing call leaves a reconstructable audit record. |
| `test_idempotency.py` | Key derivation, the Redis claim-then-store guard, and the checkpoint-replay case: re-executing the tool node must call the API exactly once. |
| `test_slot_validation.py` | The dateparser resolver and `BookingSlots` (both made deterministic by injection), and the end-to-end guarantee that an invalid or unavailable slot never produces an API call. |
| `test_semantic_cache.py` | The real embedder against fakeredis — miss, exact hit, paraphrase hit, unrelated miss. **The only test module needing network** (downloads the fastembed model once). |
| `test_cache_tuning.py` | Lexical guard, namespacing/versioning, eligibility, near-threshold sampling, sweep math, and the audio-cache key — all offline with a faked embedder. |
| `test_segmenter.py` | The VAD state machine over scripted probabilities: onset, pre-roll, soft/hard endpoints, max-segment ceiling. No model, no audio files. |
| `test_endpointing_and_tts.py` | The pure functions: completeness rules and sentence buffering with char ranges. |
| `test_voice_pipeline.py` | The integration behaviours: soft endpoint keeps listening, whole utterance re-transcribed at the hard endpoint, streaming sentence TTS, barge-in's three-stage cancel + history truncation, the `speaking` flag transitions, and an early "yes" booking nothing. |
| `test_session_ws.py` | Protocol dispatch, real token streaming through the compiled graph, session limits and close codes, malformed-input tolerance, reconnect rehydration, the legacy voice-blob bridge, and the `playback_complete` forwarding. |
| `test_modality.py` | The modality-agnostic core: text runs with no audio services, one history across text→voice→text, prompt selection as the only branch, the structural greps (no modality branch in the agent package; nodes never import audio/transport), the tool-call snapshot across modalities, speech sanitization, and cache-key normalization. |
| `test_stt_queue.py` | The Redis work-queue protocol from the client side against a simulated worker doing exactly what `stt-service/main.py` does, plus gateway load shedding above the depth ceiling. |
| `test_observability.py` | Collector, spans, metrics, `TurnTrace`, session replay, and the instrumented turn loop, with Redis faked and the services stubbed. |
| `test_deployment_and_metrics.py` | The latency fit/percentiles/short-utterance math, drain-on-SIGTERM, and the active-session gauge. |
| `test_degradation.py` | What survives with handoff off: the router's unclassified streak, tool errors degrading into messages, and the ws layer's typed-input fallback. Every handoff test is commented out in place, to be restored with the feature. |

## `stt-service/` — self-hosted speech-to-text

| File | What it does |
|---|---|
| `main.py` | faster-whisper on CPU (`base.en`/`small.en` via `WHISPER_MODEL`), English-only. Two front doors: `POST /transcribe` for direct HTTP, and a Redis queue worker (BLPOP a job id → GET the audio blob → RPUSH the result) that makes backlog a real, scalable signal. `segmented=true` selects the latency-first decode path (greedy, single temperature, no `condition_on_previous_text`, no VAD filter) and applies the hallucination guard. |
| `quality.py` | Normalized confidence from segment `avg_logprob`/`no_speech_prob`, plus the hallucination guard that rejects Whisper's fluent filler on near-silence ("Thank you.", "Bye.") — rejected segments are logged with full metrics and never wake the agent. Duck-typed on segments, so it unit-tests without model weights. |
| `benchlib.py` | Pure benchmark math: word error rate via word-level Levenshtein, and percentiles. No model dependencies. |
| `benchmark_models.py` | Benchmarks models on **real browser-recorded audio** at production bitrate — LibriSpeech numbers do not transfer, because MediaRecorder's webm/opus artifacts change WER materially. Session replay is where you get the samples. |
| `test_quality.py` / `test_benchlib.py` | Unit tests for the two pure modules. Run separately: `pytest stt-service/` (no backend deps). |
| `requirements.txt` | `fastapi`, `uvicorn`, `faster-whisper`, `python-multipart`, `redis` (queue mode only) — plus an explicit `requests` pin, which faster-whisper 1.1.0 imports without declaring. |
| `Dockerfile` | Installs ffmpeg + deps and **bakes the Whisper model into the image**, so the pod needs no network at startup or per request. |
| `WORKFLOW.md` | Narrative of the audio→transcript path. |

## `tts-service/` — text-to-speech (Microsoft edge-tts)

| File | What it does |
|---|---|
| `main.py` | Wraps the `edge-tts` package: `/synthesize` streams from Microsoft's Edge read-aloud endpoint and returns concatenated audio. No model to host — but this pod makes an **outbound call per request**, so it needs egress and its latency includes a round trip. Exposes `/metrics` with `tts_in_flight_requests`, the KEDA scale signal. Default voice `en-IN-NeerjaNeural`. |
| `requirements.txt` | `fastapi`, `uvicorn`, `prometheus-client`, and `edge-tts>=7.0.2` — the floor matters: 6.x gets 403s from the Edge TTS endpoint after a handshake change. |
| `Dockerfile` | Deps + `main.py`; nothing to bake in. |
| `WORKFLOW.md` | Narrative of when synthesis runs and how the service talks to Microsoft. |

## `frontend/` — browser client (no build step)

| File | What it does |
|---|---|
| `index.html` | The single page: status line, patient badge, scrolling conversation, and a composer with a text input plus a mic toggle. Sets `window.GATEWAY_WS_BASE` before loading `main.js`. |
| `src/main.js` | All client logic: opens `/ws/session/{thread_id}` (thread id persisted in `sessionStorage`, **keyed per patient** so switching identity can't inherit the previous one's history), sends `text_input`, renders `token`/`turn_complete` (reconciling the preview against the authoritative text), runs the mic through the capture worklet, and queues/plays `audio_chunk` frames while reporting `playback_started/progress/complete`. |
| `src/audio-capture-worklet.js` | AudioWorklet that resamples the mic to 16 kHz mono and emits exactly the 512-sample int16 frames Silero expects, so the server never resamples per frame. Taps the *processed* getUserMedia stream (echo cancellation on) — bypassing it is how a mic hears the agent's own playback and self-triggers barge-in. |
| `src/styles.css` | Chat-bubble layout, light/dark via `prefers-color-scheme`, mic/recording states. |
| `Dockerfile` | Serves the static files with `nginx:alpine`. |

## `deploy/k8s/` — Kubernetes manifests (minikube/k3s)

Autoscaling is **KEDA**, not CPU HPAs: the three `*-hpa.yaml` files were
deleted deliberately and should not come back. This needs KEDA installed
plus a Prometheus scraping the pods.

| File | What it does |
|---|---|
| `namespace.yaml` | The `voice-booking` namespace everything else deploys into. |
| `configmap-app-config.yaml` | Non-secret gateway env: LLM model, Redis host/port, service URLs, `STT_TRANSPORT=queue`, TTS voice, cache thresholds/TTLs, log level. |
| `secret-anthropic.example.yaml` | Template for the `ANTHROPIC_API_KEY` secret — copy, fill, apply; never commit the real one. |
| `secret-booking-api.example.yaml` | Template for the booking API base URL/key — point it at `mock-booking-api` for local testing. |
| `redis-pvc.yaml` | 2Gi `ReadWriteOnce` PVC so Redis state survives pod restarts. |
| `redis-deployment.yaml` | Single-replica Redis (`Recreate` strategy, because the PVC is RWO) with a `redis-cli ping` readiness probe. |
| `redis-service.yaml` | ClusterIP exposing `redis:6379` in-cluster. |
| `gateway-deployment.yaml` | The gateway: ConfigMap + both Secrets, `/healthz` liveness and `/readyz` readiness (which flips false while draining), and `terminationGracePeriodSeconds: 120` so draining pods can finish long-lived sessions. |
| `gateway-service.yaml` | NodePort 30800 for local access. |
| `gateway-scaledobject.yaml` | KEDA scaler on `sum(active_ws_sessions)` — fifty idle sockets burn no CPU but can't absorb a burst. `minReplicaCount: 2` (one replica means a rolling deploy drops every session), zero scale-up stabilization, a deliberately long scale-down. |
| `stt-deployment.yaml` | STT service with a long readiness delay (model load) and CPU/memory sized for faster-whisper. Runs the queue worker, so the gateway must be on `STT_TRANSPORT=queue`. |
| `stt-service.yaml` | ClusterIP for the STT pods. |
| `stt-scaledobject.yaml` | KEDA scaler on `stt:queue` **list length** — whisper pins a core at concurrency 1, so CPU utilization is not backlog. Never scales to zero: the first burst would queue behind a tens-of-seconds model load. Only sees traffic in `queue` mode. |
| `tts-deployment.yaml` | TTS service, sized light: edge-tts is network-I/O bound, not compute. |
| `tts-service.yaml` | ClusterIP for the TTS pods. |
| `tts-scaledobject.yaml` | KEDA scaler on `sum(tts_in_flight_requests)` — in-flight requests, not CPU, are what bound a pod waiting on Microsoft's endpoint. `minReplicaCount: 2` here is purely availability (no weights to load). |
| `frontend-deployment.yaml` | Static frontend (nginx image). |
| `frontend-service.yaml` | NodePort 30080 for local access. |
| `mock-booking-api-deployment.yaml` | Optional Deployment + Service for the booking stub, so the full flow can be smoke-tested in-cluster before real credentials exist. |
| `ingress.yaml` | Routes `/` to the frontend and `/ws` to the gateway. Three annotations are load-bearing: cookie affinity (a socket can't move pods mid-session), `proxy-read-timeout` above `WS_MAX_SESSION_SECONDS` (or the proxy cuts conversations the app thinks are healthy), and `proxy-buffering: off` (audio frames are small and frequent). Mic access past `localhost` also needs TLS. |
| `prometheus-alerts.yaml` | `PrometheusRule` alerting on **p95, never mean** — voice latency is long-tailed and the mean hides exactly the turns users abandon. Covers overall turn p95, per-stage p95, and tool-error rate. |
