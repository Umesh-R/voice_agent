# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A **text-first chatbot with an optional hands-free voice mode** for a
Bangalore-based online doctor-appointment-booking company. A LangGraph
agent either answers company/FAQ questions or drives a booking flow
against the company's REST API; Redis is the one stateful dependency and
carries all of it -- LangGraph checkpointer, FAQ semantic cache, TTS audio
cache, STT work queue, idempotency claims, the tool-error streak, and the
audit / session-replay logs (plus the handoff log, currently dormant).
Designed to run on a local Kubernetes cluster (minikube/k3s).

**The core is modality-agnostic.** Text is the base path; voice is an
adapter pair (STT in front, TTS behind) wrapped around the same graph:

```
                    +--------------------------+
  text in  --------→|                          |--------→ text out
                    |   LangGraph agent        |
  audio --→ STT --→ |   (modality-agnostic)    |--→ TTS --→ audio
                    +--------------------------+
```

**Nothing in the graph may branch on modality except system-prompt
selection** (`faq_answer` / `booking_agent` pick a byte-stable prompt
variant by `state["modality"]`). If you find yourself adding
`if modality == "voice"` inside a tool, router, or node, fix the layering
instead. Two tests in `tests/test_modality.py` enforce this structurally:
one greps the agent package for modality branches, the other forbids
nodes from importing the audio/transport layer. A third test in that file
snapshots the same booking intent through both modalities and asserts
identical tool calls — that is the behavioural half of the same rule.

## Commands

All backend work happens inside `backend/`.

```bash
# Install (editable, with test deps)
cd backend
pip install -e ".[dev]"
# ...plus continuous-voice mode (pulls torch; optional)
pip install -e ".[dev,voice]"

# Run the full test suite (runs fully without the voice extra)
pytest

# STT-service tests are separate (no backend deps)
pytest ../stt-service

# Run a single test file / test
pytest tests/test_graph_routing.py
pytest tests/test_booking_tools.py::test_create_appointment_idempotent -v
```

Pytest config lives in `backend/pyproject.toml` (`asyncio_mode = "auto"`,
so async tests need no marker; `testpaths = ["tests"]`); `tests/conftest.py`
exists only to put `backend/` on `sys.path`.

`tests/test_semantic_cache.py` downloads a small embedding model
(`BAAI/bge-small-en-v1.5` via `fastembed`) on first run and caches it locally
afterwards -- it needs network access once. Everything else in `tests/` runs
fully offline against `tests/fixtures/mock_booking_api.py`.

**Never hardcode calendar dates in booking tests.** The tool boundary
validates slots against the real clock (lead time, business hours, open
weekdays), so fixed dates rot. Use the helpers in `tests/dates.py`, which
always yield a Monday at least three days out.

Two offline analysis scripts back the tuning decisions; both are
human-in-the-loop and neither writes config. Both are thin CLIs -- the
math lives in `app/services/cache_tuning.py` and
`app/services/latency_report.py` so it is unit-tested (`test_cache_tuning.py`,
`test_deployment_and_metrics.py`) rather than living in a script:

```bash
# Semantic-cache threshold: precision/recall curve over labeled pairs
python scripts/cache_threshold_sweep.py \
    --pairs scripts/data/labeled_pairs.example.jsonl --precision-target 0.98
# STT latency vs. audio duration (encoder floor / decoder slope + SVG)
python scripts/stt_latency_report.py --logs turn_metrics.jsonl --svg out.svg
```

```bash
# Fast local loop: redis + gateway + stt + tts + mock booking API + frontend
cp .env.example .env   # fill in ANTHROPIC_API_KEY
docker compose up --build
# frontend: http://localhost:8080
# gateway ws: ws://localhost:8000/ws/session/{thread_id}
# trace viewer: http://localhost:8004  (read-only; per-turn latency +
#   node-by-node state transitions for every conversation)

# Deploy to minikube/k3s -- see README.md for the full build+apply sequence
minikube start
eval $(minikube docker-env)
docker build -f backend/Dockerfile.gateway -t voice-booking-gateway:local backend/
kubectl apply -f deploy/k8s/
```

There is no separate lint/typecheck config in this repo yet -- don't invent
commands for tools that aren't wired up.

## Companion docs (and how much to trust them)

`CLAUDE.md` is the only doc kept current. The others are useful for
orientation but **predate the chatbot/continuous-voice conversion** --
verify against the code before acting on them:

| doc | covers | state |
| --- | --- | --- |
| `README.md` | local dev loop, test commands, minikube/k3s build+apply sequence (all five images) | commands are current; the framing is still voice-first and the ws URL it prints is the legacy `/ws/voice` |
| `FILES.md` | one-line description of every file, grouped by area | **stale**: describes `main.py` as exposing only `/healthz` + `/ws/voice`, and a `ConversationState` missing every field added after Phase 1 |
| `backend/app/agent/WORKFLOW.md` | turn flow through the graph, state table, per-route LLM-call costs | **stale**: no `confidence_gate` and no confirmation nodes; the mermaid topology starts at `intent_router` |
| `backend/app/services/WORKFLOW.md` | the three Redis caches side by side | **stale**: gives the TTS key as `sha256(v1:voice:text)`; it is now `v2` and includes speed |
| `stt-service/WORKFLOW.md` | audio → transcript path, decode params | **stale**: documents only the push-to-talk `/ws/voice` path, not segmented continuous mode |
| `tts-service/WORKFLOW.md` | when synthesis runs, edge-tts specifics | partly stale: "once per turn, last" is the push-to-talk path; continuous mode streams per sentence |

If you touch an area, updating its `WORKFLOW.md` is welcome but not
assumed -- don't treat their contents as constraints on new work.

## Architecture

### Process topology

Five deployable units, each independently scalable in `deploy/k8s/`:
`frontend` (static nginx), `gateway` (FastAPI, hosts the LangGraph agent
in-process), `stt-service` (faster-whisper), `tts-service` (edge-tts),
`redis`, plus two optional extras: `mock-booking-api`, which stands in for
the company's API until the real one is available, and `trace-viewer`
(port 8004), a read-only operator UI over the conversation trace store. There is no separate "agent"
service -- LangGraph runs inside the gateway process; conversation state
lives in Redis so the gateway itself is stateless and can scale
horizontally.

**Autoscaling is KEDA, not CPU HPAs** (`*-scaledobject.yaml`; the three
`*-hpa.yaml` files were deleted, don't reintroduce them — this needs KEDA
plus a Prometheus scraping the pods). CPU is a misleading signal on all
three tiers, each for a different reason, and each scaler picks the metric
that actually bounds its pod:

| tier    | signal                          | why not CPU                                                            |
| ------- | ------------------------------- | ---------------------------------------------------------------------- |
| gateway | `sum(active_ws_sessions)`       | fifty idle sockets burn no CPU but can't absorb a burst                 |
| stt     | `stt:queue` Redis list length   | whisper pins a core at concurrency 1, so utilization ≠ backlog          |
| tts     | `sum(tts_in_flight_requests)`   | edge-tts is network-I/O bound (a round trip to Microsoft's endpoint)    |

All three keep `minReplicaCount: 2`, but for different reasons: for the
gateway one replica means a rolling deploy drops every session; for STT it
means the first burst queues behind a single core after a
tens-of-seconds model load (this is why it never scales to zero); for TTS
there are no weights to load, so it's purely availability. Scale-up has a
zero stabilization window everywhere (voice traffic is bursty); scale-down
is deliberately slow, most of all on the gateway, whose draining pods
finish their long-lived sessions via `terminationGracePeriodSeconds`.
`deploy/k8s/prometheus-alerts.yaml` alerts on p95, never mean -- voice
latency is long-tailed and the mean hides exactly the turns users abandon.

### Transport

`/ws/session/{thread_id}` (`backend/app/session_ws.py`) is the live
endpoint; `thread_id` is generated client-side, persisted in
`sessionStorage`, and doubles as the LangGraph `thread_id` so a
text→voice→text sequence is one continuous conversation.

**Running as a specific patient** (`?patient_id=pat-1` on the page URL,
forwarded to the socket): the gateway reads it at `session_ws.py`, puts it
in graph state, and `booking_tools.py` prefers it over anything the model
supplies. Two consequences worth knowing:

- The browser's stored `thread_id` is **keyed per patient**
  (`voice_session_id:<patient>`). `sessionStorage` is per-tab, so a flat
  key would leave a tab on its existing thread after switching patient and
  carry the previous patient's booking history into the new identity.
  Scoping it also lets each persona keep its own conversation in a tab.
- `create_appointment`'s `patient_id` argument is **optional on purpose**.
  The system prompt never mentions patient IDs; the agent asked because
  the tool schema demanded the argument. `booking_agent` appends a short
  identity message *after* the cached system prompt when the session is
  identified — never inside it, or the prompt cache misses.

**This is a testing affordance, not authentication.** The client asserts
an identity and the server believes it. Fine against the mock API on
localhost; anything real needs a server-side identity check. The stub's
`GET /appointments?patient_id=` exists to verify isolation and is
deliberately absent from `BookingClient` and from the assumed contract.

Client→server: `text_input`, `audio_frame` (512 samples int16 mono 16 kHz
= 32 ms, base64), `mode_change`, `playback_started/progress/complete`,
`barge_in` (advisory only — the server confirms with its own VAD).
Server→client: `state`, `transcript_interim`, `transcript_final`, `token`,
`audio_chunk`, `turn_complete`, `cancelled`, `error`.

`/ws/voice` (`ws_handler.py`) is the legacy push-to-talk endpoint, kept
only for backwards compatibility; new work goes through `session_ws.py`.

Behind the ingress, three annotations in `deploy/k8s/ingress.yaml` are
load-bearing and easy to lose in a rewrite: cookie affinity (a socket
cannot move between pods mid-session, so a reconnect must land on the pod
with warm state), `proxy-read-timeout` above `WS_MAX_SESSION_SECONDS` (or
the proxy severs conversations the app considers healthy), and
`proxy-buffering: off` (audio frames are small and frequent). Mic access
from a non-localhost hostname also needs TLS — `getUserMedia` requires a
secure context.

**One concurrent turn per session is structural**, not a counter: the
handler processes messages inline off the receive loop, so a second turn
cannot start while one runs.

Mic capture is an **AudioWorklet** (`frontend/src/audio-capture-worklet.js`)
that resamples to 16 kHz mono and emits exactly the 512-sample frames
Silero expects, so the server never resamples per frame. It taps the
*processed* getUserMedia stream (echo cancellation on) -- bypassing the
processing chain is how a mic ends up hearing the agent's own playback and
self-triggering barge-in.

**Token streaming** (`app/streaming.py`) uses the same ContextVar-sink
pattern as the observability collector: the handler installs an async sink
for the turn, and only *response-generating* LLM calls opt in via
`traced_llm_invoke(..., stream_to_client=True)` (classifier calls never
stream). Nodes stay transport-blind, and with no sink -- or a fake LLM
without `astream` -- everything degrades to a plain `ainvoke`. Streamed
tokens are a **UX preview only**: the authoritative text, after
`response_finalizer`'s prefix/suffix wrapping, always arrives on
`turn_complete` and the client reconciles.

### Continuous voice (`app/voice_pipeline.py`)

Frames → `Segmenter` (server-side VAD is the sole authority on turn
boundaries) → soft/hard endpointing → STT → graph → streamed sentence TTS.

- **Pre-roll is not optional.** VAD fires *after* onset; a ring buffer of
  the last 400 ms is prepended or short confirmations lose their first
  phoneme.
- **SOFT vs HARD is the whole design.** A soft endpoint (400 ms silence)
  transcribes a *copy* of the buffer, displays it, and runs the
  completeness check (`app/audio/endpointing.py`); incomplete keeps
  listening and resets nothing, complete ends the turn immediately. Hard
  (900 ms) ends regardless.
- **Fragments are never concatenated.** At the hard endpoint the whole
  utterance is re-transcribed from onset in one clean pass — "the
  sixteenth actually" is uninterpretable in isolation. Interim
  transcripts are disposable by design.
- **Barge-in cancels all three stages** (playback → TTS → LLM stream) and
  then **truncates the assistant message in history to what the user
  actually heard** (from `playback_progress` char counts). Skipping that
  makes the agent believe it read back details it never delivered.
- **`speaking` is set when audio is shipped and cleared only by the
  client's `playback_complete` ack** (`on_playback_complete`), which
  `session_ws` must forward — recording `completed_at` in the session is
  not enough. Shipping audio is not playing it, and the server has no
  other way to know the sound stopped. This flag is the entire barge-in
  predicate, and getting it stuck True is self-perpetuating: every later
  utterance reads as a barge-in, which cancels the turn, truncates its
  history to nothing, and tells the client to drop its queue — which
  suppresses the very ack that would have cleared the flag. The visible
  symptom is a conversation whose assistant messages are all `" —"` and a
  confirmation gate that rejects every "yes". Regression tests live in
  `test_voice_pipeline.py` (flag transitions) and `test_session_ws.py`
  (the forwarding). Note that tests which set `pipeline.speaking = True`
  by hand cannot catch a break in that wiring — that is why this bug
  survived a green suite.

### Confirmation safety under continuous mode

`app/audio/confirmation_safety.py` is transport-side on purpose: playback
timing is a transport fact, and a rejected confirmation must never reach
the agent at all. A confirmation-shaped utterance is only allowed through
if the readback's playback *completed before the user started speaking*
and STT confidence clears `CONFIRMATION_CONFIDENCE_FLOOR`; otherwise
playback stops and the proposal is re-read in full, unchanged. The graph's
own confirmation nodes remain the authority on what a valid confirmation
*means*. The gate keys on `pending_action["prompt_turn_id"]` (looked up
against the client's playback acks in `voice_pipeline._playback_for`), so
**every re-read must re-tag the proposal with its own turn** — a re-prompt
that leaves the original prompt tagged judges the next answer against a
readback the user was no longer listening to, and since that one already
completed, a "yes" spoken over the re-read sails straight through.
`voice_pipeline._reprompt` does the re-tagging; keep it there.

Every state-changing call writes an audit record
(`app/services/audit_log.py`, `GET /internal/audit`) from which an
operator can reconstruct the whole decision.

### The LangGraph agent (`backend/app/agent/`)

Graph wiring lives in `graph.py`; state schema in `state.py`. Node flow:

```
confidence_gate -> [reprompt: response_finalizer | proceed:]
intent_router -> (faq) semantic_cache_check -> [hit: response_finalizer | miss: faq_answer -> response_finalizer]
              -> (booking) booking_agent -> [terminal tool call: confirmation_prepare | read-only: tool_executor]
              -> (confirm) confirmation_resolve -> [confirmed: tool_executor | rejected: booking_agent | else: response_finalizer]
```

`confidence_gate` runs first on every turn and does two structural jobs,
both enforced by edges rather than prompts:

1. **STT confidence gating against a stake-dependent threshold table.**
   The same confidence means different things on an FAQ turn, a
   slot-filling turn, and a confirmation turn; stake is derived from the
   checkpointed `booking_context`. Escalation is bounded by
   `consecutive_low_confidence` (reset on any turn that proceeds): the
   second consecutive re-prompt offers spelled/digit-by-digit input, and
   with handoff disabled (below) the ladder tops out there and repeats
   that offer. `input_confidence is None` (text modality, older STT
   service, tests) skips gating.
2. **Degradation triggers, checked before any LLM spend** — **currently
   disabled**: an explicit request for a human, frustration cues, a
   tool-error streak, repeated router failure to classify, or a booking
   dragging past the turn-count threshold. Any hit routed to `handoff`.

Re-prompt turns route straight to `response_finalizer` -- zero LLM calls.

**Confirmation is graph structure, not a prompt instruction**
(`nodes/confirmation.py`). Terminal tool calls (create/cancel/reschedule)
are **intercepted by the router** and can only execute via
`confirmation_resolve`'s `confirmed` edge — there is no other path into
them. `confirmation_prepare` validates the proposal *before* asking (slot
parse + `BookingSlots` + availability), auto-rejects anything already
declined this session (`rejected_slots`), answers the pending `tool_call`
with a `ToolMessage` so the Anthropic tool-use protocol stays valid, and
reads back only the *discriminating* fields (long TTS invites barge-in).
`confirmation_resolve` is pure token matching, zero LLM calls; `unclear`
re-prompts and then abandons with nothing changed — silence or garbling is
never consent. **Cancellation has a stricter bar than booking**: a bare
"yes" is not enough, the user must state the appointment's date (harder to
undo, so we require recall rather than confirmation-shaped reflex).

**Human handoff is currently switched off.** `handoff` was the last rung
of that ladder: it packaged the full transcript plus every piece of
partial booking state into the queryable handoff log so the human agent
picked up without the user repeating themselves, and set `handed_off` so
later turns got a short holding response instead of re-triggering. The
node (`nodes/handoff.py`), its log (`services/handoff_log.py`), the
`handoff_total{reason}` metric, the `handoff_*` settings, and the
`handoff_reason` / `handed_off` state fields all still exist but are
unwired; every call site is commented out and marked `handoff
(disabled)` in `graph.py`, `nodes/confidence_gate.py`, `main.py` (the
`GET /internal/handoffs` endpoint), `session_ws.py`, `ws_handler.py`,
`frontend/src/main.js`, and the tests in `tests/test_degradation.py` /
`tests/test_confidence_gate.py`. Uncomment them together to restore it.

Key things that aren't obvious from any single file:

- **`intent_router` is the only node that appends the current turn's
  `HumanMessage` to state** on paths that reach it. `faq_answer` and
  `booking_agent` only ever append their own response message(s). This
  avoids double-appending the user's message across a
  `booking_agent <-> tool_executor` loop -- don't add message-appending
  logic to those other nodes. The one exception is `confidence_gate`'s
  re-prompt path (and, when re-enabled, its handoff path), which bypasses
  `intent_router` entirely and so appends the turn's `HumanMessage`
  itself; the paths are mutually exclusive, so the single-append
  invariant holds.
- **Routing is rule-based first** (keyword match in `intent_router.py`),
  falling back to a one-word Haiku classification only on ambiguous input,
  specifically to avoid paying an LLM call just to route every turn. That
  fallback is not cheap — measured at ~860 ms, roughly half the perceived
  latency of a short FAQ turn — so `_keyword_route` matches booking *and*
  FAQ keywords (booking wins ties: "how much does an appointment cost" is
  a booking turn). A **bare greeting never routes at all**: `_is_greeting`
  matches the whole utterance and takes the `finalize` edge with the
  canned `GREETING_TEXT`, so the commonest opening turn costs zero LLM
  calls and zero embeddings and completes in ~30 ms. Whole-utterance
  match is the point — "hi, can I book something?" is a booking turn that
  merely opens with a greeting. Classifier calls use `get_classifier_llm()`
  (`max_tokens=8`, `temperature=0`), kept separate from `get_llm()` so
  routing and answer-generation settings can't drift into each other.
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
- **The semantic cache is only ever read/written on the `faq` branch**,
  and only on turns free of user state (`cache_eligible`). It is keyed on
  *normalized text*, so it is modality-independent: a spoken question
  warms the cache for a text user and vice versa. Answers are stored raw;
  modality formatting is applied after retrieval (speech sanitization in
  the TTS adapter, `app/audio/speech_text.py`) — which is also what
  guarantees markdown never reaches the synthesizer. A similarity hit is
  not sufficient on its own: it must also clear the **lexical guard**
  (`services/lexical_guard.py`) — see the semantic-cache section below.
- **Prompt caching**: all four prompt variants
  (`{FAQ,BOOKING}_SYSTEM_PROMPT_{TEXT,VOICE}` in
  `agent/prompts/system_prompt.py`) are attached to their `SystemMessage`
  with `cache_control: {"type": "ephemeral"}` and built once at import
  time -- one stable cache prefix per (node, modality). Keep them
  byte-identical across calls -- only append new content after them -- or
  Anthropic's prompt cache won't hit. The shared behavioural core lives in
  `_FAQ_CORE` / `_BOOKING_CORE`; only the formatting suffix differs. The
  FAQ prompt injects `prompts/faq_corpus.md` verbatim at import (no
  retrieval step at this corpus size) — it is **placeholder copy awaiting
  the real company content**, and editing it changes both the prompt-cache
  prefix and the semantic cache's version hash.

  **Those breakpoints are dormant today, and that is expected.** Haiku
  4.5's minimum cacheable prefix is 4096 tokens; the FAQ prompt is ~500
  and the booking prompt ~600, and a prefix under the minimum silently
  doesn't cache — no error, just a permanent zero. `TurnTrace.llm_calls`
  now carries `cache_read_input_tokens` per call, so this is observable
  rather than assumed. Don't rip the machinery out to "fix" the zero: the
  corpus is placeholder copy that will plausibly clear the threshold, and
  the byte-stability discipline costs nothing while it waits. Do re-check
  the number if the model changes — the minimum is not monotonic across
  generations.
- **TTS caching happens outside the graph entirely**, in
  `app/audio/tts_client.py` over `services/tts_cache.py`, keyed by
  `sha256(cache_version:voice:speed:text)` — currently `v2`, which is when
  speed joined the key. It's orthogonal to the semantic cache and catches
  repeats across different response paths. In streaming mode it caches
  *per sentence*, which raises the hit rate considerably -- confirmations
  and prompts repeat constantly. Every canned system string is a
  deterministic module constant precisely so this cache catches it; if the
  hit rate drops, look for newly varied phrasings of fixed messages first.
  Its TTL is a week (`tts_cache_ttl_seconds`) against the semantic cache's
  day, and deliberately so: exact-text audio can't go stale the way an
  answer can, so the only reason to expire it is memory.
- **Idempotency keys derive from the proposal, never the confirmation
  utterance** (`app/services/idempotency.py`), so two "yes" responses to
  one proposal produce one booking. Don't change key derivation without
  re-reading that module's docstring on the residual crash window.

### Slots: parsing and validation (`app/services/slot_parser.py`, `app/models/slots.py`)

**The LLM never does date arithmetic.** Relative expressions ("next
Thursday", "tomorrow at 2", "the 26th") are passed through verbatim and
resolved by `dateparser` against an explicit `RELATIVE_BASE` — an LLM has
no reliable notion of today and is bad at calendar math. The user's
browser timezone is captured at session init (frontend → `tz` query param
→ graph state) and is untrusted input: anything `zoneinfo` rejects falls
back to `clinic_timezone`. Parsing happens in the user's zone; storage and
transmission are UTC.

**No booking tool docstring may advertise ISO or `YYYY-MM-DD` as an
argument format** (pinned by a test). The resolver still accepts both, but
`get_availability` used to offer `YYYY-MM-DD` and forbid computing dates
in the same sentence; the model took the offer, and having decided to emit
a date it had to invent a year — it booked against `2025-08-25` in a 2026
conversation. `booking_agent` appends `_today_message` after the cached
system prompt (same placement rule as `_identity_message`, and it changes
daily so it *cannot* live inside the cached prefix) to give the model an
anchor without asking it to compute anything.

**Two pre-passes exist because `dateparser` gets these wrong, not because
it can't parse them** (`slot_parser.py`):

- `_NEXT_WEEKDAY` — "next <weekday>" returns `None`, and voice users say
  it constantly. Rewritten to the bare weekday plus
  `PREFER_DATES_FROM="future"`.
- `_rewrite_bare_day` — a bare day of month is resolved **silently and
  wrongly**. Days 1–12 are read as *month numbers* with the day carried
  over from `RELATIVE_BASE`, so on 2026-08-14 "the 5th" became 2027-05-14
  and "the 2nd" 2027-02-14 — nine months out, no error. Days 13–31 survive
  only because they aren't valid months. Separately, `PREFER_DATES_FROM`
  "future" does *not* roll a day that has already passed this month into
  the next one, so "the 26th" said on the 28th landed two days in the
  past. The rewrite resolves to the next occurrence of that day, skipping
  months too short to contain it, and is deliberately narrow — anything
  carrying a month name, a year, or a clock time falls through untouched.

**Ambiguity is a return value, not a guess.** When the next occurrence of
a bare day falls outside the booking horizon (reachable via the
short-month skip: "the 31st" said in September), `parse_when` raises
`AmbiguousDate` and the tool asks the patient which month. Don't "fix"
this by picking the nearer month.

`BookingSlots` validation runs **at the tool boundary, before any network
call**: a backend rejection costs a full LLM + TTS round trip of dead air,
while these checks are local and free. The window rule lives in
`check_booking_window` (module-level in `models/slots.py`) so the
read-only `get_availability` applies it too — without that it confirmed a
year-old date had six free slots, telling the agent its invented date was
fine one turn before any booking was attempted. The three window
outcomes are deliberately **distinct sentences**: past, too-soon, and
beyond-horizon used to share one "too soon or already past", which is how
a date a year in the past read to the agent as a problem with the *time* —
it re-offered 9am, 10am and 11am on a dead date rather than re-asking for
the day. Each message now names which field to ask about.
`booking_max_horizon_days` (30) is also what makes an off-by-a-year date
unreachable in both directions, which is why the confirmation readback
carries no year.

Business-hours and weekday checks use the clinic's timezone regardless of
where the user is, and the error messages are deliberately written to be
*speakable* so the agent can ask the right follow-up immediately. "now"
and the tunables are injectable via the pydantic validation context, so
tests are deterministic.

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
(via `httpx.ASGITransport`, no real network). It ships as its own image
(`backend/Dockerfile.mock-booking`), which is why a test fixture is packaged
under `backend/` rather than living purely in `tests/`.

### Semantic cache (`backend/app/services/semantic_cache.py`)

Embeddings via `fastembed`'s `BAAI/bge-small-en-v1.5` (CPU, no torch
dependency, kept lightweight deliberately for a budget local-cluster pod).
Similarity search is brute-force cosine over cached entries in Python, not
a Redis vector index -- plain `redis:7-alpine` is enough at FAQ-corpus scale;
swap to RedisVL/Redis Stack only if the corpus grows large.

**The model is baked into `Dockerfile.gateway` and warmed at startup**
(`_warm_models` in `main.py`), for the same reason `stt-service` bakes
whisper. Left lazy it loaded on the first FAQ turn *inside the request* —
~700 ms with the weights already on disk, several seconds in a fresh pod
that has to fetch ~130 MB from HuggingFace first. Warming in the lifespan
keeps `/readyz` false until the pod can actually serve a fast first turn.
Embedding then runs via `_embed_async` (`asyncio.to_thread`): ONNX
inference is blocking CPU work and the gateway is a single uvicorn worker,
so running it inline stalls every *other* session's audio frames too.
`lookup` fetches entries with one `MGET` rather than a `GET` per id —
the `:index` set has no TTL of its own, so its dead ids used to cost a
round trip each.

Entries live under `faq_cache:{namespace}:{version}:entry:<uuid>` with a
sibling `:index` set of ids. **The version is a content hash of the FAQ
source** (both modality variants of the FAQ system prompt, which embed the
corpus), so editing the corpus orphans every stale entry instantly — TTL
alone cannot detect a source change. Only the `generic_faq` namespace is
ever semantically matched.

**The similarity threshold (`semantic_cache_similarity_threshold`, default
0.75 in `config.py`) is calibrated against this specific embedding model**:
real paraphrases of FAQ questions score ~0.75-0.78 cosine similarity here,
unrelated questions ~0.65-0.70. If the embedding model ever changes,
re-measure and re-tune this threshold rather than assuming a "generic"
value like 0.9 -- that was tried first and was too strict to ever catch a
paraphrase.

**Similarity alone is not enough to serve a hit.** Embeddings are nearly
blind to negation and quantity: "can I cancel same day?" and "can I cancel
without a fee same day?" embed close together and mean different things,
and serving the wrong cached answer is a confidently wrong *policy*
statement. `services/lexical_guard.py` gates every hit on the query and
the cached question agreeing on negation, the exact set of numbers ("24
hours" vs "48 hours"), and policy-term *classes* (money / refund /
penalty / insurance / ...). Classes rather than raw tokens so real
paraphrases survive ("what does it cost" and "how much do you charge" are
both class `money`). Precision-first on purpose: a blocked paraphrase
costs one LLM call, a wrongly served answer costs trust.

Threshold changes are made by a human from data, never guessed. Lookups
scoring within `semantic_cache_sample_window` of the threshold are sampled
to a capped Redis list (`GET /internal/cache-samples`) — that
near-threshold population is exactly what's worth labeling first. Feed
labeled pairs to `scripts/cache_threshold_sweep.py` (math in
`services/cache_tuning.py`, unit-testable with a fake embedder), look at
the precision/recall curve, and pick with eyes open against a precision
target of ~0.98.

**Expiry is write-time, not use-time.** `semantic_cache_ttl_seconds`
(24 h) is set when an entry is stored and never refreshed on read, so even
a constantly-asked FAQ costs one LLM call a day to re-warm. That is the
intended trade: the version hash already handles corpus edits instantly,
and the TTL bounds drift from everything it *can't* see (a model change, a
one-off bad generation) to a day. The `:index` set carries no TTL of its
own: lookups skip ids whose entry has expired, so it stays correct, but
dead ids accumulate there until the namespace or source version changes.

### STT/TTS services (`stt-service/`, `tts-service/`)

**STT is self-hosted and CPU-only** (faster-whisper `base.en`/`small.en`,
`WHISPER_MODEL` env var) to keep marginal cost near zero. Its Dockerfile
bakes the model into the image at build time, so the pod doesn't depend on
outbound network access at startup or per-request. **Note:** the
continuous-voice spec was written assuming `distil-large-v3` on a 6 GB
GPU; this repo runs the CPU models instead. Every decode parameter is
config/request-driven so a GPU + distil swap is an env change, but the
spec's latency figures do not transfer as-is — benchmark first with
`stt-service/benchmark_models.py` on real browser-bitrate audio.

Continuous mode passes `segmented=true`, which selects the latency-first
decode path: greedy (`beam_size=1`), **`temperature=[0.0]`** (the default
fallback ladder re-decodes exactly the short confirmation turns where
responsiveness matters most), `condition_on_previous_text=False` (it
hallucination-loops across segments — use `initial_prompt` for context
instead, see `app/audio/stt_prompt.py`), and `vad_filter=False` because
the gateway already segmented. That path also applies the **hallucination
guard** (`stt-service/quality.py`): given near-silence Whisper invents
fluent filler ("Thank you.", "Bye."), which never fired under
push-to-talk and fires constantly on an open mic. Rejected segments are
logged with full metrics and **do not wake the agent**.

**Two STT transports**, selected by `STT_TRANSPORT` (`app/audio/stt_client.py`):
`http` posts `/transcribe` directly (local dev, docker-compose), `queue`
stores the audio blob and decode options in Redis keys and RPUSHes only
the *job id* to `stt:queue`, taking the reply off `stt:result:{id}` with
BLPOP. Only the id travels through the list, which is the point: its
length is an honest backlog count, and it is both what KEDA scales STT
pods on and what the gateway sheds load against
(`stt_queue_depth_ceiling` — above it, play an acknowledgment clip rather
than leave the user in silence). The KEDA STT scaler only sees traffic in
`queue` mode; in `http` mode the list stays empty and it sits at
`minReplicaCount`.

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
that's a config change, not a rewrite. `TranscriptionResult` is the stable
STT surface; `AudioChunk` (`app/audio/sentence_stream.py`) is the stable
TTS one, and **its `char_start`/`char_end` are load-bearing** — barge-in
history truncation cannot work without them.

### Observability (`backend/app/observability/`)

**Nothing about observability is plumbed through LangGraph state** -- that
state is checkpointed to Redis and must stay JSON-serializable. Instead
the WebSocket handler creates a `TurnCollector` per turn and stashes it in
a ContextVar; nodes, tool wrappers, and cache clients record into it via
module-level `record_*` helpers. Every helper no-ops when no collector is
active, so nodes stay callable from tests and scripts. Use the wrappers in
`instrument.py` (`traced_node`, `traced_tool`, `traced_llm_invoke`) at
call sites -- each one opens an OTel child span *and* records timings, and
degrades to plain execution with no tracer or collector configured.

At the end of the turn the collector becomes a `TurnTrace`, emitted twice:
as Prometheus observations and as one structured JSON log line
(`turn_trace` logger) that works as a greppable flight recorder when no
OTLP backend is wired up. Tracing is exporter-driven (`OTEL_EXPORTER`:
`none` / `console` / `otlp`); `none` leaves the global no-op tracer in
place so spans cost almost nothing. One trace per turn, correlated across
a conversation by `session_id`.

Metric names are a wire contract: `prometheus_client` appends `_total` to
Counter sample names, so Counters are declared *without* the suffix
(`tool_error` → `tool_error_total`) -- don't "fix" that. `active_ws_sessions`
is consumed outside the process and cannot be renamed casually: it is the
gateway's KEDA scale signal (the TTS scaler's `tts_in_flight_requests`
comes from `tts-service`'s own `/metrics`, and the STT scaler reads the
Redis list directly, so neither is a gateway metric).
`time_to_first_audio_seconds` is the user-facing number (end of
user speech → first synthesized byte), and
`time_to_first_token_seconds{route}` is its text-path sibling (turn start
→ first streamed token). Prefer both over `total_ms`: responses stream, so
the total keeps running long after the user started reading.
`turn_latency_seconds{stage,route}` breaks a turn down (`stt`, `llm`,
`embed`, `cache_lookup`, `tool`, `tts`); `cache_hit_ratio` is a
per-process running ratio since startup, with the raw `cache_lookup_total`
counts also exported so PromQL can compute windowed ratios.

`TurnTrace.llm_ms` is a **sum** across every LLM call in the turn, which
can't distinguish a slow classifier from a slow answer —
`TurnTrace.llm_calls` carries the per-call breakdown
(`{ms, input_tokens, cache_read_input_tokens}`) for exactly that. A
two-entry `llm_calls` on an faq turn means the router paid a classifier
round trip; an empty one means a canned reply (greeting, re-prompt,
control response) and `first_token_ms` is then `None`, since nothing
streamed.

The **tool-error streak lives in Redis, not graph state**
(`session:{id}:tool_error_streak`, written by the ws layer): it has to
survive a turn whose graph run aborted, which checkpointed state by
definition would not. It is still supplied into state fresh each turn.

Session replay (`services/session_replay.py`) stores per-turn
{audio, transcript, agent state} and is **off by default** — recorded
audio is user data, so only enable it where retention has been signed off.
Audio blobs live in sibling keys, not inline, so fetching transcripts
doesn't drag megabytes through Redis. Its `next_turn_idx` runs regardless
of that flag: it's the per-session turn counter behind `TurnTrace`, kept
in Redis rather than gateway memory so numbering survives reconnects and
horizontal scaling.

Operator surfaces: `/healthz`, `/readyz`, `/metrics`, `/internal/audit`,
`/internal/cache-samples`,
`/internal/sessions/{session_id}/replay` (plus `/internal/handoffs`,
commented out while handoff is disabled). These stay cluster-local — the
ingress routes only `/ws` to the gateway and everything else to the
frontend, so keep it that way rather than adding a catch-all gateway path.

### The trace store and viewer (`services/trace_store.py`, `app/trace_viewer/`)

Prometheus keeps aggregates and the `turn_trace` logger keeps per-turn
detail, but neither answers "show me what happened in *this*
conversation". The trace store is the third sink: one record per turn
under `trace:{session_id}:turns` (a HASH keyed by `turn_idx`, not a list —
barge-in has to amend a turn already written), indexed by a
`trace:index` ZSET so the conversation list needs no `SCAN`.

The **viewer is a second uvicorn app on port 8004** running from the same
gateway image (`app.trace_viewer.main:app`). It reads Redis directly and
never calls the gateway: browser polling must not land on the
latency-critical process. It issues no Redis writes and defines no
non-GET routes — `test_trace_viewer.py` enforces the second half by
walking the route table. Like `/internal/*` it is **not** on the ingress;
trace records carry transcripts and replies, and reachability is the
security model.

Three things fed it that did not exist before, and all three matter
beyond the UI:

- **Per-node timings and state deltas.** `graph.py` wraps every node in
  `observed_node` at registration (not via `traced_node`, which records
  no timing and whose separate `span_name` has already drifted — and
  `tool_executor` is a `ToolNode` instance with nothing to decorate). A
  node's returned partial update *is* the state delta, so there is no
  diffing; `state_delta.py` summarizes it, and **never dumps `messages`
  wholesale** — messages collapse to type + char count + tool names.
  This still does not put observability into graph state: the wrapper
  reads the return value in the wiring layer and writes to the
  ContextVar collector.
- **The continuous-voice path is now traced at all.** It previously
  emitted only the separate `turn_metrics` log line and no `TurnTrace`.
  `_on_hard_endpoint` opens the collector; all four of its exits (STT
  failure, hallucination reject, rejected confirmation, completed turn)
  produce a trace, because an utterance that never woke the agent is
  exactly what you open the viewer to see. The `turn_metrics` line is
  untouched — `scripts/stt_latency_report.py` parses it — and its numbers
  ride onto the trace as an extra. **Consequence worth knowing:**
  `turn_latency_seconds`, `time_to_first_token_seconds` and
  `stt_confidence` now receive the primary voice path's data for the
  first time, and `prometheus-alerts.yaml` alerts on p95 of exactly
  those. Expect to re-tune those thresholds.
- **Barge-in amends rather than mutates.** Generation finishes long
  before playback, so the barged-into turn is normally already retired
  and its record already stored, and `_barge_in` runs from `feed_frame`'s
  stack where the collector is not active. It calls
  `recorder.amend(turn_idx, ...)`; a missing turn is a silent no-op.

Redis is bounded by a per-session turn cap, a global session cap and a
7-day sliding TTL (`trace_*` in `config.py`) — roughly 80 MB at the
defaults. Node deltas dominate record size, which is why strings truncate
at 200 chars and the node list caps at 64. Re-do that arithmetic before
raising `trace_max_sessions`.

### Continuous voice is an optional install

`silero-vad` + `torch` live in the `voice` extra
(`pip install -e ".[dev,voice]"`), not the base dependencies: text-only
deployments and the push-to-talk path don't need them, and the gateway
degrades to "voice unavailable, please type" if the import fails. The
test suite runs without them — VAD is injected everywhere, so
`tests/test_segmenter.py` and `tests/test_voice_pipeline.py` drive the
state machine with scripted probabilities and never load a model.

`_warm_models` also pre-loads the VAD at startup, but note what that does
and doesn't do: `load_silero_vad` deliberately does **not** memoize — the
model carries RNN state between frames, so sessions must each get their
own — and the warm-up is buying the expensive *shared* part instead
(importing torch, importing silero_vad, initializing the onnxruntime
provider). Don't "optimize" it into an `lru_cache`; that would cross-
contaminate VAD state between concurrent sessions.

**The container image does install the extra** (`Dockerfile.gateway`),
because the compose/k8s stack is expected to serve the mic. The degraded
path is for local text-only work, not for the deployed gateway — if
clicking the mic yields "voice unavailable", check that the *image* was
built with `.[voice]` before looking anywhere else. It installs from the
PyTorch CPU wheel index on purpose: the default index resolves the CUDA
build and adds gigabytes of `nvidia-*` packages this pod can never use.
Torch still roughly triples the image (~670 MB → ~1.8 GB), which is the
known cost of open-mic support and the reason the extra exists at all.
