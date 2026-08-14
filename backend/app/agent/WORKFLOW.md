# Agent Workflow — LangGraph state machine

How one turn flows through the graph, how state is shaped, and how sessions
persist across turns via the Redis checkpointer. Source of truth: `graph.py`
(wiring), `state.py` (schema), `checkpointer.py` (persistence), `nodes/*.py`
(behavior).

Two standing notes:

- The transport that invokes the graph is `app/session_ws.py`
  (`/ws/session/{thread_id}`); `ws_handler.py` is the legacy push-to-talk
  path and calls the same compiled graph the same way.
- **Human handoff is currently disabled.** `nodes/handoff.py` still exists
  but no edge reaches it — every call site is commented out and marked
  `handoff (disabled)`. This doc describes the graph as wired today, and
  flags where handoff would slot back in.

## Graph topology

```mermaid
flowchart TD
    START([START]) --> CG[confidence_gate]

    CG -->|gate == reprompt<br/>canned text already set| RF[response_finalizer]
    CG -->|gate == proceed| IR[intent_router]

    IR -->|route == faq| SCC[semantic_cache_check]
    IR -->|route == booking| BA[booking_agent]
    IR -->|route == confirm<br/>a proposal is awaiting an answer| CR[confirmation_resolve]
    IR -->|route == clarify| FA[faq_answer]
    IR -->|route == finalize<br/>canned control response<br/>already set by the router| RF

    SCC -->|cache_hit == true<br/>final_response_text set from cache| RF
    SCC -->|cache miss| FA

    FA -->|answer generated,<br/>Q/A written to semantic cache| RF

    BA -->|tool_calls, none terminal| TE[tool_executor]
    BA -->|tool_calls include a TERMINAL tool| CP[confirmation_prepare]
    TE -->|ToolMessage appended| BA
    BA -->|no tool_calls<br/>final_response_text set| RF

    CP -->|outcome == asked<br/>readback question| RF
    CP -->|outcome == invalid<br/>error ToolMessage| BA

    CR -->|confirmed| TE
    CR -->|rejected| BA
    CR -->|reprompt / abandoned| RF

    RF --> END([END])

    style CG fill:#146b73,color:#fff
    style IR fill:#146b73,color:#fff
    style RF fill:#146b73,color:#fff
```

The single most important structural fact: **terminal tool calls
(`create_appointment`, `cancel_appointment`, `reschedule_appointment`)
cannot reach `tool_executor` from `booking_agent`.** The router intercepts
them into `confirmation_prepare`, and the only edge into their execution is
`confirmation_resolve`'s `confirmed`. Confirmation is graph structure, not
a prompt instruction the model could talk itself out of.

## Turn gate (`confidence_gate`)

Runs first on **every** turn, before any LLM spend. Stake comes from the
checkpointed `booking_context`, because the same recognizer confidence
means different things when filling a slot than when confirming a booking:

| tier (config-driven) | faq turn | slot-filling turn | confirmation turn |
|---|---|---|---|
| `conf >= high` | proceed | proceed | proceed |
| `low <= conf < high` | proceed | proceed + inline readback of what was heard | re-prompt |
| `conf < low` | re-prompt | re-prompt with constraints | re-prompt |

Escalation is bounded by `consecutive_low_confidence` (reset on any turn
that proceeds): the second consecutive re-prompt offers spelled /
digit-by-digit input. With handoff disabled that is the top of the ladder
and the offer repeats; re-enabling handoff restores the third rung.

`input_confidence is None` — text modality, an older STT service, most
tests — skips gating entirely.

A re-prompt turn routes straight to `response_finalizer` with its canned
text: **zero LLM calls**. On that path the gate appends both the turn's
`HumanMessage` and its own `AIMessage`, because `intent_router` (the usual
single append point) never runs.

## Turn-level routing detail

```mermaid
flowchart TD
    U[user_utterance + input_confidence] --> GATE{confidence_gate}
    GATE -->|gated| RP[canned re-prompt<br/>-> response_finalizer, 0 LLM calls]
    GATE -->|proceed| A{pending_action set?<br/>awaiting a confirmation}
    A -->|yes| CONF[route = confirm<br/>-> confirmation_resolve]
    A -->|no| B{booking_context<br/>non-empty?}
    B -->|yes: booking in progress| G{looks like an<br/>off-topic question?<br/>rule-based, then Haiku<br/>BOOKING_INTERRUPT_CLASSIFIER}
    G -->|no: slot-filling turn| C[route = booking]
    G -->|yes| H[route = finalize<br/>canned exit-confirmation question<br/>awaiting_exit_confirmation set]
    B -->|no| D{keyword match?<br/>book / appointment / cancel /<br/>reschedule / doctor / slot ...}
    D -->|match| C
    D -->|no match| E[LLM fallback:<br/>one-word Haiku classification<br/>INTENT_ROUTER_SYSTEM_PROMPT]
    E -->|'booking' in label| C
    E -->|otherwise| F[route = faq]

    C & F & H --> I[HumanMessage appended to messages<br/>only here, never in downstream nodes]
```

Key invariant: **`intent_router` is the only node that appends the turn's
`HumanMessage`** on paths that reach it. `faq_answer` / `booking_agent`
append only their own responses — this prevents double-appending across the
`booking_agent <-> tool_executor` loop. (On the `finalize` route the router
also appends its own canned AIMessage, since no downstream LLM node runs.)
The one exception is `confidence_gate`'s re-prompt path, which bypasses the
router entirely and so appends the turn's `HumanMessage` itself. The paths
are mutually exclusive, so the single-append invariant holds.

## Explicit confirmation (`nodes/confirmation.py`)

```mermaid
stateDiagram-v2
    [*] --> Proposed: booking_agent emits a terminal tool call
    Proposed --> Asked: confirmation_prepare validates<br/>(slot parse + BookingSlots + availability)<br/>and reads back the discriminating fields
    Proposed --> Invalid: validation fails or the slot is<br/>already in rejected_slots<br/>-> error ToolMessage back to booking_agent
    Asked --> Confirmed: affirmative token<br/>(cancel: the user must state the DATE)
    Asked --> Rejected: negative token<br/>-> slot recorded in rejected_slots
    Asked --> Reprompt: unclear
    Reprompt --> Confirmed: clear answer on the retry
    Reprompt --> Abandoned: still unclear after<br/>confirmation_max_attempts<br/>-> nothing changed
    Confirmed --> [*]: fresh AIMessage with the canonicalized<br/>tool call -> tool_executor
```

Points that are load-bearing:

- `confirmation_prepare` validates **before** asking. A proposal the tool
  boundary would reject never becomes a question the user has to answer.
- It answers the pending `tool_call` with a `ToolMessage` (`PENDING_MSG`)
  so the Anthropic tool-use protocol stays valid while the user thinks.
- The readback contains only the *discriminating* fields. Long TTS invites
  barge-in, and a barged-in readback is a confirmation nobody heard.
- `confirmation_resolve` is pure token matching — **zero LLM calls**.
  Silence or garbling is never consent: unclear re-prompts, then abandons
  with nothing changed.
- **Cancellation has a stricter bar**: a bare "yes" is not enough, the user
  must state the appointment's date. Cancelling is harder to undo, so we
  require recall rather than a confirmation-shaped reflex.
- Idempotency keys derive from the *proposal*, never the confirming
  utterance, so two "yes"es to one proposal produce one booking.

In continuous voice mode a second, transport-side gate sits in front of
this one (`app/audio/confirmation_safety.py`): a confirmation-shaped
utterance is only allowed to reach the graph if the readback finished
playing before the user started speaking. That gate decides *whether* an
answer counts; the nodes here decide what it *means*.

## Mid-booking interruption flow

An off-topic question while a booking is in progress never reaches the
booking LLM. `intent_router` runs a small state machine carried entirely
inside `booking_context`:

```mermaid
stateDiagram-v2
    BookingActive --> AwaitingExit: off-topic question detected<br/>canned "exit the booking?" asked<br/>pending_question stored
    AwaitingExit --> Reset: user says yes<br/>booking_context = {}
    Reset --> [*]: pending question answered on faq branch,<br/>prefixed "Okay, I've reset your booking."
    AwaitingExit --> Paused: user says no (or unclear —<br/>never reset without explicit yes)
    Paused --> Paused: more questions answered on faq branch,<br/>each suffixed "Would you like to continue<br/>with your booking?"
    Paused --> BookingActive: user says continue / resume<br/>paused flag cleared
```

The prefix/suffix text is applied by `response_finalizer` via the per-turn
`response_prefix` / `response_suffix` state keys (reset by `intent_router`
at the start of every turn so they never leak across turns). On the yes/no
resolution turn, `user_utterance` is rewritten to the stored
`pending_question` so the semantic cache looks up (and `faq_answer` caches)
the real question, not "yes"/"no".

## Booking loop and `booking_context` lifecycle

```mermaid
stateDiagram-v2
    [*] --> Classifying: new turn
    Classifying --> BookingActive: booking intent detected
    BookingActive --> ToolLoop: LLM emits non-terminal tool_calls
    ToolLoop --> BookingActive: ToolMessage returned
    BookingActive --> AwaitingConfirmation: LLM emits a TERMINAL tool call
    AwaitingConfirmation --> ToolLoop: confirmed
    AwaitingConfirmation --> BookingActive: rejected / abandoned
    BookingActive --> InProgress: reply, no tool_calls,<br/>last tool NOT terminal
    BookingActive --> Completed: reply, no tool_calls,<br/>last tool IS terminal
    InProgress --> BookingActive: next turn short-circuits<br/>straight to booking_agent
    Completed --> Classifying: booking_context cleared,<br/>next turn re-classified
    Completed --> [*]
```

- Terminal tools (`_TERMINAL_TOOLS` in `booking_agent.py`):
  `create_appointment`, `cancel_appointment`, `reschedule_appointment`.
- Non-terminal replies set `booking_context = {"in_progress": True}` so
  slot-filling turns ("yes", "2pm works") stay on the booking branch.
- After a terminal tool completes, `booking_context = {}` frees the next
  turn to route to FAQ again.
- `booking_context` is a **coarse marker, not slot storage** — no
  doctor/date/time is tracked in it. The slots live in the message history
  and, once proposed, in `pending_action`.

## State schema (`ConversationState`, `state.py`)

`total=False` throughout: every field is optional, and nodes return only
what they change.

| Field | Written by | Purpose |
|---|---|---|
| `session_id` | transport (graph input) | Doubles as checkpointer `thread_id` |
| `patient_id` | transport (graph input) | Preferred over any model-supplied id in `booking_tools` |
| `modality` | transport, **per turn** | `text` \| `voice`. The only permitted branch on it inside the graph is prompt selection |
| `turn_id` | transport | uuid4 per user turn; all logs key on it |
| `user_timezone` | transport (browser `tz`, untrusted) | Zone for relative date parsing; falls back to `clinic_timezone` |
| `messages` | intent_router (Human), confidence_gate (re-prompt path), faq_answer/booking_agent (AI), tool_executor (Tool), confirmation (Tool + AI) | Full history, reduced with `add_messages`, persisted across turns |
| `user_utterance` | transport (graph input) | This turn's text |
| `route` | intent_router | `faq` \| `booking` \| `clarify` \| `finalize` \| `confirm` |
| `cache_hit` / `cache_answer` | semantic_cache_check | Skip-LLM signal on the faq branch |
| `booking_context` | booking_agent, intent_router (interruption flow) | In-progress marker + interruption flags: `awaiting_exit_confirmation`, `pending_question`, `paused` |
| `final_response_text` | semantic_cache_check (hit) / faq_answer / booking_agent / intent_router (finalize) / confidence_gate / confirmation / response_finalizer | What the transport sends to the client (and to TTS) |
| `response_prefix` / `response_suffix` | intent_router (reset every turn) | Per-turn wrapping applied by response_finalizer (reset notice / continue-booking offer) |
| `input_confidence` | transport, per turn | Normalized STT confidence; `None` for text |
| `stt_gate` | confidence_gate | `proceed` \| `reprompt` (\| `handoff`, dormant) |
| `stt_reflection_prefix` | confidence_gate | Mid-confidence readback ("I heard: ...") folded in by response_finalizer |
| `consecutive_low_confidence` | confidence_gate | Checkpointed escalation counter, reset on any turn that proceeds |
| `turn_idx` / `tool_error_streak` | transport, fresh each turn | The streak lives in Redis so it survives a graph-aborting error |
| `router_unclassified_streak` | intent_router | Checkpointed; counts turns the classifier couldn't label |
| `pending_action` | confirmation_prepare / resolve | The proposed terminal call: canonicalized args, readback, attempts, `prompt_turn_id` |
| `rejected_slots` | confirmation_resolve | Declined proposals, never re-proposed |
| `confirm_outcome` | confirmation nodes | Per-turn edge signal: `asked` \| `invalid` \| `confirmed` \| `rejected` \| `reprompt` \| `abandoned` |
| `confirmation_audit` | confirmation_resolve → completed by the booking tool | Decision half of the audit record |
| `prompt_playback` | transport (voice only) | Playback timing for the readback. Data, not a modality branch |
| `handoff_reason` / `handed_off` / `handoff_requested` | — | **Dormant** while handoff is disabled |

Nothing observability-related is ever put in this state: it is checkpointed
to Redis and must stay JSON-serializable. Per-turn telemetry rides a
ContextVar collector instead (`app/observability/`).

## Session & checkpoint persistence

```mermaid
sequenceDiagram
    participant WS as session_ws
    participant G as compiled graph
    participant CP as AsyncRedisSaver (Redis)

    Note over CP: init_checkpointer() at FastAPI startup<br/>(lifespan), setup() creates indices

    WS->>G: ainvoke({session_id, user_utterance, modality,<br/>input_confidence, ...}, config={thread_id})
    G->>CP: load checkpoint for thread_id
    CP-->>G: prior messages + booking_context + pending_action (or empty)
    G->>G: run nodes for this turn
    G->>CP: save updated checkpoint
    G-->>WS: final state (final_response_text, ...)
```

- `thread_id` is generated in the browser and kept in `sessionStorage`,
  **keyed per patient** — a page reload or WebSocket reconnect resumes the
  same conversation from Redis, on **any** gateway replica (the gateway
  holds no per-session state in memory). A text→voice→text sequence is one
  continuous conversation on one thread.
- Checkpointer lifecycle is owned by `app/main.py`'s lifespan:
  `init_checkpointer()` on startup, `close_checkpointer()` on shutdown.
  `graph.py` compiles the graph once, lazily, with `get_checkpointer()`.

## LLM calls per turn (cost model)

| Path | LLM calls |
|---|---|
| Gated turn (low confidence re-prompt) | **0** — canned text, straight to the finalizer |
| FAQ, semantic-cache hit | **0** |
| FAQ, keyword-routed, cache miss | 1 (faq_answer) |
| FAQ, ambiguous routing, cache miss | 2 (router fallback + faq_answer) |
| Booking, N non-terminal tool rounds | 1 + N (booking_agent re-invoked after each tool batch) |
| Terminal tool proposed → readback asked | 0 beyond the booking_agent call that proposed it (`confirmation_prepare` is validation + string building) |
| Confirmation answered (yes / no / unclear) | **0** — `confirmation_resolve` is pure token matching |
| Mid-booking off-topic question (confirmation turn) | 0–1 (interrupt classifier only if rules are ambiguous; the confirmation itself is canned) |
| Exit-confirmation yes/no resolution | 0–1 (Haiku only when the reply isn't a clear yes/no) + faq path cost |

All four system-prompt variants (`{FAQ,BOOKING}_SYSTEM_PROMPT_{TEXT,VOICE}`
in `prompts/system_prompt.py`) carry `cache_control: {"type": "ephemeral"}`
and are built once at import time — byte-identical across calls so
Anthropic's prompt caching hits on the shared prefix, one per (node,
modality). Anything session-specific (e.g. the identity line for a known
patient) is appended **after** the cached prompt, never inside it.
