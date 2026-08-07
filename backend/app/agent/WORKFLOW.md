# Agent Workflow — LangGraph state machine

How one turn flows through the graph, how state is shaped, and how sessions
persist across turns via the Redis checkpointer. Source of truth: `graph.py`
(wiring), `state.py` (schema), `checkpointer.py` (persistence), `nodes/*.py`
(behavior).

## Graph topology

```mermaid
---
id: ba890de7-b3aa-4bdd-a433-38f538eebd0f
---
flowchart TD
    START([START]) --> IR[intent_router]

    IR -->|route == faq| SCC[semantic_cache_check]
    IR -->|route == booking| BA[booking_agent]
    IR -->|route == clarify| FA[faq_answer]
    IR -->|route == finalize<br/>canned control response<br/>already set by the router| RF[response_finalizer]

    SCC -->|cache_hit == true<br/>final_response_text set from cache| RF[response_finalizer]
    SCC -->|cache miss| FA

    FA -->|answer generated,<br/>Q/A written to semantic cache| RF

    BA -->|response has tool_calls| TE[tool_executor]
    TE -->|ToolMessage appended| BA
    BA -->|no tool_calls<br/>final_response_text set| RF

    RF --> END([END])

    style IR fill:#146b73,color:#fff
    style RF fill:#146b73,color:#fff
```

## Turn-level decision detail

```mermaid
---
id: b1ec8970-6bbb-445b-bf28-9ce0f7b91d86
---
flowchart TD
    U[user_utterance from STT] --> A{booking_context<br/>non-empty?}
    A -->|yes: booking in progress| G{looks like an<br/>off-topic question?<br/>rule-based, then Haiku<br/>BOOKING_INTERRUPT_CLASSIFIER}
    G -->|no: slot-filling turn| B[route = booking]
    G -->|yes| H[route = finalize<br/>canned exit-confirmation question<br/>awaiting_exit_confirmation set]
    A -->|no| C{keyword match?<br/>book / appointment / cancel /<br/>reschedule / doctor / slot ...}
    C -->|match| B
    C -->|no match| D[LLM fallback:<br/>one-word Haiku classification<br/>INTENT_ROUTER_SYSTEM_PROMPT]
    D -->|'booking' in label| B
    D -->|otherwise| E[route = faq]

    B & E & H --> F[HumanMessage appended to messages<br/>only here, never in downstream nodes]
```

Key invariant: **`intent_router` is the only node that appends the turn's
`HumanMessage`**. `faq_answer` / `booking_agent` append only their own
responses — this prevents double-appending across the
`booking_agent <-> tool_executor` loop. (On the `finalize` route the router
also appends its own canned AIMessage, since no downstream LLM node runs.)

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
    BookingActive --> ToolLoop: LLM emits tool_calls
    ToolLoop --> BookingActive: ToolMessage returned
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

## State schema (`ConversationState`, `state.py`)

| Field | Written by | Purpose |
|---|---|---|
| `session_id` | ws_handler (graph input) | Doubles as checkpointer `thread_id` |
| `patient_id` | ws_handler (graph input) | Forwarded to `create_appointment` |
| `messages` | intent_router (Human), faq_answer/booking_agent (AI), tool_executor (Tool) | Full history, reduced with `add_messages`, persisted across turns |
| `user_utterance` | ws_handler (graph input) | This turn's transcript |
| `route` | intent_router | `faq` \| `booking` \| `clarify` \| `finalize` |
| `cache_hit` / `cache_answer` | semantic_cache_check | Skip-LLM signal on the faq branch |
| `booking_context` | booking_agent, intent_router (interruption flow) | In-progress marker + interruption flags: `awaiting_exit_confirmation`, `pending_question`, `paused` |
| `final_response_text` | semantic_cache_check (hit) / faq_answer / booking_agent / intent_router (finalize) / response_finalizer | What the gateway sends to TTS |
| `response_prefix` / `response_suffix` | intent_router (reset every turn) | Per-turn wrapping text applied by response_finalizer (reset notice / continue-booking offer) |

## Session & checkpoint persistence

```mermaid
sequenceDiagram
    participant WS as ws_handler
    participant G as compiled graph
    participant CP as AsyncRedisSaver (Redis)

    Note over CP: init_checkpointer() at FastAPI startup<br/>(lifespan), setup() creates indices

    WS->>G: ainvoke({session_id, patient_id, user_utterance},<br/>config={thread_id: session_id})
    G->>CP: load checkpoint for thread_id
    CP-->>G: prior messages + booking_context (or empty)
    G->>G: run nodes for this turn
    G->>CP: save updated checkpoint
    G-->>WS: final state (final_response_text, ...)
```

- `thread_id = session_id`, generated in the browser and kept in
  `sessionStorage` — a page reload or WebSocket reconnect resumes the same
  conversation from Redis, on **any** gateway replica (the gateway holds no
  per-session state in memory).
- Checkpointer lifecycle is owned by `app/main.py`'s lifespan:
  `init_checkpointer()` on startup, `close_checkpointer()` on shutdown.
  `graph.py` compiles the graph once, lazily, with `get_checkpointer()`.

## LLM calls per turn (cost model)

| Path | LLM calls |
|---|---|
| FAQ, semantic-cache hit | **0** |
| FAQ, keyword-routed, cache miss | 1 (faq_answer) |
| FAQ, ambiguous routing, cache miss | 2 (router fallback + faq_answer) |
| Booking, N tool rounds | 1 + N (booking_agent re-invoked after each tool batch) |
| Mid-booking off-topic question (confirmation turn) | 0–1 (interrupt classifier only if rules are ambiguous; the confirmation itself is canned) |
| Exit-confirmation yes/no resolution | 0–1 (Haiku only when the reply isn't a clear yes/no) + faq path cost |

Both `FAQ_SYSTEM_PROMPT` and `BOOKING_SYSTEM_PROMPT` carry
`cache_control: {"type": "ephemeral"}` and are built once at import time —
byte-identical across calls so Anthropic prompt caching hits on the shared
prefix.
