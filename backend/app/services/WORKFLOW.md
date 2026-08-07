# Cache Workflow — semantic FAQ cache, TTS audio cache, checkpointer

One Redis instance, three distinct jobs with different keys, hit criteria,
and TTLs. Source of truth: `semantic_cache.py`, `tts_cache.py`,
`redis_client.py` (this folder) and `../agent/checkpointer.py`.

## The three caches at a glance

| | Semantic FAQ cache | TTS audio cache | LangGraph checkpointer |
|---|---|---|---|
| Purpose | Skip the LLM on recurring FAQ questions | Skip synthesis on repeated reply text | Multi-turn conversation state |
| Key | `faq_cache:entry:<uuid>` + `faq_cache:index` set | `tts_cache:sha256(v1:voice:text)` | thread-keyed checkpoint structures (`thread_id = session_id`) |
| Match type | **Approximate** — embedding cosine similarity ≥ 0.75 | **Exact** — byte-identical text+voice hash | Exact thread lookup |
| Value | JSON: question, answer, embedding vector, created_at | Raw mp3 bytes | Serialized graph state (messages, booking_context) |
| TTL | 86,400s (1 day) | 604,800s (7 days) | Managed by checkpointer |
| Written by | `faq_answer` node (after every LLM answer) | `tts_client` (after every synthesis) | Graph runtime (every turn) |
| Read by | `semantic_cache_check` node (faq route only) | `tts_client` (every turn, before synthesis) | Graph runtime (every turn) |

## Caching strategy — what is cached and what never is

```mermaid
flowchart TD
    A[turn produces a response] --> B{which route?}
    B -->|faq| C[semantic cache:<br/>READ before LLM,<br/>WRITE after LLM]
    B -->|booking| D[semantic cache:<br/>NEVER read, NEVER written<br/>answers are user/date-specific]
    C & D --> E[TTS audio cache:<br/>ALWAYS consulted,<br/>keyed on text+voice only]

    style D stroke:#b5601f
```

Two independent layers, two different justifications:

1. **Semantic cache** saves an LLM call when the *question* recurs, even
   paraphrased ("what are your hours" ≈ "when are you open").
2. **TTS cache** saves a synthesis round trip when the *answer text*
   recurs — including across routes (a booking-branch greeting repeated
   verbatim still hits, because the audio cache doesn't care where the text
   came from). This is why it lives outside the graph, in `tts_client.py`.

## Semantic cache lookup, step by step

```mermaid
flowchart TD
    Q[user_utterance] --> E1[embed with fastembed<br/>BAAI/bge-small-en-v1.5, CPU, in-process]
    E1 --> S1[SMEMBERS faq_cache:index]
    S1 --> L[for each entry id:<br/>GET faq_cache:entry:id,<br/>cosine similarity vs stored embedding]
    L --> M{best score >= threshold 0.75?}
    M -->|yes| H[HIT: return stored answer<br/>graph skips faq_answer entirely]
    M -->|no| X[MISS: faq_answer calls Claude]
    X --> W[store: SET entry JSON with TTL 86400<br/>SADD id to index]
```

Design decisions worth knowing:

- **Brute-force cosine in Python, not a Redis vector index.** Plain
  `redis:7-alpine` suffices at FAQ-corpus scale (tens to low hundreds of
  entries). Swap to RedisVL/Redis Stack only if the corpus grows large —
  `SemanticCache.lookup()/store()` signatures wouldn't change.
- **Threshold 0.75 is calibrated to this embedding model.** Measured with
  `bge-small-en-v1.5`: true paraphrases score ~0.75–0.78, unrelated
  questions ~0.65–0.70. A "generic" 0.9 was tried first and never caught a
  paraphrase. If the model changes, re-measure — don't guess.
- **Expiry is TTL-only, with one loose end**: entry blobs expire after a
  day, but their ids stay in the `faq_cache:index` set; `lookup()` skips
  ids whose blob is gone (GET returns nil). Harmless at this scale, but the
  index is the thing to clean if it ever grows unbounded.
- **Staleness tradeoff**: a cached answer can outlive a prompt/corpus edit
  by up to the TTL. After editing `faq_corpus.md`, flush with
  `DEL faq_cache:index` + `SCAN`/`DEL` on `faq_cache:entry:*` (or just
  `FLUSHDB` in dev).

## TTS cache, step by step

```mermaid
flowchart TD
    T[final_response_text + voice] --> K[key = tts_cache: +<br/>sha256 of 'v1 : voice : text']
    K --> G{GET key}
    G -->|bytes| P[play cached mp3<br/>no network call]
    G -->|nil| S[POST /synthesize -> edge-tts -><br/>Microsoft Edge TTS]
    S --> W2[SET key mp3-bytes EX 604800]
    W2 --> P
```

- `_CACHE_VERSION = "v1"` is baked into the hash — bump it to invalidate
  every cached clip at once (e.g. if the output format or voice pipeline
  changes).
- Voice is part of the key, so switching `TTS_VOICE` never serves audio in
  the old voice; the old entries just age out.

## Checkpointer (state, not a cache — but same Redis)

```mermaid
sequenceDiagram
    participant B as browser
    participant G1 as gateway pod A
    participant G2 as gateway pod B
    participant R as Redis

    B->>G1: turn 1 (session_id=s1)
    G1->>R: load checkpoint thread_id=s1 (empty)
    G1->>R: save state after turn
    Note over B: reconnect lands on a different pod
    B->>G2: turn 2 (same session_id=s1)
    G2->>R: load checkpoint thread_id=s1
    Note over G2: full history + booking_context restored —<br/>this is what makes the gateway stateless
```

## Failure mode

All three share the single Redis deployment: if Redis is down, the
checkpointer, both caches, and therefore the agent graph fail closed — the
gateway catches this per-turn and sends an error frame rather than hanging
(see `ws_handler._handle_turn`). Redis is the stack's one stateful
single-point-of-failure by design (accepted for a budget local cluster;
managed Redis with replication is the cloud-scale answer).
