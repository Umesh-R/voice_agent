# TTS Workflow — edge-tts synthesis

When speech synthesis happens, what gates it, and how the service talks to
Microsoft's Edge TTS endpoint. Source of truth: `main.py` (this folder),
`backend/app/audio/tts_client.py` (caller), `backend/app/services/tts_cache.py`
(cache in front of it).

## When TTS is invoked

TTS runs **once per turn, last**, only after the agent has produced
`final_response_text` — and only if the Redis audio cache misses. It is never
called speculatively or mid-graph.

```mermaid
flowchart TD
    A[response_finalizer returns<br/>final_response_text] --> B[ws_handler sends<br/>agent_text JSON frame first]
    B --> C{TTSCache.get<br/>sha256 of v1 : voice : text}
    C -->|hit| D[cached mp3 bytes<br/>returned instantly<br/>no network call at all]
    C -->|miss| E[POST /synthesize<br/>to tts-service pod]
    E --> F[edge_tts.Communicate text, voice]
    F --> G[Microsoft Edge TTS service<br/>external, outbound HTTPS/WSS]
    G --> H[stream chunks<br/>type == audio collected<br/>into one buffer]
    H --> I[Response audio/mpeg mp3]
    I --> J[TTSCache.set<br/>TTL 604800s / 7 days]
    D & J --> K[binary WS frame to browser<br/>queued for playback]

    E -.->|any exception| L[degrade gracefully:<br/>error frame 'voice playback unavailable'<br/>text answer already delivered,<br/>WebSocket stays alive]

    style G stroke-dasharray: 5 5
    style L stroke:#b5601f
```

## Conditions & failure behavior

| Condition | Behavior |
|---|---|
| Cache hit on `(text, voice)` | tts-service is never contacted; audio served from Redis |
| Cache miss | One `/synthesize` call, result cached for 7 days |
| tts-service pod down / Microsoft endpoint unreachable | `ws_handler` catches the exception, sends an error frame; the turn still completes text-only |
| Same reply text produced by a *different* route/turn | Still a cache hit — the hash covers text+voice only, not conversation context |
| Voice or cache-format change | `_CACHE_VERSION` ("v1") is part of the hash — bump it to invalidate all cached audio at once |

## Settings

| Setting | Where | Default | Notes |
|---|---|---|---|
| `TTS_VOICE` | env → `config.py` (gateway) and `main.py` (service) | `en-IN-NeerjaNeural` | Indian-English neural voice; per-request override via `voice` in the request body |
| `TTS_SERVICE_URL` | env → `config.py` | `http://localhost:8002` (`http://tts-service:8002` in compose/k8s) | The gateway-side swap point |
| `TTS_CACHE_TTL_SECONDS` | env → `config.py` | `604800` (7 days) | Redis TTL on cached audio |
| Output format | fixed | mp3 (`audio/mpeg`) | Frontend builds its playback `Blob` as `audio/mpeg` to match |

## What "model" means here

There is **no local model**. `edge-tts` proxies Microsoft Edge's online
read-aloud neural voices — free, no API key, nothing baked into the image.
Consequences:

- The pod is I/O-bound, not CPU-bound → sized tiny in k8s
  (50m–300m CPU vs. the STT pod's 500m–1.5 CPU).
- The pod **requires outbound network access**; this is the one part of the
  audio pipeline that is not self-hosted/offline (STT is fully local).
- Per-request latency includes an internet round trip — which is exactly why
  the Redis audio cache sits in front of it: repeated answers (greetings,
  cached FAQ responses) skip Microsoft entirely.

## Service endpoints

```mermaid
sequenceDiagram
    participant GW as gateway (tts_client.py)
    participant TS as tts-service :8002
    participant MS as Microsoft Edge TTS

    GW->>TS: POST /synthesize {text, voice?}
    TS->>MS: Communicate(text, voice).stream()
    MS-->>TS: audio chunks (mp3)
    TS-->>GW: 200 audio/mpeg (full buffer)

    Note over TS: GET /healthz → {status, default_voice}<br/>used by k8s readiness/liveness probes
```
