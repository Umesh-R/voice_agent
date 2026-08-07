# STT Workflow — faster-whisper transcription

How browser audio becomes the transcript the agent runs on. Source of truth:
`main.py` (this folder), `backend/app/audio/stt_client.py` (caller),
`backend/app/ws_handler.py` (where the result gates the rest of the turn).

## End-to-end path

```mermaid
flowchart TD
    A[browser: hold-to-talk released<br/>MediaRecorder blob, webm/opus] --> B[one binary WebSocket frame<br/>to gateway /ws/voice]
    B --> C[stt_client.transcribe<br/>multipart POST /transcribe<br/>filename audio.webm]
    C --> D[stt-service pod]
    D --> E[write upload to temp file<br/>faster-whisper decodes via ffmpeg,<br/>needs a real file path + suffix]
    E --> F[model.transcribe<br/>language=en, vad_filter=True]
    F --> G[join segment texts,<br/>delete temp file]
    G --> H{transcript empty<br/>after strip?}
    H -->|yes| I[error frame:<br/>'I did not catch any speech'<br/>turn ends, no LLM/TTS cost]
    H -->|no| J[transcript JSON frame to browser<br/>then agent graph runs]

    C -.->|STT pod down / timeout| K[error frame:<br/>'could not hear that'<br/>WebSocket stays alive]

    style K stroke:#b5601f
    style I stroke:#b5601f
```

The empty-transcript gate matters for cost: silence or breath noise
(mostly suppressed by `vad_filter`) ends the turn before any Claude or TTS
spend happens.

## Model lifecycle

```mermaid
sequenceDiagram
    participant K8s as k8s / docker
    participant S as stt-service :8001
    participant M as WhisperModel

    Note over K8s: image build: model downloaded and<br/>baked in (no Hugging Face access needed at runtime)

    K8s->>S: start pod
    S->>M: load on @startup (base.en, cpu, int8)
    Note over S: readiness probe /healthz has<br/>initialDelaySeconds=15 to cover model load
    M-->>S: loaded
    S-->>K8s: ready, traffic allowed

    loop per request
        S->>M: transcribe(temp_file, language=en, vad_filter=True)
        M-->>S: segments
    end
```

## Settings

| Setting | Where | Default | Notes |
|---|---|---|---|
| `WHISPER_MODEL` | env (service + Docker build arg) | `base.en` | English-only checkpoint — project scope is English; `small.en` is the quality upgrade if CPU allows |
| `WHISPER_COMPUTE_TYPE` | env (service) | `int8` | Quantized CPU inference; fastest/cheapest on a local cluster |
| `STT_SERVICE_URL` | env → gateway `config.py` | `http://localhost:8001` (`http://stt-service:8001` in compose/k8s) | The gateway-side swap point for a managed STT API later |
| Language | hardcoded in `transcribe()` | `en` | Matches the `.en` model; change both together |
| VAD filter | hardcoded | `True` | Trims silence/non-speech before decoding |

## Design notes

- **Fully self-hosted and offline** — the model is baked into the image at
  build time, so the pod needs no outbound network access (contrast with
  tts-service, which calls Microsoft per request). Marginal cost per
  transcription is zero.
- **CPU-bound** → the heaviest pod in the stack (500m–1.5 CPU requested) and
  the one whose HPA matters most under concurrent load.
- **Batch, not streaming**: one complete clip in, one transcript out, matching
  the push-to-talk protocol. If the UX ever moves to live partial transcripts,
  this service (and the WS protocol) is where streaming would be introduced.
