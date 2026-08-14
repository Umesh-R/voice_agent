"""Client for the self-hosted faster-whisper STT service (stt-service/).

Two transports, selected by STT_TRANSPORT:

- "http": direct POST /transcribe (local dev / docker-compose).
- "queue": Redis work queue. The audio blob is stored at
  `stt:job:{id}:audio` (decode options at `stt:job:{id}:meta`), the job id
  is RPUSHed to `stt:queue`, and the reply arrives via BLPOP on
  `stt:result:{id}`. Only the job id travels through the list, so its
  length is an honest backlog count -- the signal KEDA scales STT pods on
  and the gateway sheds load on.

`segmented=True` marks audio the gateway already VAD-segmented: the
service then decodes with the latency-first parameter set and applies the
hallucination guard (see stt-service/main.py). `prompt` is the
state-conditioned decoder prefix (app/audio/stt_prompt.py) -- free
accuracy on short utterances, unlike condition_on_previous_text.

Swapping to a managed STT API later (Groq Whisper, Deepgram) only
requires pointing STT_SERVICE_URL/this client at a new base URL + auth
header -- keep TranscriptionResult as the stable surface."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

import httpx

from app.config import settings
from app.services.redis_client import get_redis


@dataclass
class TranscriptionResult:
    text: str
    confidence: float | None  # None when the STT service predates confidence reporting
    quality: str  # "ok" | "empty" | "no_speech" | "hallucination"
    metrics: dict = field(default_factory=dict)  # no_speech_prob, avg_logprob, ...


class STTClient:
    def __init__(self, base_url: str | None = None):
        self._base_url = (base_url or settings.stt_service_url).rstrip("/")

    async def transcribe(
        self,
        audio_bytes: bytes,
        content_type: str = "audio/webm",
        prompt: str | None = None,
        segmented: bool = False,
        suffix: str | None = None,
    ) -> TranscriptionResult:
        if settings.stt_transport == "queue":
            return await self._transcribe_via_queue(audio_bytes, prompt, segmented, suffix)
        return await self._transcribe_via_http(
            audio_bytes, content_type, prompt, segmented, suffix
        )

    async def _transcribe_via_http(
        self,
        audio_bytes: bytes,
        content_type: str,
        prompt: str | None,
        segmented: bool,
        suffix: str | None,
    ) -> TranscriptionResult:
        # The service picks a temp-file suffix from this filename so
        # faster-whisper's ffmpeg-based decoder sniffs the container
        # correctly: browser MediaRecorder blobs are webm/opus, while
        # VAD-segmented audio is raw PCM wrapped as WAV.
        filename = f"audio{suffix or ('.wav' if segmented else '.webm')}"
        files = {"audio": (filename, audio_bytes, content_type)}
        data = {"prompt": prompt or "", "segmented": str(segmented).lower()}
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as client:
            resp = await client.post("/transcribe", files=files, data=data)
        resp.raise_for_status()
        return self._parse(resp.json())

    async def _transcribe_via_queue(
        self,
        audio_bytes: bytes,
        prompt: str | None,
        segmented: bool,
        suffix: str | None,
    ) -> TranscriptionResult:
        redis = get_redis()
        job_id = uuid.uuid4().hex
        meta = {
            "prompt": prompt or "",
            "segmented": segmented,
            "suffix": suffix or (".wav" if segmented else ".webm"),
        }
        await redis.set(f"stt:job:{job_id}:audio", audio_bytes, ex=60)
        await redis.set(f"stt:job:{job_id}:meta", json.dumps(meta), ex=60)
        await redis.rpush(settings.stt_queue_name, job_id)
        reply = await redis.blpop(
            f"stt:result:{job_id}", timeout=settings.stt_queue_timeout_seconds
        )
        if reply is None:
            raise TimeoutError(
                f"STT queue produced no result within "
                f"{settings.stt_queue_timeout_seconds}s (job {job_id})"
            )
        return self._parse(json.loads(reply[1]))

    @staticmethod
    def _parse(data: dict) -> TranscriptionResult:
        # .get fallbacks keep a rolling deploy safe: an old STT pod that only
        # returns {"text"} yields confidence=None, which the gate passes through.
        return TranscriptionResult(
            text=data["text"],
            confidence=data.get("confidence"),
            quality=data.get("quality", "ok"),
            metrics=data.get("metrics") or {},
        )
