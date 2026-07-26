"""Thin client for the self-hosted faster-whisper STT service
(stt-service/). Swapping to a managed STT API later (Groq Whisper,
Deepgram) only requires pointing STT_SERVICE_URL/this client at a new
base URL + auth header -- see the k8s deployment notes in the plan."""

from __future__ import annotations

import httpx

from app.config import settings


class STTClient:
    def __init__(self, base_url: str | None = None):
        self._base_url = (base_url or settings.stt_service_url).rstrip("/")

    async def transcribe(self, audio_bytes: bytes, content_type: str = "audio/webm") -> str:
        # Browser MediaRecorder defaults to webm/opus; the STT service picks a
        # temp-file suffix from this filename so faster-whisper's ffmpeg-based
        # decoder can sniff the container correctly.
        files = {"audio": ("audio.webm", audio_bytes, content_type)}
        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as client:
            resp = await client.post("/transcribe", files=files)
        resp.raise_for_status()
        return resp.json()["text"]
