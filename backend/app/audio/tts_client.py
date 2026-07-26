"""Thin client for the self-hosted Piper TTS service (tts-service/),
wrapping the exact-hash TTS cache (app/services/tts_cache.py) so callers
just get "synthesized audio for this text", cached or not."""

from __future__ import annotations

import httpx
from redis.asyncio import Redis

from app.config import settings
from app.services.tts_cache import TTSCache


class TTSClient:
    def __init__(self, redis: Redis, base_url: str | None = None, voice: str | None = None):
        self._base_url = (base_url or settings.tts_service_url).rstrip("/")
        self._voice = voice or settings.tts_voice
        self._cache = TTSCache(redis)

    async def synthesize(self, text: str) -> bytes:
        cached = await self._cache.get(text, self._voice)
        if cached is not None:
            return cached

        async with httpx.AsyncClient(base_url=self._base_url, timeout=30) as client:
            resp = await client.post("/synthesize", json={"text": text, "voice": self._voice})
        resp.raise_for_status()
        audio_bytes = resp.content

        await self._cache.set(text, self._voice, audio_bytes)
        return audio_bytes
