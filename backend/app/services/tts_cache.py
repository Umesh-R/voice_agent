"""Exact-match cache for synthesized TTS audio.

Keyed by a hash of (response text, voice, cache-format version) so any
turn that produces identical response text -- across different FAQ
answers, or repeated turns -- gets audio played back without re-hitting
the TTS service. Independent of the semantic cache and the LangGraph
graph; called directly from the WebSocket handler after final_response_text
is produced, before the TTS service is invoked.
"""

from __future__ import annotations

import hashlib

from redis.asyncio import Redis

from app.config import settings

_CACHE_VERSION = "v1"
_KEY_PREFIX = "tts_cache:"


def _cache_key(text: str, voice: str) -> str:
    digest = hashlib.sha256(f"{_CACHE_VERSION}:{voice}:{text}".encode()).hexdigest()
    return f"{_KEY_PREFIX}{digest}"


class TTSCache:
    def __init__(self, redis: Redis):
        self._redis = redis

    async def get(self, text: str, voice: str) -> bytes | None:
        return await self._redis.get(_cache_key(text, voice))

    async def set(self, text: str, voice: str, audio_bytes: bytes) -> None:
        await self._redis.set(
            _cache_key(text, voice), audio_bytes, ex=settings.tts_cache_ttl_seconds
        )
