"""Exact-match cache for synthesized TTS audio.

Keyed by a hash of (response text, voice, speed, cache-format version) so
any turn that produces identical response text -- across different FAQ
answers, or repeated turns -- gets audio played back without re-hitting
the TTS service. Independent of the semantic cache and the LangGraph
graph; called from TTSClient after final_response_text is produced.

Hit-rate note: every canned system string (re-prompts, confirmations,
handoff messages, interruption texts) is a deterministic module constant
precisely so this cache catches them -- if the hit rate is low, look for
newly introduced *varied* phrasings of fixed messages before touching the
cache itself.
"""

from __future__ import annotations

import hashlib

from redis.asyncio import Redis

from app.config import settings

_CACHE_VERSION = "v2"  # v2: speed joined the key
_KEY_PREFIX = "tts_cache:"


def _cache_key(text: str, voice: str, speed: str) -> str:
    digest = hashlib.sha256(f"{_CACHE_VERSION}:{voice}:{speed}:{text}".encode()).hexdigest()
    return f"{_KEY_PREFIX}{digest}"


class TTSCache:
    def __init__(self, redis: Redis):
        self._redis = redis

    async def get(self, text: str, voice: str, speed: str) -> bytes | None:
        return await self._redis.get(_cache_key(text, voice, speed))

    async def set(self, text: str, voice: str, speed: str, audio_bytes: bytes) -> None:
        await self._redis.set(
            _cache_key(text, voice, speed), audio_bytes, ex=settings.tts_cache_ttl_seconds
        )
