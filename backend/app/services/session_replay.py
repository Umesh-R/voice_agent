"""Session replay: per-turn {audio, transcript, agent_state} in Redis.

Enabled by SESSION_REPLAY_ENABLED (off by default -- recorded audio is
user data; only turn it on where retention has been signed off). Turn
records live in a list `replay:{session_id}:turns`; audio blobs sit in
sibling keys so fetching transcripts doesn't drag megabytes of audio
through Redis. Everything expires together after SESSION_REPLAY_TTL_SECONDS
(default 7 days).

`next_turn_idx` is also the per-session turn counter used by TurnTrace,
kept in Redis (not gateway memory) so the numbering survives reconnects
and horizontal scaling. It runs regardless of the replay flag.
"""

from __future__ import annotations

import base64
import json
import time

from redis.asyncio import Redis

from app.config import settings

_TURNS_KEY = "replay:{session_id}:turns"
_AUDIO_KEY = "replay:{session_id}:audio:{turn_idx}"
_COUNTER_KEY = "session:{session_id}:turn_counter"


class SessionReplayStore:
    def __init__(self, redis: Redis, ttl_seconds: int | None = None):
        self._redis = redis
        self._ttl = ttl_seconds or settings.session_replay_ttl_seconds

    async def next_turn_idx(self, session_id: str) -> int:
        """0-based, monotonically increasing per session."""
        key = _COUNTER_KEY.format(session_id=session_id)
        count = await self._redis.incr(key)
        await self._redis.expire(key, self._ttl)
        return int(count) - 1

    async def append(
        self,
        session_id: str,
        turn_idx: int,
        audio_bytes: bytes,
        transcript: str,
        agent_state: dict,
    ) -> None:
        turns_key = _TURNS_KEY.format(session_id=session_id)
        audio_key = _AUDIO_KEY.format(session_id=session_id, turn_idx=turn_idx)
        record = {
            "turn_idx": turn_idx,
            "ts": time.time(),
            "transcript": transcript,
            "agent_state": agent_state,
        }
        await self._redis.rpush(turns_key, json.dumps(record, ensure_ascii=False))
        await self._redis.expire(turns_key, self._ttl)
        await self._redis.set(audio_key, audio_bytes, ex=self._ttl)

    async def fetch(self, session_id: str, include_audio: bool = False) -> list[dict]:
        turns_key = _TURNS_KEY.format(session_id=session_id)
        raw_turns = await self._redis.lrange(turns_key, 0, -1)
        turns: list[dict] = []
        for raw in raw_turns:
            record = json.loads(raw)
            if include_audio:
                audio_key = _AUDIO_KEY.format(
                    session_id=session_id, turn_idx=record["turn_idx"]
                )
                audio = await self._redis.get(audio_key)
                record["audio_b64"] = (
                    base64.b64encode(audio).decode() if audio is not None else None
                )
            turns.append(record)
        return turns
