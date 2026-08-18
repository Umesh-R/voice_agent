"""Per-turn conversation traces in Redis, for the read-only trace viewer.

`emit_turn_trace` sends a TurnTrace to Prometheus (aggregates, no
per-turn detail) and to one JSON log line (per-turn detail, but only
greppable). Neither answers "show me what happened in *this*
conversation", which is the question you actually have when a turn goes
wrong. This store is the third sink: one record per turn, indexed so a
conversation can be found without knowing its id in advance.

Keys::

    trace:{session_id}:turns   HASH  field str(turn_idx) -> JSON record
    trace:index                ZSET  member session_id, score last-seen
    trace:index:meta           HASH  field session_id  -> JSON summary

A hash rather than a capped list for the turns, because barge-in has to
amend a turn that was already written (see `amend`), and `LSET` against
an `LPUSH`-shifting list is fragile. Numeric ordering is restored on read
with `sorted(key=int)` -- turn 10 must not sort before turn 9.

The ZSET plus the meta hash is what makes the conversation list possible
without a `SCAN`: one `ZREVRANGE` for the ids, one `HMGET` for their
summaries, regardless of how many sessions exist.

Deliberately dependency-light -- stdlib, redis, and app.config only. The
viewer runs as a separate process and imports this module; keeping it
free of app.observability and app.agent is what stops that process
loading LangChain, fastembed and torch to render a web page.

Note `get_redis()` is built with `decode_responses=False`, so everything
that comes back is bytes: `json.loads` takes bytes fine, but hash field
names and ZSET members must be decoded explicitly. Route every read
through `_key` / `_loads` below.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from redis.asyncio import Redis

from app.config import settings

logger = logging.getLogger("trace_store")

_TURNS_KEY = "trace:{session_id}:turns"
_INDEX_KEY = "trace:index"
_META_KEY = "trace:index:meta"


def _key(raw: Any) -> str:
    return raw.decode() if isinstance(raw, bytes) else str(raw)


def _loads(raw: Any) -> dict | None:
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _dumps(record: dict) -> str:
    # default=str is a backstop only: state_delta.summarize_update
    # already reduces everything to JSON-safe primitives.
    return json.dumps(record, ensure_ascii=False, default=str)


class TraceStore:
    def __init__(self, redis: Redis, ttl_seconds: int | None = None):
        self._redis = redis
        self._ttl = ttl_seconds or settings.trace_ttl_seconds

    # ------------------------------------------------------------ write

    async def append(self, record: dict) -> None:
        """Store one turn. `record` must carry session_id and turn_idx."""
        session_id = record["session_id"]
        turn_idx = int(record.get("turn_idx") or 0)
        record.setdefault("ts", time.time())

        turns_key = _TURNS_KEY.format(session_id=session_id)
        await self._redis.hset(turns_key, str(turn_idx), _dumps(record))
        await self._redis.expire(turns_key, self._ttl)

        await self._update_summary(session_id, record)
        await self._redis.zadd(_INDEX_KEY, {session_id: record["ts"]})
        # Prune index entries whose per-session hash has already expired.
        await self._redis.zremrangebyscore(_INDEX_KEY, "-inf", time.time() - self._ttl)

        await self._enforce_turn_cap(turns_key)
        await self._enforce_session_cap()

    async def amend(self, session_id: str, turn_idx: int, patch: dict) -> None:
        """Merge `patch` into an already-stored turn.

        Exists for barge-in, which lands after the turn's record is
        written (generation finishes well before playback does) and from
        a call stack where the turn's collector is gone. A missing turn
        is a silent no-op, so callers can fire this unconditionally.
        """
        turns_key = _TURNS_KEY.format(session_id=session_id)
        existing = _loads(await self._redis.hget(turns_key, str(turn_idx)))
        if existing is None:
            return
        existing.update(patch)
        await self._redis.hset(turns_key, str(turn_idx), _dumps(existing))

    # ------------------------------------------------------------- read

    async def list_sessions(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """Conversation summaries, most recently active first."""
        ids = await self._redis.zrevrange(_INDEX_KEY, offset, offset + limit - 1)
        if not ids:
            return []
        session_ids = [_key(i) for i in ids]
        blobs = await self._redis.hmget(_META_KEY, session_ids)
        summaries = []
        for session_id, blob in zip(session_ids, blobs):
            summary = _loads(blob) or {"session_id": session_id}
            summary.setdefault("session_id", session_id)
            summaries.append(summary)
        return summaries

    async def summary(self, session_id: str) -> dict | None:
        return _loads(await self._redis.hget(_META_KEY, session_id))

    async def fetch(self, session_id: str) -> list[dict]:
        """Every stored turn for a session, oldest first."""
        raw = await self._redis.hgetall(_TURNS_KEY.format(session_id=session_id))
        if not raw:
            return []
        # Numeric sort: field names are strings, so "10" < "9" lexically.
        fields = sorted(raw.keys(), key=lambda f: int(_key(f)))
        turns = []
        for field in fields:
            record = _loads(raw[field])
            if record is not None:
                turns.append(record)
        return turns

    # --------------------------------------------------------- internal

    async def _update_summary(self, session_id: str, record: dict) -> None:
        summary = await self.summary(session_id) or {
            "session_id": session_id,
            "first_seen": record["ts"],
            "turn_count": 0,
            "modalities": [],
            "routes": {},
            "outcomes": {},
            "error_turns": 0,
            "preview": "",
            "totals_ms": [],
        }

        summary["last_seen"] = record["ts"]
        # max() rather than += so a concurrent write can't undercount and
        # the value self-heals: turn_idx is authoritative.
        summary["turn_count"] = max(
            int(summary.get("turn_count") or 0) + 1, int(record.get("turn_idx") or 0) + 1
        )
        if record.get("patient_id"):
            summary["patient_id"] = record["patient_id"]

        modality = record.get("modality")
        if modality and modality not in summary["modalities"]:
            summary["modalities"].append(modality)

        route = record.get("route") or "unknown"
        summary["routes"][route] = int(summary["routes"].get(route, 0)) + 1
        outcome = record.get("outcome") or "ok"
        summary["outcomes"][outcome] = int(summary["outcomes"].get(outcome, 0)) + 1
        if outcome in ("tool_error", "fallback"):
            summary["error_turns"] = int(summary.get("error_turns") or 0) + 1

        utterance = (record.get("stt_text") or "").strip()
        if utterance:
            if not summary.get("preview"):
                summary["preview"] = utterance[:120]
            summary["last_utterance"] = utterance[:120]

        totals = list(summary.get("totals_ms") or [])
        totals.append(round(float(record.get("total_ms") or 0), 1))
        # Bounded alongside the per-session turn cap so the summary blob
        # cannot outgrow the turns it describes.
        summary["totals_ms"] = totals[-settings.trace_max_turns_per_session :]

        await self._redis.hset(_META_KEY, session_id, _dumps(summary))

    async def _enforce_turn_cap(self, turns_key: str) -> None:
        cap = settings.trace_max_turns_per_session
        if await self._redis.hlen(turns_key) <= cap:
            return
        fields = sorted((_key(f) for f in await self._redis.hkeys(turns_key)), key=int)
        overflow = fields[: len(fields) - cap]
        if overflow:
            await self._redis.hdel(turns_key, *overflow)

    async def _enforce_session_cap(self) -> None:
        cap = settings.trace_max_sessions
        excess = await self._redis.zcard(_INDEX_KEY) - cap
        if excess <= 0:
            return
        stale = await self._redis.zrange(_INDEX_KEY, 0, excess - 1)
        for raw in stale:
            session_id = _key(raw)
            await self._redis.delete(_TURNS_KEY.format(session_id=session_id))
            await self._redis.hdel(_META_KEY, session_id)
            await self._redis.zrem(_INDEX_KEY, session_id)
