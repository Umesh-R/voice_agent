"""Bridge from the end-of-turn collector to the Redis trace store.

`emit_turn_trace` stays synchronous and unchanged -- it is the Prometheus
and log-line sink, and both of those are non-blocking. Persisting is a
network call, so it gets its own async entry point that each turn site
awaits immediately afterwards.

**Awaiting this does not make the user wait.** At all four turn sites the
persist happens in a `finally` that runs *after* `turn_complete` and
`state: IDLE` have already gone out on the socket; the cost is one Redis
round trip before the next turn can start, on the pool the checkpointer
already holds open. Awaiting keeps ordering intact and keeps failures
visible, both of which `asyncio.create_task` would give up -- and every
exception is swallowed here anyway, so a trace-store outage can never
break a turn. If measurement ever shows the round trip matters, the
escape hatch is a background task plus a module-level set holding a
reference to it (without which the GC can collect a pending task).

The record stored is a superset of TurnTrace: it keeps `tool_errors`
(which `build_turn_trace` folds away into `outcome`, losing which tool
failed and why), the node timeline, the response text, and the voice
pipeline's TurnMetrics.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from typing import Any

from app.config import settings
from app.observability.turn_context import TurnCollector
from app.observability.turn_trace import TurnTrace
from app.services.trace_store import TraceStore

logger = logging.getLogger("trace_sink")


def build_trace_record(
    collector: TurnCollector, trace: TurnTrace, voice: dict | None = None
) -> dict:
    record = asdict(trace)
    record.update(
        {
            "ts": time.time(),
            "turn_id": collector.turn_id,
            "modality": collector.modality,
            "response_text": collector.response_text,
            "nodes": collector.nodes,
            # Kept even though build_turn_trace drops them: "which tool
            # failed, with which exception" is exactly what the viewer
            # exists to show.
            "tool_errors": collector.tool_errors,
            "voice": voice,
        }
    )
    if collector.extras:
        record["extras"] = collector.extras
    return record


async def persist_turn_trace(
    redis: Any,
    collector: TurnCollector,
    trace: TurnTrace,
    voice: dict | None = None,
    patient_id: str | None = None,
) -> None:
    if not settings.trace_store_enabled:
        return
    try:
        record = build_trace_record(collector, trace, voice)
        if patient_id:
            record["patient_id"] = patient_id
        await TraceStore(redis).append(record)
    except Exception:  # a debugging surface must never break a turn
        logger.warning("could not persist turn trace", exc_info=True)


async def amend_turn_trace(
    redis: Any, session_id: str, turn_idx: int, patch: dict
) -> None:
    if not settings.trace_store_enabled:
        return
    try:
        await TraceStore(redis).amend(session_id, turn_idx, patch)
    except Exception:
        logger.warning("could not amend turn trace", exc_info=True)


class TurnTraceRecorder:
    """Session-scoped handle injected into VoicePipeline.

    The pipeline must not import `get_redis` itself: tests build
    pipelines with no Redis at all, and a module-level import would have
    ~25 of them opening real connections. Injecting it keeps the null
    case (`recorder=None`) free.
    """

    def __init__(self, redis: Any, session_id: str, patient_id: str | None = None):
        self._redis = redis
        self._session_id = session_id
        self._patient_id = patient_id

    async def next_turn_idx(self) -> int:
        """Shares the counter the text path uses, so turn numbering stays
        continuous across a text -> voice -> text conversation."""
        from app.services.session_replay import SessionReplayStore

        return await SessionReplayStore(self._redis).next_turn_idx(self._session_id)

    async def persist(
        self, collector: TurnCollector, trace: TurnTrace, voice: dict | None = None
    ) -> None:
        await persist_turn_trace(
            self._redis, collector, trace, voice, patient_id=self._patient_id
        )

    async def amend(self, turn_idx: int | None, patch: dict) -> None:
        if turn_idx is None:
            return
        await amend_turn_trace(self._redis, self._session_id, turn_idx, patch)
