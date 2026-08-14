"""Audit trail for state-changing booking operations.

Every booking, cancellation, and reschedule persists one record from
which an operator can reconstruct the entire decision **from logs alone**:
what the user said, how confident the recognizer was, what was proposed,
what the agent read back, when that readback finished playing, when the
user started speaking their answer, the idempotency key, and the API's
response.

Written from two places that each know half the story:
  - the confirmation node records the decision half into graph state
    (proposal, prompt text, transcript, confidence, timings)
  - the booking tool records the execution half (idempotency key, API
    response) and writes the merged record here

Stored as a capped Redis list plus a structured log line, so it survives
Redis eviction in the log aggregator.
"""

from __future__ import annotations

import json
import logging
import time

from redis.asyncio import Redis

from app.config import settings

logger = logging.getLogger("booking_audit")

_LOG_KEY = "audit:bookings"


class AuditLog:
    def __init__(self, redis: Redis):
        self._redis = redis

    async def append(self, record: dict) -> None:
        record = {"ts": time.time(), **record}
        payload = json.dumps(record, ensure_ascii=False, default=str)
        await self._redis.lpush(_LOG_KEY, payload)
        await self._redis.ltrim(_LOG_KEY, 0, settings.audit_log_max_entries - 1)
        await self._redis.expire(_LOG_KEY, settings.audit_log_ttl_seconds)
        logger.info(payload)

    async def fetch(self, limit: int = 50, thread_id: str | None = None) -> list[dict]:
        raw = await self._redis.lrange(_LOG_KEY, 0, -1)
        records = [json.loads(entry) for entry in raw]
        if thread_id is not None:
            records = [r for r in records if r.get("thread_id") == thread_id]
        return records[:limit]
