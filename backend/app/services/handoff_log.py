"""Queryable log of every human handoff, with its reason.

This log is the roadmap for what to fix next: each entry carries the
trigger reason, the full conversation transcript, and the partial booking
slots, so (a) the human agent picks up without the user repeating
themselves and (b) weekly review can group failures by reason. Stored as
a capped Redis list (newest first) and exposed via
GET /internal/handoffs; also emitted as a JSON log line and counted in
the `handoff_total{reason}` metric.
"""

from __future__ import annotations

import json
import logging
import time

from redis.asyncio import Redis

from app.config import settings

logger = logging.getLogger("handoff")

_LOG_KEY = "handoff:log"


class HandoffLog:
    def __init__(self, redis: Redis):
        self._redis = redis

    async def append(self, package: dict) -> None:
        package = {"ts": time.time(), **package}
        await self._redis.lpush(_LOG_KEY, json.dumps(package, ensure_ascii=False))
        await self._redis.ltrim(_LOG_KEY, 0, settings.handoff_log_max_entries - 1)
        await self._redis.expire(_LOG_KEY, settings.handoff_log_ttl_seconds)
        logger.info(json.dumps(package, ensure_ascii=False))

    async def fetch(self, limit: int = 50) -> list[dict]:
        raw = await self._redis.lrange(_LOG_KEY, 0, limit - 1)
        return [json.loads(entry) for entry in raw]
