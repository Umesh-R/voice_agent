"""Idempotency for state-changing booking operations, in two layers.

Layer 1 (client-side, this module): before calling the booking API, claim
a Redis key derived from the *semantic content* of the operation -- never a
fresh UUID, which would defeat the purpose on retry. If the key already
holds a completed result, return it without calling the API at all. This
also makes LangGraph checkpoint replays safe: a re-executed tool node hits
the stored result instead of re-calling the API, because Redis -- unlike
graph state -- survives outside the checkpoint being replayed.

Layer 2 (server-side): the same key is sent as an `Idempotency-Key` header
so the booking API can dedup on its side (see BookingClient). The bundled
mock API honors it; whether the company's real API does is UNKNOWN (the
contract was assumed, see booking_client.py).

Residual race window, deliberately not papered over: if this process dies
after the API call succeeds but before the result is stored (or the store
fails), the claim is released and a retry will call the API again. Only
layer 2 closes that window. If the real API turns out to ignore
`Idempotency-Key`, that gap is real and must be raised with the API team
rather than hidden here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Awaitable, Callable

from redis.asyncio import Redis

from app.config import settings

_KEY_PREFIX = "idem:"
_PENDING = json.dumps({"status": "pending"})


class IdempotencyConflict(Exception):
    """Another in-flight call holds the claim for this operation and no
    result appeared within the polling window."""


def booking_idem_key(session_id: str, patient_id: str, slot_iso: str, provider_id: str) -> str:
    raw = f"{session_id}|{patient_id}|{provider_id}|{slot_iso}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def operation_idem_key(appointment_id: str, operation: str, qualifier: str = "") -> str:
    """Cancel/reschedule key on appointment + operation. `qualifier` carries
    the reschedule target slot so re-rescheduling to a *different* time is a
    new operation, not a replay of the previous one."""
    raw = f"{appointment_id}|{operation}|{qualifier}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class IdempotencyGuard:
    def __init__(
        self,
        redis: Redis,
        ttl_seconds: int | None = None,
        poll_attempts: int = 5,
        poll_delay_seconds: float = 0.2,
    ):
        self._redis = redis
        self._ttl = ttl_seconds or settings.idempotency_ttl_seconds
        self._poll_attempts = poll_attempts
        self._poll_delay = poll_delay_seconds

    async def run(
        self, key: str, call: Callable[[], Awaitable[dict[str, Any]]]
    ) -> tuple[dict[str, Any], bool]:
        """Execute `call` at most once per key within the TTL.

        Returns (result, was_replay). Claim-then-store: SET NX claims the
        key as pending; the loser of the race polls for the winner's stored
        result instead of calling the API a second time. On failure the
        claim is released so the user can retry.
        """
        redis_key = _KEY_PREFIX + key
        claimed = await self._redis.set(redis_key, _PENDING, nx=True, ex=self._ttl)
        if not claimed:
            stored = await self._await_stored_result(redis_key)
            if stored is not None:
                return stored, True
            raise IdempotencyConflict(
                "An identical operation is already in flight and has not "
                "completed yet -- not calling the booking API again."
            )

        try:
            result = await call()
        except Exception:
            # Release the claim so a retry is possible. If the API call
            # actually went through before failing, only the server-side
            # Idempotency-Key header prevents a duplicate on that retry.
            await self._redis.delete(redis_key)
            raise

        await self._redis.set(
            redis_key, json.dumps({"status": "done", "result": result}), ex=self._ttl
        )
        return result, False

    async def _await_stored_result(self, redis_key: str) -> dict[str, Any] | None:
        for attempt in range(self._poll_attempts):
            raw = await self._redis.get(redis_key)
            if raw is not None:
                data = json.loads(raw)
                if data.get("status") == "done":
                    return data["result"]
            if attempt < self._poll_attempts - 1:
                await asyncio.sleep(self._poll_delay)
        return None
