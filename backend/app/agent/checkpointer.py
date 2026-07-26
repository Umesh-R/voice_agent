"""Redis-backed LangGraph checkpointer.

Gives the gateway multi-turn conversation state (messages, booking_context)
without hand-rolled session storage: state is keyed by thread_id == session_id
and survives across turns/reconnects/pod restarts within the checkpoint TTL,
which is also what lets the stateless gateway scale horizontally.
"""

from __future__ import annotations

from contextlib import AsyncExitStack

from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from app.config import settings

_stack: AsyncExitStack | None = None
_checkpointer: AsyncRedisSaver | None = None


async def init_checkpointer() -> AsyncRedisSaver:
    global _stack, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    _stack = AsyncExitStack()
    saver_cm = AsyncRedisSaver.from_conn_string(settings.redis_url)
    _checkpointer = await _stack.enter_async_context(saver_cm)
    await _checkpointer.setup()
    return _checkpointer


async def close_checkpointer() -> None:
    global _stack, _checkpointer
    if _stack is not None:
        await _stack.aclose()
    _stack = None
    _checkpointer = None


def get_checkpointer() -> AsyncRedisSaver:
    if _checkpointer is None:
        raise RuntimeError("Checkpointer not initialized -- call init_checkpointer() at startup")
    return _checkpointer
