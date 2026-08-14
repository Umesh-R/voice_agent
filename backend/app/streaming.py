"""Token streaming plumbing between the transport and the graph's LLM calls.

Same pattern as the observability TurnCollector: the WebSocket handler
installs an async sink in a ContextVar for the duration of a turn, and
`traced_llm_invoke(..., stream_to_client=True)` pushes text deltas into it
while the response is being generated. Nodes stay transport-blind; only
the *response-generating* LLM calls opt in (classifier calls never
stream to the client). With no sink installed -- or an LLM that can't
stream, e.g. test fakes -- everything degrades to a plain ainvoke.

The streamed tokens are a UX preview: the authoritative final text (after
response_finalizer's prefix/suffix wrapping) always arrives on the
`turn_complete` frame, and the client reconciles.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Awaitable, Callable, Iterator

TokenSink = Callable[[str], Awaitable[None]]

_sink: ContextVar[TokenSink | None] = ContextVar("token_sink", default=None)


@contextmanager
def token_stream(sink: TokenSink) -> Iterator[None]:
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def streaming_active() -> bool:
    return _sink.get() is not None


async def emit_token(text: str) -> None:
    sink = _sink.get()
    if sink is not None and text:
        await sink(text)
