"""Instrumentation helpers used at the call sites (nodes, tools, clients).

Each helper both opens an OTel child span (nested under the active `turn`
span via context propagation) and records timings into the active
TurnCollector. All of them degrade to plain execution when no collector /
tracer provider is configured.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Awaitable, Callable, TypeVar

from langchain_core.messages import BaseMessage

from app.observability.metrics import TOOL_ERROR
from app.observability.tracing import get_tracer
from app.observability.turn_context import (
    record_first_token,
    record_llm,
    record_tool,
    record_tool_error,
)

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


def _chunk_text(chunk: Any) -> str:
    from app.agent.llm import message_text

    return message_text(chunk)


async def traced_llm_invoke(
    llm: Any, messages: list[BaseMessage | Any], stream_to_client: bool = False
) -> Any:
    """`await llm.ainvoke(messages)` wrapped in an `llm` span + collector
    timing. With stream_to_client=True and an active token sink
    (app/streaming.py), the call streams instead and pushes text deltas to
    the client as they generate; the aggregated message is returned either
    way. Falls back to ainvoke for models/fakes without astream."""
    from app.streaming import emit_token, streaming_active

    use_stream = stream_to_client and streaming_active() and hasattr(llm, "astream")
    start = time.perf_counter()
    with get_tracer().start_as_current_span("llm"):
        if use_stream:
            full: Any = None
            async for chunk in llm.astream(messages):
                text = _chunk_text(chunk)
                if text:
                    # First *visible* delta of the turn -- leading chunks
                    # can carry metadata with no text, and those aren't
                    # what the user perceives as the response starting.
                    record_first_token()
                await emit_token(text)
                full = chunk if full is None else full + chunk
            resp = full if full is not None else await llm.ainvoke(messages)
        else:
            resp = await llm.ainvoke(messages)
    elapsed_ms = (time.perf_counter() - start) * 1000

    usage = getattr(resp, "usage_metadata", None) or {}
    # Anthropic reports prompt-cache reads under input_token_details; a
    # persistent 0 here means the cached prefix never hit (see the prompt
    # caching note in CLAUDE.md).
    details = usage.get("input_token_details") or {}
    record_llm(
        elapsed_ms,
        int(usage.get("input_tokens") or 0),
        int(details.get("cache_read") or 0),
    )
    return resp


def traced_node(span_name: str) -> Callable[[F], F]:
    """Wraps an async graph node in a named span (e.g. `route`)."""

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            with get_tracer().start_as_current_span(span_name):
                return await fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


def traced_tool(fn: F) -> F:
    """Wraps an async tool implementation in a `tool.<name>` span, records
    per-tool latency, and counts failures by exception class. Applied under
    `@tool` so the exception still propagates to ToolNode's error handling."""

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        with get_tracer().start_as_current_span(f"tool.{fn.__name__}"):
            try:
                result = await fn(*args, **kwargs)
            except Exception as exc:
                TOOL_ERROR.labels(tool=fn.__name__, error_class=type(exc).__name__).inc()
                record_tool_error(fn.__name__, type(exc).__name__)
                record_tool(fn.__name__, (time.perf_counter() - start) * 1000)
                raise
        record_tool(fn.__name__, (time.perf_counter() - start) * 1000)
        return result

    return wrapper  # type: ignore[return-value]
