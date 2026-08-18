"""Per-turn observability collector.

A `TurnCollector` is created by the WebSocket handler at the start of each
turn and stashed in a ContextVar; graph nodes, tool wrappers, and cache
clients record into it via the module-level `record_*` helpers without any
plumbing through LangGraph state (which is checkpointed to Redis and must
stay JSON-serializable). Every helper no-ops when no collector is active,
so nodes stay callable from tests and scripts that don't set one up.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator


_MAX_NODES = 64  # a runaway tool loop must not unbound the record


@dataclass
class TurnCollector:
    session_id: str
    turn_idx: int
    # Set by the transport, never by the graph. turn_id is what joins a
    # trace to its audit record (audit:bookings keys on turn_id, while
    # TurnTrace keys on turn_idx -- neither carried both before).
    turn_id: str | None = None
    modality: str | None = None
    started_at: float = field(default_factory=time.perf_counter)
    stt_ms: float = 0.0
    stt_confidence: float | None = None  # populated once STT returns confidence (Phase 2)
    stt_text: str = ""
    route: str | None = None
    cache_hit: str | None = None  # "semantic" | "audio" | None
    llm_ms: float = 0.0
    llm_input_tokens: int = 0
    # Per-call breakdown behind the llm_ms total. A turn can pay a
    # classifier call *and* a response call, and the sum alone can't tell
    # you which one was slow -- or whether the prompt cache is hitting
    # (cache_read tokens stay 0 while the prefix is under the model's
    # minimum cacheable length).
    llm_calls: list[dict] = field(default_factory=list)
    embed_ms: float = 0.0  # local embedding model, not a network call
    cache_lookup_ms: float = 0.0  # whole semantic lookup, embed included
    first_token_ms: float | None = None  # turn start -> first streamed delta
    tool_calls: list[str] = field(default_factory=list)
    tool_ms: dict[str, float] = field(default_factory=dict)
    tool_errors: list[str] = field(default_factory=list)
    tts_ms: float = 0.0
    outcome: str = "ok"  # "ok" | "clarify" | "tool_error" | "fallback"
    # The agent's final reply, recorded once by response_finalizer (the
    # single exit point every branch passes through). Kept untruncated:
    # this is the text the user actually got.
    response_text: str = ""
    # One entry per node *execution* -- booking_agent appears twice in a
    # tool loop, so this is a list, not a dict. at_ms is the offset from
    # started_at, which is what makes a timeline possible rather than a
    # bare list of durations.
    nodes: list[dict] = field(default_factory=list)  # {name, at_ms, ms, delta}
    # Per-turn annotations that shouldn't widen TurnTrace's wire shape --
    # today, the continuous-voice TurnMetrics numbers.
    extras: dict = field(default_factory=dict)


_current: ContextVar[TurnCollector | None] = ContextVar("turn_collector", default=None)


def get_collector() -> TurnCollector | None:
    return _current.get()


@contextmanager
def turn_collection(
    session_id: str,
    turn_idx: int,
    turn_id: str | None = None,
    modality: str | None = None,
) -> Iterator[TurnCollector]:
    collector = TurnCollector(
        session_id=session_id, turn_idx=turn_idx, turn_id=turn_id, modality=modality
    )
    token = _current.set(collector)
    try:
        yield collector
    finally:
        _current.reset(token)


def record_route(route: str) -> None:
    collector = _current.get()
    if collector is not None and collector.route is None:
        collector.route = route


def record_cache_hit(cache_type: str) -> None:
    collector = _current.get()
    if collector is not None and collector.cache_hit is None:
        collector.cache_hit = cache_type


def record_llm(elapsed_ms: float, input_tokens: int, cache_read_tokens: int = 0) -> None:
    collector = _current.get()
    if collector is not None:
        collector.llm_ms += elapsed_ms
        collector.llm_input_tokens += input_tokens
        collector.llm_calls.append(
            {
                "ms": round(elapsed_ms, 1),
                "input_tokens": input_tokens,
                "cache_read_input_tokens": cache_read_tokens,
            }
        )


def record_embed(elapsed_ms: float) -> None:
    collector = _current.get()
    if collector is not None:
        collector.embed_ms += elapsed_ms


def record_cache_lookup_ms(elapsed_ms: float) -> None:
    collector = _current.get()
    if collector is not None:
        collector.cache_lookup_ms += elapsed_ms


def record_first_token() -> None:
    """Stamped by the first streamed delta of the turn, measured from the
    collector's own start so it lines up with total_ms."""
    collector = _current.get()
    if collector is not None and collector.first_token_ms is None:
        collector.first_token_ms = (time.perf_counter() - collector.started_at) * 1000


def record_tool(name: str, elapsed_ms: float) -> None:
    collector = _current.get()
    if collector is not None:
        collector.tool_calls.append(name)
        collector.tool_ms[name] = collector.tool_ms.get(name, 0.0) + elapsed_ms


def record_outcome(outcome: str) -> None:
    collector = _current.get()
    if collector is not None:
        collector.outcome = outcome


def record_tool_error(name: str, error_class: str) -> None:
    collector = _current.get()
    if collector is not None:
        collector.tool_errors.append(f"{name}:{error_class}")


def record_node(name: str, at_ms: float, elapsed_ms: float, delta: dict | None) -> None:
    """One graph node execution, in execution order.

    `delta` is the summarized partial state the node returned -- see
    observability/state_delta.py for why it is summarized rather than
    stored raw.
    """
    collector = _current.get()
    if collector is None or len(collector.nodes) >= _MAX_NODES:
        return
    collector.nodes.append(
        {
            "name": name,
            "at_ms": round(at_ms, 1),
            "ms": round(elapsed_ms, 1),
            "delta": delta or {},
        }
    )


def record_response_text(text: str) -> None:
    collector = _current.get()
    if collector is not None:
        collector.response_text = text


def record_tts_ms(elapsed_ms: float) -> None:
    collector = _current.get()
    if collector is not None:
        collector.tts_ms += elapsed_ms


def record_extra(**kwargs: object) -> None:
    collector = _current.get()
    if collector is not None:
        collector.extras.update(kwargs)
