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


@dataclass
class TurnCollector:
    session_id: str
    turn_idx: int
    started_at: float = field(default_factory=time.perf_counter)
    stt_ms: float = 0.0
    stt_confidence: float | None = None  # populated once STT returns confidence (Phase 2)
    stt_text: str = ""
    route: str | None = None
    cache_hit: str | None = None  # "semantic" | "audio" | None
    llm_ms: float = 0.0
    llm_input_tokens: int = 0
    tool_calls: list[str] = field(default_factory=list)
    tool_ms: dict[str, float] = field(default_factory=dict)
    tool_errors: list[str] = field(default_factory=list)
    tts_ms: float = 0.0
    outcome: str = "ok"  # "ok" | "clarify" | "tool_error" | "fallback"


_current: ContextVar[TurnCollector | None] = ContextVar("turn_collector", default=None)


def get_collector() -> TurnCollector | None:
    return _current.get()


@contextmanager
def turn_collection(session_id: str, turn_idx: int) -> Iterator[TurnCollector]:
    collector = TurnCollector(session_id=session_id, turn_idx=turn_idx)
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


def record_llm(elapsed_ms: float, input_tokens: int) -> None:
    collector = _current.get()
    if collector is not None:
        collector.llm_ms += elapsed_ms
        collector.llm_input_tokens += input_tokens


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
