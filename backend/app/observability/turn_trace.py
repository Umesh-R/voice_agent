"""TurnTrace: the per-turn summary record.

Built from the TurnCollector at the end of every turn, then emitted as
(1) Prometheus histogram/counter observations and (2) one structured JSON
log line (`turn_trace` logger) that doubles as a greppable flight recorder
when no OTLP backend is wired up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass

from app.observability.metrics import (
    STT_CONFIDENCE,
    TIME_TO_FIRST_TOKEN,
    TURN_LATENCY_SECONDS,
)
from app.observability.turn_context import TurnCollector

logger = logging.getLogger("turn_trace")


@dataclass
class TurnTrace:
    session_id: str
    turn_idx: int
    stt_ms: float
    stt_confidence: float | None  # None until STT confidence lands (Phase 2)
    stt_text: str
    route: str  # "faq" | "booking" | "clarify" | "finalize" | "unknown"
    cache_hit: str | None  # "semantic" | "audio" | None
    llm_ms: float
    llm_input_tokens: int
    llm_calls: list[dict]  # per-call {ms, input_tokens, cache_read_input_tokens}
    embed_ms: float
    cache_lookup_ms: float
    first_token_ms: float | None  # None when nothing streamed (canned replies)
    tool_calls: list[str]
    tool_ms: dict[str, float]
    tts_ms: float
    total_ms: float
    outcome: str  # "ok" | "clarify" | "tool_error" | "fallback"


def build_turn_trace(collector: TurnCollector, total_ms: float) -> TurnTrace:
    outcome = collector.outcome
    if outcome == "ok" and collector.tool_errors:
        outcome = "tool_error"
    return TurnTrace(
        session_id=collector.session_id,
        turn_idx=collector.turn_idx,
        stt_ms=collector.stt_ms,
        stt_confidence=collector.stt_confidence,
        stt_text=collector.stt_text,
        route=collector.route or "unknown",
        cache_hit=collector.cache_hit,
        llm_ms=collector.llm_ms,
        llm_input_tokens=collector.llm_input_tokens,
        llm_calls=collector.llm_calls,
        embed_ms=collector.embed_ms,
        cache_lookup_ms=collector.cache_lookup_ms,
        first_token_ms=collector.first_token_ms,
        tool_calls=collector.tool_calls,
        tool_ms=collector.tool_ms,
        tts_ms=collector.tts_ms,
        total_ms=total_ms,
        outcome=outcome,
    )


def emit_turn_trace(trace: TurnTrace) -> None:
    route = trace.route
    TURN_LATENCY_SECONDS.labels(stage="total", route=route).observe(trace.total_ms / 1000)
    for stage, elapsed_ms in (
        ("stt", trace.stt_ms),
        ("llm", trace.llm_ms),
        ("embed", trace.embed_ms),
        ("cache_lookup", trace.cache_lookup_ms),
        ("tool", sum(trace.tool_ms.values())),
        ("tts", trace.tts_ms),
    ):
        if elapsed_ms > 0:
            TURN_LATENCY_SECONDS.labels(stage=stage, route=route).observe(elapsed_ms / 1000)

    if trace.first_token_ms is not None:
        TIME_TO_FIRST_TOKEN.labels(route=route).observe(trace.first_token_ms / 1000)

    if trace.stt_confidence is not None:
        STT_CONFIDENCE.observe(trace.stt_confidence)

    logger.info(json.dumps(asdict(trace), ensure_ascii=False))
