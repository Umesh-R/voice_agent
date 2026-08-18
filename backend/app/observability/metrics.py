"""Prometheus metrics for the gateway, scraped from GET /metrics.

Metric names follow the plan's contract exactly as exposed on the wire:
prometheus_client appends `_total` to Counter sample names, so the Counter
objects are declared *without* the suffix (`tool_error` -> `tool_error_total`).

`cache_hit_ratio` is a per-process running ratio since startup, maintained
from in-process hit/miss counts -- good enough for a dashboard gauge; the
raw counts are also exported so PromQL can compute windowed ratios.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Voice-turn latency runs ~100ms (full cache hit) to several seconds
# (LLM + tool loop + TTS), so buckets cluster sub-second and fan out to 13s.
_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0)

TURN_LATENCY_SECONDS = Histogram(
    "turn_latency_seconds",
    "Per-turn latency by pipeline stage",
    ["stage", "route"],
    buckets=_LATENCY_BUCKETS,
)

STT_CONFIDENCE = Histogram(
    "stt_confidence",
    "Normalized STT confidence per turn (0-1)",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

TOOL_ERROR = Counter(
    "tool_error",  # exposed as tool_error_total
    "Booking tool failures",
    ["tool", "error_class"],
)

CACHE_HIT_RATIO = Gauge(
    "cache_hit_ratio",
    "Running cache hit ratio since process start",
    ["cache_type"],
)

CACHE_LOOKUP = Counter(
    "cache_lookup",  # exposed as cache_lookup_total; raw counts behind the gauge
    "Cache lookups by outcome",
    ["cache_type", "outcome"],
)

BOOKING_FUNNEL = Counter(
    "booking_funnel",  # exposed as booking_funnel_total
    "Booking funnel stage transitions",
    ["stage"],  # intent_detected | slots_filled | confirmed | api_success
)

STT_GATE_DECISION = Counter(
    "stt_gate_decision",  # exposed as stt_gate_decision_total
    "Confidence-gate decisions per turn",
    ["tier", "stake", "action"],
)

HANDOFF = Counter(
    "handoff",  # exposed as handoff_total
    "Human handoffs by trigger reason",
    ["reason"],
)

SEMANTIC_GUARD_BLOCK = Counter(
    "semantic_cache_guard_block",  # exposed as semantic_cache_guard_block_total
    "Semantic cache hits blocked by the lexical guard",
)

STT_QUEUE_DEPTH = Gauge(
    "stt_queue_depth",
    "STT work-queue backlog as last observed by the gateway",
)

# THE user-facing number: end of user speech -> first audio byte out.
TIME_TO_FIRST_AUDIO = Histogram(
    "time_to_first_audio_seconds",
    "End of user speech to first synthesized audio chunk",
    ["modality"],
    buckets=(0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0, 5.0),
)

# Its text-path sibling: turn start -> first streamed token. Responses
# stream, so this is what a chat user actually waits through -- total_ms
# keeps running while they are already reading.
TIME_TO_FIRST_TOKEN = Histogram(
    "time_to_first_token_seconds",
    "Turn start to first streamed response token",
    ["route"],
    buckets=(0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0),
)

ENDPOINT_DECISION = Counter(
    "endpoint_decision",  # exposed as endpoint_decision_total
    "Soft-endpoint completeness verdicts",
    ["verdict", "agent_state"],
)

HALLUCINATION_REJECT = Counter(
    "stt_hallucination_reject",  # exposed as stt_hallucination_reject_total
    "Utterances rejected by the hallucination guard (agent not invoked)",
    ["quality"],
)

BARGE_IN = Counter(
    "barge_in",  # exposed as barge_in_total
    "Server-confirmed barge-ins",
)

ACTIVE_WS_SESSIONS = Gauge(
    "active_ws_sessions",
    "Open /ws/session connections on this pod (HPA scale signal)",
)

LOAD_SHED = Counter(
    "load_shed",  # exposed as load_shed_total
    "Turns acknowledged with the pre-synthesized clip due to backlog",
)

_cache_counts: dict[str, list[int]] = {}  # cache_type -> [hits, lookups]


def observe_gate_decision(tier: str, stake: str, action: str) -> None:
    STT_GATE_DECISION.labels(tier=tier, stake=stake, action=action).inc()


def observe_handoff(reason: str) -> None:
    HANDOFF.labels(reason=reason).inc()


def observe_time_to_first_audio(modality: str, seconds: float) -> None:
    TIME_TO_FIRST_AUDIO.labels(modality=modality).observe(seconds)


def observe_cache_lookup(cache_type: str, hit: bool) -> None:
    CACHE_LOOKUP.labels(cache_type=cache_type, outcome="hit" if hit else "miss").inc()
    counts = _cache_counts.setdefault(cache_type, [0, 0])
    counts[0] += int(hit)
    counts[1] += 1
    CACHE_HIT_RATIO.labels(cache_type=cache_type).set(counts[0] / counts[1])


def observe_funnel_stage(stage: str) -> None:
    BOOKING_FUNNEL.labels(stage=stage).inc()


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
