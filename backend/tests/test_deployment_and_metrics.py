"""Phases 10-11: turn metrics, the latency-vs-duration analysis, and the
deployment behaviours (drain on SIGTERM, session gauge)."""

from __future__ import annotations

import json

import pytest
from prometheus_client import REGISTRY

import app.session_ws as sws
from app.services.latency_report import (
    fit_latency,
    percentile,
    render_svg,
    short_utterance_stats,
)


# ------------------------------------------------------- latency analysis


def test_fit_separates_encoder_floor_from_decoder_slope():
    # synthetic: 200 ms fixed + 300 ms per second of audio
    points = [(d, 200 + 0.3 * d) for d in (500, 1000, 2000, 4000, 8000, 12000)]
    fit = fit_latency(points)
    assert fit.encoder_floor_ms == pytest.approx(200, abs=1)
    assert fit.decoder_slope_ms_per_s == pytest.approx(300, abs=1)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-6)
    assert fit.n == 6


def test_break_even_marks_where_decode_starts_dominating():
    fit = fit_latency([(d, 200 + 0.3 * d) for d in (500, 2000, 8000)])
    # 200 ms floor / 300 ms-per-s -> decode overtakes at ~667 ms of audio
    assert fit.break_even_ms == pytest.approx(667, abs=5)


def test_fit_ignores_degenerate_points_and_needs_two():
    with pytest.raises(ValueError):
        fit_latency([(0, 0), (1000, 0)])


def test_short_utterance_failures_are_tracked_separately():
    records = [
        {"audio_duration_ms": 800, "chars_generated": 0, "avg_logprob": -0.2},
        {"audio_duration_ms": 900, "chars_generated": 40, "avg_logprob": -1.4},
        {"audio_duration_ms": 1200, "chars_generated": 40, "avg_logprob": -0.3},
        {"audio_duration_ms": 5000, "chars_generated": 0, "avg_logprob": -2.0},
    ]
    stats = short_utterance_stats(records)
    assert stats["short_utterances"] == 3  # the 5 s turn is not "short"
    assert stats["short_failures"] == 2
    assert stats["short_failure_rate"] == pytest.approx(2 / 3)


def test_percentiles():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 95.0


def test_render_svg_is_self_contained():
    points = [(d, 200 + 0.3 * d) for d in (500, 2000, 8000)]
    svg = render_svg(points, fit_latency(points))
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "http" not in svg.replace("http://www.w3.org/2000/svg", "")
    assert svg.count("<circle") == 3


# ------------------------------------------------------------ turn metrics


async def test_turn_metrics_line_is_json_with_the_required_fields(caplog):
    from app.voice_pipeline import ActiveTurn, TurnMetrics, VoicePipeline

    pipeline = VoicePipeline.__new__(VoicePipeline)  # no I/O needed
    pipeline.session = type("S", (), {"thread_id": "th-1", "playback": {}})()

    turn = ActiveTurn(turn_id="t-1")
    turn.full_text = "Hello there."
    turn.metrics = TurnMetrics(
        turn_id="t-1",
        audio_duration_ms=1200,
        stt_total_ms=340,
        llm_ttft_ms=210,
        tts_first_chunk_ms=180,
        time_to_first_audio_ms=730,
        endpoint_reason="silence",
    )

    with caplog.at_level("INFO", logger="turn_metrics"):
        pipeline._emit_metrics(turn, route="booking")

    record = json.loads(caplog.records[-1].message)
    for key in (
        "turn_id", "modality", "route", "audio_duration_ms", "endpoint_reason",
        "stt_total_ms", "llm_ttft_ms", "tts_first_chunk_ms",
        "time_to_first_audio_ms", "barge_in", "chars_generated", "chars_heard",
    ):
        assert key in record, f"turn metrics missing {key}"
    assert record["modality"] == "voice"
    assert record["route"] == "booking"


def test_metric_names_exposed_for_dashboards():
    names = {m.name for m in REGISTRY.collect()}
    for expected in (
        "time_to_first_audio_seconds",
        "time_to_first_token_seconds",
        "endpoint_decision",
        "stt_hallucination_reject",
        "barge_in",
        "active_ws_sessions",
    ):
        assert expected in names, f"{expected} not exported"


# -------------------------------------------------------------- draining


class DrainSocket:
    def __init__(self):
        self.closed = None
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def close(self, code: int = 1000):
        self.closed = code


async def test_draining_refuses_new_sessions(monkeypatch):
    monkeypatch.setattr(sws, "_draining", False)
    assert sws.is_draining() is False

    sws.request_drain()
    try:
        assert sws.is_draining() is True
        socket = DrainSocket()
        await sws.handle_session(socket, "th-drain")
        assert socket.accepted is False  # never accepted while draining
        assert socket.closed == sws.CLOSE_DRAINING
    finally:
        monkeypatch.setattr(sws, "_draining", False)


async def test_readyz_reports_not_ready_while_draining(monkeypatch):
    from fastapi import Response

    from app.main import readyz

    monkeypatch.setattr(sws, "_draining", False)
    response = Response()
    assert readyz(response) == {"ready": True}
    assert response.status_code == 200

    sws.request_drain()
    try:
        response = Response()
        assert readyz(response) == {"ready": False}
        assert response.status_code == 503
    finally:
        monkeypatch.setattr(sws, "_draining", False)
