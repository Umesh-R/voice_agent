"""STT latency vs. audio duration: the analysis Phase 10 asks for.

Expect a flat **encoder floor** (roughly constant cost per call) plus a
linear **decoder slope** (cost proportional to how much was said). Where
the two cross tells you whether `max_segment_ms` is set correctly: if the
slope dominates well before the ceiling, segments are too long and tail
latency is being paid on every turn.

Pure functions over turn-metric records so the fit is unit-testable; the
CLI wrapper (scripts/stt_latency_report.py) reads the `turn_metrics` log
lines and renders an SVG scatter + fitted line that can be committed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class Fit:
    encoder_floor_ms: float  # intercept: fixed cost per call
    decoder_slope_ms_per_s: float  # marginal cost per second of audio
    r_squared: float
    n: int

    @property
    def break_even_ms(self) -> float:
        """Audio duration at which decode cost equals the fixed floor --
        past this point, longer segments dominate turn latency."""
        if self.decoder_slope_ms_per_s <= 0:
            return float("inf")
        return (self.encoder_floor_ms / self.decoder_slope_ms_per_s) * 1000


def fit_latency(points: Sequence[tuple[float, float]]) -> Fit:
    """Least-squares fit of stt_total_ms against audio_duration_ms.
    `points` are (audio_duration_ms, stt_total_ms)."""
    usable = [(d, l) for d, l in points if d > 0 and l > 0]
    n = len(usable)
    if n < 2:
        raise ValueError("need at least two points to fit")

    xs = [d / 1000 for d, _ in usable]  # seconds
    ys = [l for _, l in usable]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    intercept = mean_y - slope * mean_x

    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot else 1.0

    return Fit(
        encoder_floor_ms=intercept,
        decoder_slope_ms_per_s=slope,
        r_squared=r2,
        n=n,
    )


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    rank = max(1, round(p / 100 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def short_utterance_stats(records: Sequence[dict], threshold_ms: float = 1500) -> dict:
    """Errors cluster in short utterances -- track them separately."""
    short = [r for r in records if (r.get("audio_duration_ms") or 0) < threshold_ms]
    failures = [
        r
        for r in short
        if not r.get("chars_generated") or (r.get("avg_logprob") or 0) < -1.0
    ]
    return {
        "short_utterances": len(short),
        "short_failures": len(failures),
        "short_failure_rate": (len(failures) / len(short)) if short else 0.0,
    }


def render_svg(points: Sequence[tuple[float, float]], fit: Fit, width=720, height=400) -> str:
    """Self-contained SVG scatter + fitted line; no plotting dependency."""
    if not points:
        return "<svg xmlns='http://www.w3.org/2000/svg'/>"
    pad = 56
    max_x = max(d for d, _ in points) or 1
    max_y = max(l for _, l in points) or 1

    def sx(d: float) -> float:
        return pad + (d / max_x) * (width - 2 * pad)

    def sy(l: float) -> float:
        return height - pad - (l / max_y) * (height - 2 * pad)

    dots = "".join(
        f"<circle cx='{sx(d):.1f}' cy='{sy(l):.1f}' r='3' fill='#2563eb' opacity='0.55'/>"
        for d, l in points
    )
    y0 = fit.encoder_floor_ms
    y1 = fit.encoder_floor_ms + fit.decoder_slope_ms_per_s * (max_x / 1000)
    line = (
        f"<line x1='{sx(0):.1f}' y1='{sy(y0):.1f}' x2='{sx(max_x):.1f}' "
        f"y2='{sy(y1):.1f}' stroke='#dc2626' stroke-width='2'/>"
    )
    floor = (
        f"<line x1='{sx(0):.1f}' y1='{sy(y0):.1f}' x2='{sx(max_x):.1f}' "
        f"y2='{sy(y0):.1f}' stroke='#6b7280' stroke-dasharray='4 4'/>"
    )
    axes = (
        f"<line x1='{pad}' y1='{height - pad}' x2='{width - pad}' y2='{height - pad}' "
        f"stroke='currentColor'/>"
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{height - pad}' stroke='currentColor'/>"
    )
    labels = (
        f"<text x='{width / 2}' y='{height - 16}' text-anchor='middle' font-size='12' "
        f"fill='currentColor'>audio duration (ms) -> {max_x:.0f}</text>"
        f"<text x='16' y='{height / 2}' font-size='12' fill='currentColor' "
        f"transform='rotate(-90 16 {height / 2})'>stt latency (ms) -> {max_y:.0f}</text>"
        f"<text x='{pad + 8}' y='{pad}' font-size='12' fill='currentColor'>"
        f"floor {fit.encoder_floor_ms:.0f} ms + {fit.decoder_slope_ms_per_s:.0f} ms/s "
        f"(R^2 {fit.r_squared:.2f}, n={fit.n})</text>"
    )
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' "
        f"width='{width}' height='{height}'>{axes}{floor}{line}{dots}{labels}</svg>"
    )
