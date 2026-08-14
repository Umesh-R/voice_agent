"""Plot STT latency against audio duration from per-turn metric logs.

Usage (from backend/):

    python scripts/stt_latency_report.py --logs turn_metrics.jsonl \
        --svg docs/stt_latency.svg

Input is the `turn_metrics` logger's JSON lines (one per voice turn --
see app/voice_pipeline.py). Lines that aren't JSON are skipped, so you can
point this at a raw pod log.

Reports the encoder floor / decoder slope fit, the break-even duration
that tells you whether max_segment_ms is set correctly, p50/p95
time-to-first-audio, and the short-utterance failure rate (<1.5 s, where
errors cluster). Writes a committable SVG with --svg.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.latency_report import (  # noqa: E402
    fit_latency,
    percentile,
    render_svg,
    short_utterance_stats,
)


def load_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        start = line.find("{")
        if start < 0:
            continue
        try:
            record = json.loads(line[start:])
        except ValueError:
            continue
        if "stt_total_ms" in record:
            records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--svg", default=None)
    args = parser.parse_args()

    records = load_records(Path(args.logs))
    if len(records) < 2:
        raise SystemExit("need at least two turn-metric records")

    points = [
        (r.get("audio_duration_ms") or 0.0, r.get("stt_total_ms") or 0.0) for r in records
    ]
    fit = fit_latency(points)

    print(f"turns analysed:        {fit.n}")
    print(f"encoder floor:         {fit.encoder_floor_ms:.0f} ms (fixed per call)")
    print(f"decoder slope:         {fit.decoder_slope_ms_per_s:.0f} ms per second of audio")
    print(f"fit quality (R^2):     {fit.r_squared:.3f}")
    print(f"break-even duration:   {fit.break_even_ms:.0f} ms")
    print(
        "  -> past this, decode dominates; if it is far below "
        "SEG_MAX_SEGMENT_MS, segments are too long."
    )

    ttfa = [r["time_to_first_audio_ms"] for r in records if r.get("time_to_first_audio_ms")]
    if ttfa:
        print(f"time-to-first-audio:   p50 {percentile(ttfa, 50):.0f} ms, "
              f"p95 {percentile(ttfa, 95):.0f} ms")

    stats = short_utterance_stats(records)
    print(
        f"short utterances (<1.5s): {stats['short_utterances']} "
        f"({stats['short_failure_rate']:.1%} failed)"
    )

    if args.svg:
        Path(args.svg).parent.mkdir(parents=True, exist_ok=True)
        Path(args.svg).write_text(render_svg(points, fit), encoding="utf-8")
        print(f"\nplot written to {args.svg}")


if __name__ == "__main__":
    main()
