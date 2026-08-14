"""Sweep the semantic-cache cosine threshold over labeled question pairs
and emit a precision/recall curve.

Usage (from backend/, needs the fastembed model -- downloads once):

    python scripts/cache_threshold_sweep.py \
        --pairs scripts/data/labeled_pairs.example.jsonl \
        --out curve.csv --precision-target 0.98

Input: JSONL, one {"a": "...", "b": "...", "duplicate": true|false} per
line. `duplicate` means "serving b's cached answer for question a would
be CORRECT". Build the real dataset (~200 pairs) from production logs:
GET /internal/cache-samples gives the near-threshold population worth
labeling first; the semantic_cache hit log and session replay fill in the
rest. The script prints the curve and a *suggestion*; the threshold in
config is changed by a human, never by this script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.cache_tuning import (  # noqa: E402
    format_table,
    load_pairs,
    score_pairs,
    suggest_threshold,
    sweep,
    write_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="labeled pairs JSONL")
    parser.add_argument("--out", default=None, help="write the curve as CSV here")
    parser.add_argument("--precision-target", type=float, default=0.98)
    args = parser.parse_args()

    from app.services.semantic_cache import _embed  # loads the fastembed model

    pairs = load_pairs(args.pairs)
    print(f"Scoring {len(pairs)} labeled pairs with the production embedder...")
    rows = sweep(score_pairs(pairs, _embed))
    print(format_table(rows))

    if args.out:
        write_csv(rows, args.out)
        print(f"\nCurve written to {args.out}")

    suggestion = suggest_threshold(rows, args.precision_target)
    if suggestion is None:
        print(
            f"\nNo threshold reaches precision >= {args.precision_target} on this "
            "dataset -- do not loosen the target; collect more/better pairs."
        )
    else:
        print(
            f"\nSuggestion: lowest threshold with precision >= {args.precision_target} "
            f"is {suggestion['threshold']:.2f} "
            f"(precision {suggestion['precision']:.4f}, recall {suggestion['recall']:.4f}). "
            "Review the curve before changing SEMANTIC_CACHE_SIMILARITY_THRESHOLD."
        )


if __name__ == "__main__":
    main()
