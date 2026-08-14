"""Threshold-sweep math for the semantic cache.

Consumes labeled question pairs -- {"a": ..., "b": ..., "duplicate": bool}
-- scores each pair with the production embedder, sweeps the cosine
threshold, and produces a precision/recall curve. The point is to *look at
the curve* and pick a threshold with eyes open (target precision >= 0.98:
a wrong cancellation-policy answer is worse than a cache miss); nothing
here writes config.

Pure functions so the sweep is unit-testable with a fake embedder; the
CLI wrapper lives in scripts/cache_threshold_sweep.py. Labeled pairs come
from session logs: the near-threshold sample list (GET
/internal/cache-samples) is exactly the population worth labeling first.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np


@dataclass
class ScoredPair:
    similarity: float
    duplicate: bool


def load_pairs(path: str | Path) -> list[dict]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            pairs.append(json.loads(line))
    return pairs


def score_pairs(
    pairs: Iterable[dict], embed: Callable[[str], np.ndarray]
) -> list[ScoredPair]:
    scored = []
    for pair in pairs:
        a, b = embed(pair["a"]), embed(pair["b"])
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
        scored.append(
            ScoredPair(similarity=float(np.dot(a, b) / denom), duplicate=bool(pair["duplicate"]))
        )
    return scored


def sweep(
    scored: Sequence[ScoredPair], thresholds: Sequence[float] | None = None
) -> list[dict]:
    """One row per threshold: tp/fp/fn/tn, precision, recall. A pair
    "hits" when similarity >= threshold; precision is the fraction of hits
    that were true duplicates -- exactly the cache's serve-correctness."""
    if thresholds is None:
        thresholds = [round(0.50 + i * 0.01, 2) for i in range(46)]  # 0.50 .. 0.95
    rows = []
    for threshold in thresholds:
        tp = sum(1 for s in scored if s.similarity >= threshold and s.duplicate)
        fp = sum(1 for s in scored if s.similarity >= threshold and not s.duplicate)
        fn = sum(1 for s in scored if s.similarity < threshold and s.duplicate)
        tn = sum(1 for s in scored if s.similarity < threshold and not s.duplicate)
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            }
        )
    return rows


def suggest_threshold(rows: Sequence[dict], precision_target: float = 0.98) -> dict | None:
    """Lowest threshold meeting the precision target (recall only falls as
    the threshold rises, so the lowest qualifying threshold maximizes
    recall). A suggestion for a human to weigh against the curve -- never
    applied automatically."""
    qualifying = [r for r in rows if r["precision"] >= precision_target and r["tp"] > 0]
    if not qualifying:
        return None
    return min(qualifying, key=lambda r: r["threshold"])


def format_table(rows: Sequence[dict]) -> str:
    header = f"{'thr':>5} {'tp':>4} {'fp':>4} {'fn':>4} {'tn':>4} {'precision':>9} {'recall':>7}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['threshold']:>5.2f} {r['tp']:>4} {r['fp']:>4} {r['fn']:>4} "
            f"{r['tn']:>4} {r['precision']:>9.4f} {r['recall']:>7.4f}"
        )
    return "\n".join(lines)


def write_csv(rows: Sequence[dict], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
