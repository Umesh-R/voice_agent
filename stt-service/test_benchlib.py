"""Unit tests for the benchmark math. Run with: pytest stt-service/test_benchlib.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchlib import percentile, wer  # noqa: E402


def test_wer_identical_is_zero():
    assert wer("book me an appointment", "book me an appointment") == 0.0


def test_wer_ignores_case_and_punctuation():
    assert wer("Book me an appointment!", "book me an appointment") == 0.0


def test_wer_substitution():
    assert wer("book me an appointment", "book me an apartment") == pytest.approx(0.25)


def test_wer_insertion_and_deletion():
    assert wer("cancel my visit", "please cancel my visit") == pytest.approx(1 / 3)
    assert wer("cancel my visit", "cancel visit") == pytest.approx(1 / 3)


def test_wer_empty_reference():
    assert wer("", "") == 0.0
    assert wer("", "hello") == 1.0


def test_percentile_nearest_rank():
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    assert percentile(values, 50) == 50.0
    assert percentile(values, 95) == 100.0
    assert percentile([42.0], 95) == 42.0


def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        percentile([], 50)
