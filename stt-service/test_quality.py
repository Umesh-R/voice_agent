"""Unit tests for the pure confidence math -- no faster-whisper needed.

Run with: pytest stt-service/test_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quality import is_hallucination, normalize_text, stt_quality  # noqa: E402


def seg(
    text: str,
    avg_logprob: float,
    no_speech_prob: float = 0.0,
    compression_ratio: float = 1.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
    )


def test_no_segments_is_empty():
    assert stt_quality([]) == (0.0, "empty")


def test_all_empty_text_is_empty():
    assert stt_quality([seg("", -0.1), seg("", -0.2)]) == (0.0, "empty")


def test_no_speech_overrides_good_logprob():
    confidence, quality = stt_quality([seg("hello there", -0.1, no_speech_prob=0.9)])
    assert (confidence, quality) == (0.0, "no_speech")


def test_no_speech_threshold_is_configurable():
    segments = [seg("hello", -0.1, no_speech_prob=0.5)]
    assert stt_quality(segments, no_speech_threshold=0.4)[1] == "no_speech"
    assert stt_quality(segments, no_speech_threshold=0.6)[1] == "ok"


def test_length_weighted_mean():
    # 10 chars at -0.2 and 30 chars at -0.8 -> weighted avg_logprob -0.65
    segments = [seg("a" * 10, -0.2), seg("b" * 30, -0.8)]
    confidence, quality = stt_quality(segments)
    assert quality == "ok"
    assert confidence == pytest.approx(0.35)


def test_confidence_clamped_to_unit_interval():
    assert stt_quality([seg("hi", 0.5)])[0] == 1.0
    assert stt_quality([seg("hi", -2.0)])[0] == 0.0


def test_single_confident_segment():
    confidence, quality = stt_quality([seg("book an appointment", -0.15)])
    assert quality == "ok"
    assert confidence == pytest.approx(0.85)


# --------------------------------------------------- hallucination guard


def test_silence_shaped_confidence_is_rejected():
    assert is_hallucination(seg("Thank you.", -1.5, no_speech_prob=0.9))


def test_blocklisted_filler_is_rejected_even_when_confident():
    """Whisper emits these fluently on near-silence, with good logprobs."""
    for filler in ("Thank you.", "Thanks for watching!", "Bye.", "you"):
        assert is_hallucination(seg(filler, -0.1)), filler


def test_repetition_loop_is_rejected():
    assert is_hallucination(seg("yes yes yes yes yes", -0.2, compression_ratio=3.0))


def test_real_speech_survives_the_guard():
    for text in (
        "book me an appointment on tuesday",
        "yes",  # short confirmations must NOT be treated as hallucinations
        "nine eight seven six five four three two one zero",
        "yeah okay",
    ):
        assert not is_hallucination(seg(text, -0.35, no_speech_prob=0.4)), text


def test_quiet_short_confirmation_is_kept():
    """The reason no_speech_threshold is loosened: a quiet "yes" scores
    high no_speech_prob but is real speech with a decent logprob."""
    assert not is_hallucination(seg("yeah", -0.5, no_speech_prob=0.75))


def test_normalize_text():
    assert normalize_text("  Thank you!! ") == "thank you"
    assert normalize_text("Yes, please.") == "yes  please"
