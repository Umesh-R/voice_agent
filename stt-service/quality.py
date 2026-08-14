"""Normalized transcription confidence from faster-whisper segments.

Kept free of any faster_whisper import (segments are duck-typed on
.text / .avg_logprob / .no_speech_prob) so this module is unit-testable
without model weights: `pytest stt-service/test_quality.py`.
"""

from __future__ import annotations

import re
from typing import Protocol, Sequence


class SegmentLike(Protocol):
    text: str
    avg_logprob: float
    no_speech_prob: float


# Whisper's decoder is a language model; on near-silence it invents
# fluent filler. These exact normalized strings never survive an open mic.
HALLUCINATION_BLOCKLIST = {
    "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "bye", "goodbye", "bye bye", "you",
    "subscribe", "please subscribe", "the end", "so", "okay", "oh",
}


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z' ]+", " ", text.lower()).strip()


def is_hallucination(seg: SegmentLike) -> bool:
    """Open-mic guard: silence-shaped confidence, blocklisted filler, or a
    repetition loop. The built-in no_speech filter is deliberately NOT
    used at its default -- it false-rejects quiet short confirmations, so
    the threshold is loosened to 0.8 and avg_logprob checked separately."""
    if seg.no_speech_prob > 0.7 and seg.avg_logprob < -1.0:
        return True
    if normalize_text(seg.text) in HALLUCINATION_BLOCKLIST:
        return True
    if getattr(seg, "compression_ratio", 0.0) > 2.4:
        return True
    return False


def stt_quality(
    segments: Sequence[SegmentLike], no_speech_threshold: float = 0.6
) -> tuple[float, str]:
    """Returns (confidence in [0, 1], quality flag).

    Confidence is the length-weighted mean of per-segment avg_logprob,
    shifted by +1 and clamped: avg_logprob of 0 (certain) -> 1.0, -1 or
    worse -> 0.0. Weighting by text length keeps a short garbage segment
    from dragging down a long confident one. A high no_speech_prob on any
    segment overrides everything -- whisper hallucinates fluent text on
    non-speech audio, and those transcripts score deceptively well.
    """
    if not segments:
        return 0.0, "empty"
    total = sum(len(s.text) for s in segments)
    if total == 0:
        return 0.0, "empty"
    if max(s.no_speech_prob for s in segments) > no_speech_threshold:
        return 0.0, "no_speech"
    avg_lp = sum(s.avg_logprob * len(s.text) for s in segments) / total
    return max(0.0, min(1.0, avg_lp + 1.0)), "ok"
