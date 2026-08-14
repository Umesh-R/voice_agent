"""Sentence buffering for streaming TTS.

Without this, first-audio latency is the full LLM generation time. Tokens
are accumulated until a speakable boundary, then each sentence is
synthesized while the rest of the response is still generating.

Every emitted sentence carries the **character range of the response text
it represents**. That mapping is not decoration: Phase 8 truncates
conversation history to what the user actually heard, and without char
ranges there is no way to know what that was.

Boundary rules (config-free, deliberately simple):
  - hard boundary on . ? ! (not inside a decimal or abbreviation)
  - soft boundary on , ; : past `soft_min_chars`
  - forced cut at `hard_max_chars` on the last whitespace
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class SentenceSpan:
    text: str
    char_start: int
    char_end: int


@dataclass
class AudioChunk:
    turn_id: str
    seq: int
    text: str
    char_start: int
    char_end: int
    pcm: bytes


# A terminator not preceded by a digit ("12.50"); abbreviations ("Dr.")
# are excluded separately since the char before the dot is a letter.
_HARD_END = re.compile(r"(?<![0-9])[.!?]+[\"')\]]*(?=\s|$)")
_SOFT_END = re.compile(r"[,;:](?=\s|$)")
_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "st", "no", "vs", "etc", "approx", "dept",
}
_TRAILING_WORD = re.compile(r"([A-Za-z]+)\.$")


def _is_abbreviation(text_through_terminator: str) -> bool:
    match = _TRAILING_WORD.search(text_through_terminator)
    return bool(match) and match.group(1).lower() in _ABBREVIATIONS


class SentenceBuffer:
    """Feed token deltas, get complete sentences with char ranges."""

    def __init__(self, soft_min_chars: int = 60, hard_max_chars: int = 120):
        self.soft_min_chars = soft_min_chars
        self.hard_max_chars = hard_max_chars
        self._buf = ""
        self._emitted_chars = 0  # char offset into the full response text

    def feed(self, delta: str) -> list[SentenceSpan]:
        self._buf += delta
        return self._drain()

    def flush(self) -> list[SentenceSpan]:
        """End of generation: emit whatever remains."""
        spans = self._drain()
        tail = self._buf.strip()
        if tail:
            spans.append(self._emit(len(self._buf)))
        return [s for s in spans if s.text]

    def _drain(self) -> list[SentenceSpan]:
        spans: list[SentenceSpan] = []
        while True:
            cut = self._find_boundary()
            if cut is None:
                return spans
            span = self._emit(cut)
            if span.text:
                spans.append(span)

    def _find_boundary(self) -> int | None:
        for match in _HARD_END.finditer(self._buf):
            if not _is_abbreviation(self._buf[: match.end()]):
                return match.end()
        if len(self._buf) >= self.soft_min_chars:
            soft = _SOFT_END.search(self._buf, self.soft_min_chars)
            if soft:
                return soft.end()
        if len(self._buf) >= self.hard_max_chars:
            window = self._buf[: self.hard_max_chars]
            space = window.rfind(" ")
            return space + 1 if space > 0 else self.hard_max_chars
        return None

    def _emit(self, cut: int) -> SentenceSpan:
        raw = self._buf[:cut]
        self._buf = self._buf[cut:]
        start = self._emitted_chars
        end = start + len(raw)
        self._emitted_chars = end
        return SentenceSpan(text=raw.strip(), char_start=start, char_end=end)
