"""Sanitizes response text for text-to-speech.

The voice-mode system prompt already forbids markdown, but text produced
for chat (markdown allowed) can legitimately reach the TTS path: the
semantic FAQ cache is modality-independent by design, so an answer
generated for a text user may later be served to a voice user. Per the
layering rules, modality formatting is applied here in the TTS adapter --
outside the graph -- never inside a node.

This is a structural guarantee, not a hope: whatever goes to the
synthesizer has passed through this function, so speech never contains
markdown syntax regardless of which modality generated the text.
"""

from __future__ import annotations

import re

_CODE_FENCE = re.compile(r"```[^`]*```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1")
_TABLE_PIPE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️]")
_LEFTOVER_MD = re.compile(r"[*_#`>|]")


def sanitize_for_speech(text: str) -> str:
    """Markdown-ish chat text -> plain speakable sentences."""
    out = _CODE_FENCE.sub(" ", text)
    out = _INLINE_CODE.sub(r"\1", out)
    out = _LINK.sub(r"\1", out)
    out = _HEADING.sub("", out)
    out = _TABLE_PIPE.sub(" ", out)

    # bullet items become sentences: strip the marker and, when joining
    # multiple lines, terminate each so TTS pauses naturally between items.
    # Single-line text is left unpunctuated -- don't editorialize.
    lines = [s for s in (_BULLET.sub("", ln).strip() for ln in out.splitlines()) if s]
    if len(lines) > 1:
        lines = [s if s[-1] in ".?!:;," else s + "." for s in lines]
    out = " ".join(lines)

    out = _EMPHASIS.sub(r"\2", out)
    out = _EMOJI.sub("", out)
    out = _LEFTOVER_MD.sub("", out)  # belt and braces: no md syntax survives
    return re.sub(r"\s+", " ", out).strip()
