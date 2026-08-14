"""Phase 6 completeness rules and Phase 7 sentence buffering.

Both are pure functions -- the integration behaviour (soft endpoint keeps
listening, sentences get synthesized as they complete) lives in
test_voice_pipeline.py."""

from __future__ import annotations

import pytest

from app.audio.endpointing import looks_incomplete
from app.audio.sentence_stream import SentenceBuffer
from app.audio.stt_prompt import (
    AWAITING_CONFIRMATION,
    COLLECTING_DATE,
    COLLECTING_PHONE,
    IDLE,
    agent_state_for,
    build_prompt,
)

# ------------------------------------------------------ completeness


@pytest.mark.parametrize(
    "text,state,incomplete",
    [
        # the failure this phase exists to prevent
        ("nine eight seven six 5", COLLECTING_PHONE, True),
        ("my number is 98765", COLLECTING_PHONE, True),
        ("98765 43210", COLLECTING_PHONE, False),
        # dangling function words
        ("book me with dr rao on the", IDLE, True),
        ("I'd like to see a dermatologist and", IDLE, True),
        ("can I book for tuesday at", COLLECTING_DATE, True),
        # complete utterances
        ("book me with dr rao on tuesday", COLLECTING_DATE, False),
        ("what are your opening hours", IDLE, False),
        # single words: noise normally, the whole answer on confirmation
        ("yes", AWAITING_CONFIRMATION, False),
        ("yes", IDLE, True),
        ("", IDLE, True),
    ],
)
def test_looks_incomplete(text, state, incomplete):
    assert looks_incomplete(text, state) is incomplete


def test_agent_state_derives_from_booking_context():
    assert agent_state_for({"awaiting_confirmation": True}) == AWAITING_CONFIRMATION
    assert agent_state_for({"awaiting_exit_confirmation": True}) == AWAITING_CONFIRMATION
    assert agent_state_for({"in_progress": True}) == COLLECTING_DATE
    assert agent_state_for({"in_progress": True, "paused": True}) == IDLE
    assert agent_state_for({}) == IDLE
    assert agent_state_for({}, "What's your phone number?") == COLLECTING_PHONE


def test_build_prompt_is_state_conditioned():
    assert "confirm" in build_prompt(AWAITING_CONFIRMATION)
    assert "ten digit" in build_prompt(COLLECTING_PHONE)
    # no slot-specific state -> rolling context, capped at 200 chars
    rolling = build_prompt(IDLE, "x" * 500)
    assert len(rolling) == 200


# --------------------------------------------------------- sentences


def _feed_all(buf: SentenceBuffer, deltas: list[str]) -> list:
    spans = []
    for delta in deltas:
        spans.extend(buf.feed(delta))
    spans.extend(buf.flush())
    return spans


def test_sentences_emit_at_boundaries_with_char_ranges():
    buf = SentenceBuffer()
    spans = _feed_all(buf, ["Sure. ", "Dr. Rao ", "is free at two. ", "Shall I book it?"])
    assert [s.text for s in spans] == [
        "Sure.",
        "Dr. Rao is free at two.",
        "Shall I book it?",
    ]
    # ranges are contiguous and index into the full response text
    full = "Sure. Dr. Rao is free at two. Shall I book it?"
    assert spans[0].char_start == 0
    for span in spans:
        assert full[span.char_start : span.char_end].strip() == span.text
    assert spans[-1].char_end == len(full)


def test_abbreviation_and_decimal_do_not_split():
    buf = SentenceBuffer()
    spans = _feed_all(buf, ["The fee is 12.50 with Dr. Rao today."])
    assert [s.text for s in spans] == ["The fee is 12.50 with Dr. Rao today."]


def test_soft_boundary_only_past_min_chars():
    buf = SentenceBuffer(soft_min_chars=20, hard_max_chars=200)
    # comma before the minimum stays buffered
    assert buf.feed("Yes, ok") == []
    spans = buf.feed("ay we can do that, and then more text follows")
    assert spans and spans[0].text.endswith(",")


def test_hard_cap_forces_a_cut_on_whitespace():
    buf = SentenceBuffer(soft_min_chars=1000, hard_max_chars=40)
    spans = buf.feed("word " * 20)
    assert spans
    assert all(len(s.text) <= 40 for s in spans)
    assert not spans[0].text.endswith("wor")  # cut on a space, not mid-word


def test_flush_emits_trailing_fragment():
    buf = SentenceBuffer()
    buf.feed("No terminator here")
    spans = buf.flush()
    assert [s.text for s in spans] == ["No terminator here"]


def test_empty_flush_emits_nothing():
    assert SentenceBuffer().flush() == []
