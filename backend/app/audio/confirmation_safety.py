"""Confirmation safety for continuous (open-mic) voice mode.

THE FAILURE THIS PREVENTS: with an open mic and barge-in, a "yes" can
arrive *before the confirmation prompt has finished playing*. The user may
be answering something else, a half-heard readback, or nothing at all.
Accepting it books an appointment they never agreed to.

This lives in the transport, not the graph, for two reasons: playback
timing is a transport fact (the graph must never learn that audio
exists), and a rejected confirmation must never reach the agent at all --
the turn is discarded before invocation, so no state can move.

The graph's own confirmation nodes remain the authority on *what* a valid
confirmation means (affirmative token, active proposal, stricter cancel
bar, idempotency). This module only answers: "is this utterance allowed
to be treated as an answer to that proposal at all?"
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import settings

AFFIRMATIVE_SET = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed",
    "correct", "right", "absolutely", "please", "go ahead", "book it",
    "do it", "that's right", "sounds good", "yes please", "yeah okay",
}

ACCEPT = "accept"
REPROMPT_PLAYBACK = "reprompt_playback"
REPROMPT_CONFIDENCE = "reprompt_confidence"

REPROMPT_PLAYBACK_TEXT = (
    "Sorry -- I want to be sure you heard the whole thing before you "
    "answer. Let me read it back again."
)
REPROMPT_CONFIDENCE_TEXT = (
    "I didn't catch that clearly enough to act on it, and this step "
    "matters. Let me read it back again."
)


@dataclass
class PlaybackRecord:
    """What the client told us about the confirmation prompt's audio."""

    turn_id: str
    started_at: float | None = None
    completed_at: float | None = None
    chars_played: int = 0


@dataclass
class Verdict:
    action: str  # ACCEPT | REPROMPT_PLAYBACK | REPROMPT_CONFIDENCE
    reason: str
    reprompt_text: str = ""


def normalize(text: str) -> str:
    return re.sub(r"[^a-z' ]+", " ", text.lower()).strip()


def is_confirmation_shaped(text: str) -> bool:
    """Would the graph's confirmation resolver treat this as a yes?"""
    normalized = normalize(text)
    if normalized in AFFIRMATIVE_SET:
        return True
    first = normalized.split()
    return bool(first) and first[0] in AFFIRMATIVE_SET


def evaluate_confirmation(
    *,
    utterance: str,
    utterance_started_at: float,
    confidence: float | None,
    playback: PlaybackRecord | None,
) -> Verdict:
    """Gate a confirmation-shaped utterance against the prompt's playback.

    Silence is not consent and neither is a reflex: the confirmation is
    only allowed through if the prompt finished playing *before* the user
    started speaking, and the recognizer was confident enough.
    """
    if playback is None or playback.completed_at is None:
        return Verdict(
            REPROMPT_PLAYBACK,
            "confirmation arrived before the prompt finished playing",
            REPROMPT_PLAYBACK_TEXT,
        )

    if utterance_started_at < playback.completed_at:
        return Verdict(
            REPROMPT_PLAYBACK,
            "utterance began before playback completed",
            REPROMPT_PLAYBACK_TEXT,
        )

    if confidence is not None and confidence < settings.confirmation_confidence_floor:
        return Verdict(
            REPROMPT_CONFIDENCE,
            f"confidence {confidence:.2f} below confirmation floor "
            f"{settings.confirmation_confidence_floor}",
            REPROMPT_CONFIDENCE_TEXT,
        )

    return Verdict(ACCEPT, "playback complete and confidence sufficient")
