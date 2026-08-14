"""Semantic endpointing: deciding whether a pause means "done talking".

A fixed silence timer cuts users off mid-phone-number -- the most
damaging routine failure this system can have. Two thresholds instead:

    soft (400 ms silence) -> transcribe the snapshot, show it as interim,
                             run the completeness check:
                               incomplete -> keep listening, reset nothing
                               complete   -> end the turn NOW, don't wait
    hard (900 ms silence) -> end the turn regardless

Rules first, deliberately. They are inspectable, free, and every verdict
is logged with the interim text -- so if the measurements say rules are
insufficient, the log is the training/eval set for upgrading to a
learned turn model (Smart Turn v2, ONNX, ~10 ms CPU).
"""

from __future__ import annotations

import re

from app.audio.stt_prompt import AWAITING_CONFIRMATION, COLLECTING_PHONE

# Function words that cannot end a finished sentence -- if the user
# stopped here, they are mid-thought.
_DANGLING = (
    " and", " or", " but", " the", " a", " an", " at", " on", " for", " to",
    " my", " with", " of", " in", " is", " it's", " that", " this", " um",
    " uh", " so", " because", " if", " when", " next", " dr", " doctor",
)

PHONE_DIGITS = 10


def looks_incomplete(text: str, agent_state: str) -> bool:
    """True when the utterance looks unfinished and we should keep
    listening despite the pause."""
    t = text.strip().lower()
    if not t:
        return True

    if agent_state == COLLECTING_PHONE:
        # A pause mid-number is the failure this whole phase exists to
        # prevent -- keep listening until the slot is actually full. The
        # digit count subsumes "ends with a digit": a complete ten-digit
        # number ends with one too, and must NOT be treated as unfinished.
        return len(re.findall(r"\d", t)) < PHONE_DIGITS

    if t.endswith(_DANGLING):
        return True

    # A lone word is usually a false endpoint -- except on confirmation
    # turns, where "yes" is the entire expected utterance.
    if len(t.split()) <= 1 and agent_state != AWAITING_CONFIRMATION:
        return True

    return False
