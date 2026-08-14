"""State-conditioned decoder prefix for the STT service.

`initial_prompt` is free -- it is a decoder prefix, not extra compute --
and it measurably improves short-utterance accuracy by telling the
decoder what kind of reply to expect. Deliberately NOT
`condition_on_previous_text=True`, which gives the same benefit with a
cross-segment hallucination-loop risk we do not want on an open mic.

The "agent state" here is derived from the checkpointed booking_context,
so it stays a transport-side concern: the graph never learns that STT
exists.
"""

from __future__ import annotations

AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
COLLECTING_PHONE = "COLLECTING_PHONE"
COLLECTING_DATE = "COLLECTING_DATE"
IDLE = "IDLE"

_PROMPTS = {
    AWAITING_CONFIRMATION: (
        "The assistant asked the user to confirm the appointment. The user replied:"
    ),
    COLLECTING_PHONE: "The user is reading out a ten digit phone number.",
    COLLECTING_DATE: "The user is stating a date and time for a doctor's appointment.",
}


def agent_state_for(booking_context: dict | None, last_agent_text: str = "") -> str:
    """Map checkpointed booking state (+ the last thing the agent said) to
    a coarse STT-facing state."""
    ctx = booking_context or {}
    if ctx.get("awaiting_confirmation") or ctx.get("awaiting_exit_confirmation"):
        return AWAITING_CONFIRMATION
    lowered = last_agent_text.lower()
    if "phone" in lowered or "mobile number" in lowered:
        return COLLECTING_PHONE
    if ctx.get("in_progress") and not ctx.get("paused"):
        return COLLECTING_DATE
    return IDLE


def build_prompt(agent_state: str, recent_transcript: str = "") -> str:
    """Decoder prefix for this turn; rolling context when no slot-specific
    state applies."""
    prompt = _PROMPTS.get(agent_state)
    if prompt is not None:
        return prompt
    return recent_transcript[-200:]
