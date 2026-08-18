"""Drives the booking conversation: lists doctors, checks availability,
and creates/cancels/reschedules appointments via bound tools. Loops with
tool_executor until the model responds without a tool call, at which point
response_finalizer takes over. Never reads/writes the semantic cache --
booking answers are user- and date-specific.
"""

from __future__ import annotations

from datetime import datetime

from langchain_core.messages import SystemMessage, ToolMessage

from app.agent.llm import get_booking_llm, message_text
from app.agent.prompts.system_prompt import (
    BOOKING_SYSTEM_PROMPT_TEXT,
    BOOKING_SYSTEM_PROMPT_VOICE,
)
from app.agent.state import ConversationState
from app.config import settings
from app.observability import traced_llm_invoke


def _cached_system_message(text: str) -> SystemMessage:
    return SystemMessage(
        content=[{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    )


# One byte-stable variant per modality; selection on state["modality"] is
# the single permitted modality branch inside the graph.
_SYSTEM_MESSAGES = {
    "text": _cached_system_message(BOOKING_SYSTEM_PROMPT_TEXT),
    "voice": _cached_system_message(BOOKING_SYSTEM_PROMPT_VOICE),
}

# Tool calls that end a booking flow -- once one of these has just run,
# the *next* separate user turn should be free to route to faq again
# instead of being pinned to the booking branch.
_TERMINAL_TOOLS = {"create_appointment", "cancel_appointment", "reschedule_appointment"}


def _today_message(user_timezone: str | None) -> SystemMessage:
    """Today's date, in the patient's own timezone.

    The model has no reliable notion of "now" -- left to guess, it reaches
    for its training cutoff, which is how a request for the 25th of August
    2026 became a tool call for 2025-08-25. It still must not compute
    dates (the tools resolve the patient's words), but it needs an anchor
    to sanity-check one and to talk about days coherently.

    Separate message after the cached prompt, for the same reason as
    _identity_message: the cached variants must stay byte-identical, and
    this string changes daily.
    """
    from app.services.slot_parser import resolve_timezone

    today = datetime.now(resolve_timezone(user_timezone))
    return SystemMessage(
        content=(
            f"Today is {today:%A, %d %B %Y} in the patient's timezone. "
            f"Appointments can be booked from tomorrow up to "
            f"{settings.booking_max_horizon_days} days ahead. Use this only to "
            f"reason about what the patient means -- always pass their own "
            f"words to the tools and let the tools resolve the date."
        )
    )


def _identity_message(patient_id: str) -> SystemMessage:
    """Told to the model only when the session already identifies the
    patient. Without it the model has no signal either way and asks for an
    ID anyway -- which in voice mode means reading an alphanumeric string
    aloud, exactly what STT mangles worst.

    Deliberately a *separate* message appended after the cached prompt:
    the cached variants must stay byte-identical or the prompt cache
    misses, so per-session content can only ever be added after them.
    """
    return SystemMessage(
        content=(
            f"This session is already identified as patient {patient_id}. "
            f"Do not ask for a patient ID, and omit patient_id when calling "
            f"create_appointment."
        )
    )


async def booking_agent(state: ConversationState) -> dict:
    llm = get_booking_llm()
    system = _SYSTEM_MESSAGES[state.get("modality") or "text"]
    history = state.get("messages", [])  # includes this turn's HumanMessage + any tool results
    patient_id = state.get("patient_id")
    # Everything after `system` is per-turn context appended *after* the
    # cached prefix -- never inside it, or the prompt cache misses.
    prefix = [system, _today_message(state.get("user_timezone"))]
    if patient_id:
        prefix.append(_identity_message(patient_id))
    resp = await traced_llm_invoke(llm, [*prefix, *history], stream_to_client=True)

    update: dict = {"messages": [resp]}
    if not resp.tool_calls:
        text = message_text(resp)
        update["final_response_text"] = text

        last = history[-1] if history else None
        just_completed = isinstance(last, ToolMessage) and last.name in _TERMINAL_TOOLS
        # Clear booking_context once a terminal action just completed; otherwise
        # keep it marked in-progress (e.g. model is asking a clarifying question)
        # so intent_router keeps routing the next turn back to this branch.
        update["booking_context"] = {} if just_completed else {"in_progress": True}

    return update
