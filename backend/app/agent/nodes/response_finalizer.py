"""Single exit point for every branch (cache hit, faq_answer, booking_agent
final turn, intent_router control responses). Normalizes the response text
and wraps it in the turn's response_prefix/suffix (set by intent_router for
the booking-interruption flow); the gateway reads final_response_text off
the returned state to drive TTS."""

from __future__ import annotations

from app.agent.state import ConversationState


async def response_finalizer(state: ConversationState) -> dict:
    text = (state.get("final_response_text") or "").strip()
    if not text:
        return {"final_response_text": "Sorry, I didn't catch that -- could you say that again?"}
    prefix = state.get("response_prefix") or ""
    suffix = state.get("response_suffix") or ""
    return {"final_response_text": f"{prefix}{text}{suffix}"}
