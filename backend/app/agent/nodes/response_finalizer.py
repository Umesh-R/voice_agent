"""Single exit point for every branch (cache hit, faq_answer, booking_agent
final turn, intent_router / confidence_gate control responses). Normalizes
the response text and wraps it in the turn's response_prefix/suffix (set by
intent_router for the booking-interruption flow) plus the confidence gate's
readback prefix (mid-confidence slot-filling turns); the gateway reads
final_response_text off the returned state to drive TTS."""

from __future__ import annotations

from app.agent.state import ConversationState


async def response_finalizer(state: ConversationState) -> dict:
    text = (state.get("final_response_text") or "").strip()
    if not text:
        return {"final_response_text": "Sorry, I didn't catch that -- could you say that again?"}
    reflection = state.get("stt_reflection_prefix") or ""
    prefix = state.get("response_prefix") or ""
    suffix = state.get("response_suffix") or ""
    return {"final_response_text": f"{reflection}{prefix}{text}{suffix}"}
