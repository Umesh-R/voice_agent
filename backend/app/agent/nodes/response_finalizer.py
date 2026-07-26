"""Single exit point for every branch (cache hit, faq_answer, booking_agent
final turn). Normalizes the response text; the gateway reads
final_response_text off the returned state to drive TTS."""

from __future__ import annotations

from app.agent.state import ConversationState


async def response_finalizer(state: ConversationState) -> dict:
    text = (state.get("final_response_text") or "").strip()
    if not text:
        text = "Sorry, I didn't catch that -- could you say that again?"
    return {"final_response_text": text}
