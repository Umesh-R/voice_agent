"""Single exit point for every branch (cache hit, faq_answer, booking_agent
final turn, intent_router / confidence_gate control responses). Normalizes
the response text and wraps it in the turn's response_prefix/suffix (set by
intent_router for the booking-interruption flow) plus the confidence gate's
readback prefix (mid-confidence slot-filling turns); the gateway reads
final_response_text off the returned state to drive TTS."""

from __future__ import annotations

from app.agent.state import ConversationState
from app.observability import record_response_text


async def response_finalizer(state: ConversationState) -> dict:
    text = (state.get("final_response_text") or "").strip()
    if not text:
        fallback = "Sorry, I didn't catch that -- could you say that again?"
        record_response_text(fallback)
        return {"final_response_text": fallback}
    reflection = state.get("stt_reflection_prefix") or ""
    prefix = state.get("response_prefix") or ""
    suffix = state.get("response_suffix") or ""
    final = f"{reflection}{prefix}{text}{suffix}"
    # Every branch passes through here, so one call covers cache hits,
    # canned control replies, gated re-prompts and generated answers
    # alike. Same module-level-helper pattern as record_cache_hit: the
    # node stays transport-blind and nothing enters graph state.
    record_response_text(final)
    return {"final_response_text": final}
