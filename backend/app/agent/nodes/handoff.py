"""Human handoff: the last rung of the degradation ladder.

Reached only via the turn gate's `handoff` edge (confidence_gate.py
decides *when*; this node does the handing off). Packages the full
conversation transcript plus every piece of partial booking state --
booking_context, the pending confirmation proposal, rejected slots,
patient id -- into the queryable handoff log, so the human agent picks up
exactly where the assistant left off and the user never repeats
themselves. Sets `handed_off` so subsequent turns get a short holding
response instead of re-triggering."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from app.agent.state import ConversationState
from app.observability import observe_handoff, record_outcome
from app.services.handoff_log import HandoffLog
from app.services.redis_client import get_redis

HANDOFF_TEXT = (
    "I'm sorry for the trouble. I'm connecting you with a team member who "
    "can help you finish this -- they'll have everything we've discussed "
    "so far, so you won't need to repeat yourself. One moment please."
)
POST_HANDOFF_TEXT = (
    "A team member has your details and will be with you shortly. "
    "Thanks for your patience."
)


def _transcript(state: ConversationState) -> list[dict]:
    entries = []
    for message in state.get("messages", []):
        content = message.content if isinstance(message.content, str) else str(message.content)
        entries.append({"role": message.type, "content": content})
    return entries


async def handoff(state: ConversationState) -> dict:
    reason = state.get("handoff_reason") or "unspecified"
    package = {
        "session_id": state.get("session_id"),
        "reason": reason,
        "turn_idx": state.get("turn_idx"),
        "transcript": _transcript(state),
        "partial_slots": {
            "patient_id": state.get("patient_id"),
            "booking_context": state.get("booking_context") or {},
            "pending_action": state.get("pending_action"),
            "rejected_slots": state.get("rejected_slots") or [],
        },
    }
    await HandoffLog(get_redis()).append(package)
    observe_handoff(reason)
    record_outcome("fallback")

    return {
        "messages": [AIMessage(content=HANDOFF_TEXT)],
        "final_response_text": HANDOFF_TEXT,
        "handed_off": True,
        "handoff_requested": True,
    }
