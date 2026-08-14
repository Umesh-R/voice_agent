"""Answers company/booking-process questions with Claude Haiku 4.5.

The system prompt is marked with an ephemeral cache breakpoint: each
modality variant is byte-identical on every call, so Claude's prompt
caching keeps the large, stable FAQ corpus prefix cheap across
turns/sessions (one cache prefix per modality). Only append new content
after the breakpoint (the running message history + this turn).

Selecting the prompt variant on state["modality"] is the single
permitted modality branch inside the graph.
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from app.agent.llm import get_llm, message_text
from app.agent.prompts.system_prompt import (
    FAQ_SYSTEM_PROMPT_TEXT,
    FAQ_SYSTEM_PROMPT_VOICE,
)
from app.agent.state import ConversationState
from app.observability import traced_llm_invoke
from app.services.redis_client import get_redis
from app.services.semantic_cache import SemanticCache, cache_eligible


def _cached_system_message(text: str) -> SystemMessage:
    return SystemMessage(
        content=[{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    )


_SYSTEM_MESSAGES = {
    "text": _cached_system_message(FAQ_SYSTEM_PROMPT_TEXT),
    "voice": _cached_system_message(FAQ_SYSTEM_PROMPT_VOICE),
}


async def faq_answer(state: ConversationState) -> dict:
    llm = get_llm()
    system = _SYSTEM_MESSAGES[state.get("modality") or "text"]
    history = state.get("messages", [])  # already includes this turn's HumanMessage
    resp = await traced_llm_invoke(llm, [system, *history], stream_to_client=True)
    answer_text = message_text(resp)

    # Only user-state-free turns feed the generic_faq namespace -- an
    # answer produced mid-booking may lean on this user's context.
    if cache_eligible(dict(state)):
        cache = SemanticCache(get_redis())
        await cache.store(state["user_utterance"], answer_text)

    return {"final_response_text": answer_text, "messages": [resp]}
