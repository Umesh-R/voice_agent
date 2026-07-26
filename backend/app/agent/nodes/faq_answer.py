"""Answers company/booking-process questions with Claude Haiku 4.5.

The system prompt is marked with an ephemeral cache breakpoint: it's
identical on every call, so Claude's prompt caching keeps the large,
stable FAQ corpus prefix cheap across turns/sessions. Only append new
content after the breakpoint (the running message history + this turn).
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from app.agent.llm import get_llm
from app.agent.prompts.system_prompt import FAQ_SYSTEM_PROMPT
from app.agent.state import ConversationState
from app.services.redis_client import get_redis
from app.services.semantic_cache import SemanticCache

_SYSTEM_MESSAGE = SystemMessage(
    content=[
        {
            "type": "text",
            "text": FAQ_SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }
    ]
)


async def faq_answer(state: ConversationState) -> dict:
    llm = get_llm()
    history = state.get("messages", [])  # already includes this turn's HumanMessage
    resp = await llm.ainvoke([_SYSTEM_MESSAGE, *history])
    answer_text = resp.content if isinstance(resp.content, str) else str(resp.content)

    cache = SemanticCache(get_redis())
    await cache.store(state["user_utterance"], answer_text)

    return {"final_response_text": answer_text, "messages": [resp]}
