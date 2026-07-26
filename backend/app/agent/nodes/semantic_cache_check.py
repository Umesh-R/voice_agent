"""Checks the FAQ semantic cache before paying for an LLM call.
Only reachable on the faq route -- booking answers are never cached here."""

from __future__ import annotations

from app.agent.state import ConversationState
from app.services.redis_client import get_redis
from app.services.semantic_cache import SemanticCache


async def semantic_cache_check(state: ConversationState) -> dict:
    cache = SemanticCache(get_redis())
    answer = await cache.lookup(state["user_utterance"])
    if answer is not None:
        return {"cache_hit": True, "cache_answer": answer, "final_response_text": answer}
    return {"cache_hit": False, "cache_answer": None}
