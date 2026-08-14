"""Checks the FAQ semantic cache before paying for an LLM call.
Only reachable on the faq route -- booking answers are never cached here.
Turns conditioned on user state (active/paused booking, pending
confirmation) skip the cache entirely: only the generic_faq namespace is
semantically matched."""

from __future__ import annotations

from app.agent.state import ConversationState
from app.observability import observe_cache_lookup, record_cache_hit
from app.services.redis_client import get_redis
from app.services.semantic_cache import SemanticCache, cache_eligible


async def semantic_cache_check(state: ConversationState) -> dict:
    if not cache_eligible(dict(state)):
        return {"cache_hit": False, "cache_answer": None}
    cache = SemanticCache(get_redis())
    answer = await cache.lookup(state["user_utterance"])
    observe_cache_lookup("semantic", hit=answer is not None)
    if answer is not None:
        record_cache_hit("semantic")
        return {"cache_hit": True, "cache_answer": answer, "final_response_text": answer}
    return {"cache_hit": False, "cache_answer": None}
