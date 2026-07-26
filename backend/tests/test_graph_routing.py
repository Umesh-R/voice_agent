from types import SimpleNamespace

import pytest

from app.agent.graph import (
    _route_after_booking_agent,
    _route_after_cache_check,
    _route_after_intent,
)
from app.agent.nodes.intent_router import intent_router


async def test_keyword_routes_to_booking():
    state = {"user_utterance": "I'd like to book an appointment with a dermatologist"}
    result = await intent_router(state)
    assert result["route"] == "booking"
    assert result["messages"][0].content == state["user_utterance"]


async def test_in_progress_booking_short_circuits_to_booking():
    state = {
        "user_utterance": "2pm works for me",
        "booking_context": {"in_progress": True},
    }
    result = await intent_router(state)
    assert result["route"] == "booking"


async def test_ambiguous_utterance_falls_back_to_llm(monkeypatch):
    state = {"user_utterance": "tell me about your company"}

    class FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content="faq")

    import app.agent.llm as llm_module

    monkeypatch.setattr(llm_module, "get_llm", lambda: FakeLLM())

    result = await intent_router(state)
    assert result["route"] == "faq"


@pytest.mark.parametrize(
    "route,expected",
    [("booking", "booking_agent"), ("clarify", "faq_answer"), ("faq", "semantic_cache_check")],
)
def test_route_after_intent(route, expected):
    assert _route_after_intent({"route": route}) == expected


@pytest.mark.parametrize(
    "cache_hit,expected", [(True, "response_finalizer"), (False, "faq_answer")]
)
def test_route_after_cache_check(cache_hit, expected):
    assert _route_after_cache_check({"cache_hit": cache_hit}) == expected


def test_route_after_booking_agent_with_tool_calls():
    msg = SimpleNamespace(tool_calls=[{"name": "list_doctors", "args": {}}])
    assert _route_after_booking_agent({"messages": [msg]}) == "tool_executor"


def test_route_after_booking_agent_without_tool_calls():
    msg = SimpleNamespace(tool_calls=[])
    assert _route_after_booking_agent({"messages": [msg]}) == "response_finalizer"
