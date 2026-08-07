from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agent.checkpointer import get_checkpointer
from app.agent.nodes.booking_agent import booking_agent
from app.agent.nodes.faq_answer import faq_answer
from app.agent.nodes.intent_router import intent_router
from app.agent.nodes.response_finalizer import response_finalizer
from app.agent.nodes.semantic_cache_check import semantic_cache_check
from app.agent.nodes.tool_executor import tool_executor
from app.agent.state import ConversationState


def _route_after_intent(state: ConversationState) -> str:
    route = state.get("route")
    if route == "booking":
        return "booking_agent"
    if route == "clarify":
        return "faq_answer"
    if route == "finalize":
        # intent_router already produced a canned control response (e.g. the
        # exit-booking confirmation question) -- nothing left to generate.
        return "response_finalizer"
    return "semantic_cache_check"


def _route_after_cache_check(state: ConversationState) -> str:
    return "response_finalizer" if state.get("cache_hit") else "faq_answer"


def _route_after_booking_agent(state: ConversationState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tool_executor"
    return "response_finalizer"


def build_graph() -> StateGraph:
    graph = StateGraph(ConversationState)

    graph.add_node("intent_router", intent_router)
    graph.add_node("semantic_cache_check", semantic_cache_check)
    graph.add_node("faq_answer", faq_answer)
    graph.add_node("booking_agent", booking_agent)
    graph.add_node("tool_executor", tool_executor)
    graph.add_node("response_finalizer", response_finalizer)

    graph.add_edge(START, "intent_router")
    graph.add_conditional_edges(
        "intent_router",
        _route_after_intent,
        ["semantic_cache_check", "faq_answer", "booking_agent", "response_finalizer"],
    )
    graph.add_conditional_edges(
        "semantic_cache_check",
        _route_after_cache_check,
        ["response_finalizer", "faq_answer"],
    )
    graph.add_edge("faq_answer", "response_finalizer")
    graph.add_conditional_edges(
        "booking_agent",
        _route_after_booking_agent,
        ["tool_executor", "response_finalizer"],
    )
    graph.add_edge("tool_executor", "booking_agent")
    graph.add_edge("response_finalizer", END)

    return graph


_compiled = None


def get_compiled_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph().compile(checkpointer=get_checkpointer())
    return _compiled
