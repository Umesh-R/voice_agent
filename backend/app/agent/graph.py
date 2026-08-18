from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agent.checkpointer import get_checkpointer
from app.agent.nodes.booking_agent import _TERMINAL_TOOLS, booking_agent
from app.agent.nodes.confidence_gate import confidence_gate
from app.agent.nodes.confirmation import confirmation_prepare, confirmation_resolve
# Human handoff is disabled for now -- the node, its Redis log, and the
# /internal/handoffs endpoint are left in the tree but unwired. To restore,
# uncomment every block marked "handoff (disabled)" across graph.py,
# nodes/confidence_gate.py, main.py, session_ws.py, ws_handler.py and
# frontend/src/main.js.
# from app.agent.nodes.handoff import handoff
from app.agent.nodes.faq_answer import faq_answer
from app.agent.nodes.intent_router import intent_router
from app.agent.nodes.response_finalizer import response_finalizer
from app.agent.nodes.semantic_cache_check import semantic_cache_check
from app.agent.nodes.tool_executor import tool_executor
from app.agent.state import ConversationState
from app.observability import observed_node, record_route


def _route_after_gate(state: ConversationState) -> str:
    # Gated turns never reach intent_router or any LLM: re-prompts carry
    # their canned final_response_text.
    gate = state.get("stt_gate")
    # handoff (disabled):
    # if gate == "handoff":
    #     return "handoff"
    if gate == "reprompt":
        return "response_finalizer"
    return "intent_router"


def _route_after_intent(state: ConversationState) -> str:
    route = state.get("route")
    record_route(route or "unknown")
    if route == "booking":
        return "booking_agent"
    if route == "confirm":
        # a terminal action is awaiting the user's answer -- resolved
        # structurally, never by the booking LLM
        return "confirmation_resolve"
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
    tool_calls = getattr(last, "tool_calls", None)
    if tool_calls:
        # Terminal (state-changing) tool calls never reach the executor
        # directly -- the confirmation nodes are the only path to them.
        if any(tc["name"] in _TERMINAL_TOOLS for tc in tool_calls):
            return "confirmation_prepare"
        return "tool_executor"
    return "response_finalizer"


def _route_after_prepare(state: ConversationState) -> str:
    # "asked" -> readback question goes out; "invalid" -> the error
    # ToolMessage loops back to the booking LLM for a follow-up question.
    if state.get("confirm_outcome") == "asked":
        return "response_finalizer"
    return "booking_agent"


def _route_after_resolve(state: ConversationState) -> str:
    outcome = state.get("confirm_outcome")
    if outcome == "confirmed":
        return "tool_executor"
    if outcome == "rejected":
        return "booking_agent"
    return "response_finalizer"  # reprompt / abandoned


def build_graph() -> StateGraph:
    graph = StateGraph(ConversationState)

    # Every node is wrapped so its duration and returned state delta land
    # in the turn's collector (app/observability/node_trace.py). The name
    # passed to observed_node is the same literal as the registered node
    # name on purpose -- the trace viewer's node timeline is only useful
    # if those two can never drift.
    graph.add_node("confidence_gate", observed_node("confidence_gate", confidence_gate))
    # graph.add_node("handoff", observed_node("handoff", handoff))  # handoff (disabled)
    graph.add_node("intent_router", observed_node("intent_router", intent_router))
    graph.add_node(
        "semantic_cache_check", observed_node("semantic_cache_check", semantic_cache_check)
    )
    graph.add_node("faq_answer", observed_node("faq_answer", faq_answer))
    graph.add_node("booking_agent", observed_node("booking_agent", booking_agent))
    graph.add_node(
        "confirmation_prepare", observed_node("confirmation_prepare", confirmation_prepare)
    )
    graph.add_node(
        "confirmation_resolve", observed_node("confirmation_resolve", confirmation_resolve)
    )
    graph.add_node("tool_executor", observed_node("tool_executor", tool_executor))
    graph.add_node("response_finalizer", observed_node("response_finalizer", response_finalizer))

    graph.add_edge(START, "confidence_gate")
    graph.add_conditional_edges(
        "confidence_gate",
        _route_after_gate,
        ["intent_router", "response_finalizer"],  # handoff (disabled)
    )
    # graph.add_edge("handoff", "response_finalizer")  # handoff (disabled)
    graph.add_conditional_edges(
        "intent_router",
        _route_after_intent,
        [
            "semantic_cache_check",
            "faq_answer",
            "booking_agent",
            "confirmation_resolve",
            "response_finalizer",
        ],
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
        ["confirmation_prepare", "tool_executor", "response_finalizer"],
    )
    graph.add_conditional_edges(
        "confirmation_prepare",
        _route_after_prepare,
        ["booking_agent", "response_finalizer"],
    )
    graph.add_conditional_edges(
        "confirmation_resolve",
        _route_after_resolve,
        ["tool_executor", "booking_agent", "response_finalizer"],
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
