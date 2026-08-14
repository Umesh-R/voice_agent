"""Executes tool calls emitted by booking_agent. Thin wrapper around
LangGraph's prebuilt ToolNode -- kept as its own module so graph.py's
node list matches the plan 1:1.

Tool failures become error ToolMessages instead of aborting the turn:
the booking LLM apologizes/retries gracefully, while the per-session
tool-error streak (tracked in ws_handler, evaluated by the turn gate)
escalates repeated failures to a human handoff."""

from langgraph.prebuilt import ToolNode

from app.agent.tools.booking_tools import BOOKING_TOOLS


def _handle_tool_error(exc: Exception) -> str:
    return (
        f"Tool error: {exc}. Apologize briefly, then either try a "
        "different approach or ask the patient how they'd like to proceed."
    )


tool_executor = ToolNode(BOOKING_TOOLS, handle_tool_errors=_handle_tool_error)
