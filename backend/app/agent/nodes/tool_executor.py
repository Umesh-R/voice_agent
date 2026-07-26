"""Executes tool calls emitted by booking_agent. Thin wrapper around
LangGraph's prebuilt ToolNode -- kept as its own module so graph.py's
node list matches the plan 1:1."""

from langgraph.prebuilt import ToolNode

from app.agent.tools.booking_tools import BOOKING_TOOLS

tool_executor = ToolNode(BOOKING_TOOLS)
