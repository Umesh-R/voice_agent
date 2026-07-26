"""Drives the booking conversation: lists doctors, checks availability,
and creates/cancels/reschedules appointments via bound tools. Loops with
tool_executor until the model responds without a tool call, at which point
response_finalizer takes over. Never reads/writes the semantic cache --
booking answers are user- and date-specific.
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage, ToolMessage

from app.agent.llm import get_booking_llm
from app.agent.prompts.system_prompt import BOOKING_SYSTEM_PROMPT
from app.agent.state import ConversationState

_SYSTEM_MESSAGE = SystemMessage(
    content=[
        {
            "type": "text",
            "text": BOOKING_SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }
    ]
)

# Tool calls that end a booking flow -- once one of these has just run,
# the *next* separate user turn should be free to route to faq again
# instead of being pinned to the booking branch.
_TERMINAL_TOOLS = {"create_appointment", "cancel_appointment", "reschedule_appointment"}


async def booking_agent(state: ConversationState) -> dict:
    llm = get_booking_llm()
    history = state.get("messages", [])  # includes this turn's HumanMessage + any tool results
    resp = await llm.ainvoke([_SYSTEM_MESSAGE, *history])

    update: dict = {"messages": [resp]}
    if not resp.tool_calls:
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        update["final_response_text"] = text

        last = history[-1] if history else None
        just_completed = isinstance(last, ToolMessage) and last.name in _TERMINAL_TOOLS
        # Clear booking_context once a terminal action just completed; otherwise
        # keep it marked in-progress (e.g. model is asking a clarifying question)
        # so intent_router keeps routing the next turn back to this branch.
        update["booking_context"] = {} if just_completed else {"in_progress": True}

    return update
