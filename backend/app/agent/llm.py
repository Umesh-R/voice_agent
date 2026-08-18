from functools import lru_cache
from typing import Any

from langchain_anthropic import ChatAnthropic

from app.agent.tools.booking_tools import BOOKING_TOOLS
from app.config import settings


def message_text(message: Any) -> str:
    """Flatten an LLM message's content to plain text.

    Anthropic messages carry either a plain string or a list of content
    blocks; streamed responses are ALWAYS block lists, and tool-calling
    turns mix text blocks with tool_use blocks. `str()` on that list
    yields a Python repr, which is how raw `[{'text': ..., 'type':
    'text'}]` ends up rendered to a user -- so every path that needs
    display text must go through here.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") in (None, "text", "text_delta")
        )
    return str(content)


@lru_cache
def get_llm() -> ChatAnthropic:
    """Plain Claude Haiku 4.5 client, used for routing and FAQ answers."""
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=1024,
        temperature=0.3,
    )


@lru_cache
def get_classifier_llm() -> ChatAnthropic:
    """Client for the one-word label calls (intent routing, booking
    interrupt, exit confirmation).

    Kept separate from get_llm() so routing settings and answer-generation
    settings can't drift into each other: a classifier wants temperature 0
    for a stable label, and the 1024-token ceiling that a real answer needs
    is pure headroom for a single word.
    """
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=8,
        temperature=0,
    )


@lru_cache
def get_booking_llm():
    """Claude Haiku 4.5 with booking tools bound, used by booking_agent."""
    return get_llm().bind_tools(BOOKING_TOOLS)
