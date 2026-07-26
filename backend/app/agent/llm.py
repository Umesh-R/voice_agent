from functools import lru_cache

from langchain_anthropic import ChatAnthropic

from app.agent.tools.booking_tools import BOOKING_TOOLS
from app.config import settings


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
def get_booking_llm():
    """Claude Haiku 4.5 with booking tools bound, used by booking_agent."""
    return get_llm().bind_tools(BOOKING_TOOLS)
