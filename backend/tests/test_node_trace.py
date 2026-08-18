"""Node-level instrumentation: the state-delta summarizer and the
wrapper that graph.py applies to every node at registration.

The delta tests matter more than they look: `summarize_update` runs in
the `finally` of every node execution, on state that contains LangChain
message objects, and its output goes straight into Redis as JSON. It must
never raise, and it must never carry message content.
"""

from __future__ import annotations

import json
import uuid
from collections import deque

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_graph
from app.observability import turn_collection
from app.observability.node_trace import observed_node
from app.observability.state_delta import summarize_update
from app.observability.turn_context import _MAX_NODES, record_node


class RecordingLLM:
    def __init__(self, responses):
        self.responses = deque(responses)

    async def ainvoke(self, messages):
        return self.responses.popleft()


# ------------------------------------------------------- state deltas


def test_messages_are_summarized_never_dumped():
    secret = "the patient's full medical history, at length"
    delta = summarize_update(
        {"messages": [HumanMessage(content=secret), AIMessage(content="ok")]}
    )
    blob = json.dumps(delta)
    assert secret not in blob
    assert delta["messages"]["appended"] == 2
    assert delta["messages"]["items"][0] == {"type": "human", "chars": len(secret)}


def test_message_tool_calls_are_named():
    message = AIMessage(
        content="",
        tool_calls=[{"name": "get_availability", "args": {}, "id": "t1"}],
    )
    delta = summarize_update({"messages": [message]})
    assert delta["messages"]["items"][0]["tools"] == ["get_availability"]


def test_streamed_block_content_is_counted_not_stored():
    """Anthropic returns a list of content blocks, not a string."""
    message = AIMessage(content=[{"type": "text", "text": "hello"}, {"type": "text", "text": "!"}])
    delta = summarize_update({"messages": [message]})
    assert delta["messages"]["items"][0]["chars"] == 6


def test_long_strings_are_truncated():
    delta = summarize_update({"final_response_text": "x" * 5000})
    assert len(delta["final_response_text"]) < 300
    assert delta["final_response_text"].endswith("…")


def test_scalars_and_nested_dicts_survive():
    delta = summarize_update(
        {
            "route": "booking",
            "cache_hit": False,
            "consecutive_low_confidence": 2,
            "booking_context": {"in_progress": True},
            "pending_action": {"kind": "create", "args": {"doctor_id": "doc-1"}},
            "rejected_slots": ["a", "b"],
        }
    )
    assert delta["route"] == "booking"
    assert delta["cache_hit"] is False
    assert delta["booking_context"] == {"in_progress": True}
    assert delta["pending_action"]["args"] == {"doctor_id": "doc-1"}
    assert delta["rejected_slots"] == ["a", "b"]


def test_unknown_objects_degrade_to_a_type_name():
    class Weird:
        pass

    assert summarize_update({"thing": Weird()})["thing"] == "Weird"


def test_output_is_json_safe_without_a_default_hook():
    """No `default=str` fallback: if this needs one, the store's records
    are carrying objects they shouldn't."""
    delta = summarize_update(
        {
            "messages": [ToolMessage(content="result", tool_call_id="t1")],
            "pending_action": {"nested": {"deep": {"deeper": {"deepest": object()}}}},
        }
    )
    json.dumps(delta)  # must not raise


@pytest.mark.parametrize("update", [None, "not a dict", 42, ["a"]])
def test_non_dict_updates_summarize_to_empty(update):
    assert summarize_update(update) == {}


def test_record_node_is_capped():
    with turn_collection("s", 0) as collector:
        for i in range(_MAX_NODES + 20):
            record_node(f"n{i}", float(i), 1.0, {})
    assert len(collector.nodes) == _MAX_NODES


def test_record_node_no_ops_without_a_collector():
    record_node("orphan", 0.0, 1.0, {})  # must not raise


# ------------------------------------------------------- the wrapper


async def test_wrapper_records_a_node_that_raises():
    async def boom(state):
        raise RuntimeError("nope")

    with turn_collection("s", 0) as collector:
        with pytest.raises(RuntimeError):
            await observed_node("boom", boom)(({}))

    assert [n["name"] for n in collector.nodes] == ["boom"]
    assert collector.nodes[0]["delta"] == {}


async def test_wrapper_handles_a_runnable_and_forwards_config():
    """tool_executor is a ToolNode instance, not a function -- and
    dropping `config` would sever config/callback propagation into the
    tools."""
    seen = {}

    class FakeRunnable:
        async def ainvoke(self, state, config=None):
            seen["config"] = config
            return {"route": "booking"}

    with turn_collection("s", 0) as collector:
        result = await observed_node("tool_executor", FakeRunnable())({}, {"tag": "cfg"})

    assert result == {"route": "booking"}
    assert seen["config"] == {"tag": "cfg"}
    assert collector.nodes[0]["delta"]["route"] == "booking"


# -------------------------------------------------- through the graph


def _graph():
    return build_graph().compile(checkpointer=MemorySaver())


def _turn(utterance: str) -> dict:
    return {
        "session_id": "sess-n",
        "user_utterance": utterance,
        "modality": "text",
        "turn_id": str(uuid.uuid4()),
    }


async def test_greeting_turn_records_its_node_path():
    with turn_collection("sess-n", 0) as collector:
        await _graph().ainvoke(_turn("hello"), config={"configurable": {"thread_id": "t-g"}})

    assert [n["name"] for n in collector.nodes] == [
        "confidence_gate",
        "intent_router",
        "response_finalizer",
    ]
    assert collector.response_text  # the canned greeting


async def test_node_timings_are_ordered_and_bounded():
    with turn_collection("sess-n", 0) as collector:
        await _graph().ainvoke(_turn("hello"), config={"configurable": {"thread_id": "t-o"}})

    offsets = [n["at_ms"] for n in collector.nodes]
    assert offsets == sorted(offsets)
    assert all(n["ms"] >= 0 for n in collector.nodes)


async def test_route_lands_in_the_intent_router_delta(monkeypatch):
    llm = RecordingLLM([AIMessage(content="Which doctor would you like?")])
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)

    with turn_collection("sess-n", 0) as collector:
        await _graph().ainvoke(
            _turn("book an appointment"), config={"configurable": {"thread_id": "t-b"}}
        )

    names = [n["name"] for n in collector.nodes]
    assert names == ["confidence_gate", "intent_router", "booking_agent", "response_finalizer"]
    router = next(n for n in collector.nodes if n["name"] == "intent_router")
    assert router["delta"]["route"] == "booking"
