"""Phase 9: the confirmation-safety rules and the audit trail.

The pipeline-level behaviour ("yes" during playback books nothing) lives
in test_voice_pipeline.py; these pin the rules themselves and prove every
state-changing call leaves a reconstructable record."""

from __future__ import annotations

import json

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

import app.agent.tools.booking_tools as bt
from app.agent.nodes.confirmation import confirmation_resolve
from app.agent.nodes.tool_executor import tool_executor
from app.agent.state import ConversationState
from app.audio.confirmation_safety import (
    ACCEPT,
    REPROMPT_CONFIDENCE,
    REPROMPT_PLAYBACK,
    PlaybackRecord,
    evaluate_confirmation,
    is_confirmation_shaped,
)
from app.config import settings
from app.services.audit_log import AuditLog
from app.services.booking_client import BookingClient
from tests.dates import MONDAY, iso_utc, spoken
from tests.fixtures import mock_booking_api as mock

SLOT_ISO_UTC = iso_utc(MONDAY, 9)


# ------------------------------------------------------------- the rules


@pytest.mark.parametrize(
    "text,shaped",
    [
        ("yes", True), ("Yeah, okay", True), ("go ahead", True), ("confirm", True),
        ("yes please", True),
        ("no", False), ("actually make it tuesday", False), ("what time again?", False),
    ],
)
def test_is_confirmation_shaped(text, shaped):
    assert is_confirmation_shaped(text) is shaped


def test_confirmation_before_playback_completes_is_refused():
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1000.0,
        confidence=0.9,
        playback=PlaybackRecord(turn_id="p1", started_at=999.0),  # never completed
    )
    assert verdict.action == REPROMPT_PLAYBACK


def test_confirmation_that_began_before_playback_finished_is_refused():
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1000.0,
        confidence=0.9,
        playback=PlaybackRecord(turn_id="p1", started_at=995.0, completed_at=1001.0),
    )
    assert verdict.action == REPROMPT_PLAYBACK
    assert "before playback completed" in verdict.reason


def test_missing_playback_record_is_refused():
    verdict = evaluate_confirmation(
        utterance="yes", utterance_started_at=1000.0, confidence=0.9, playback=None
    )
    assert verdict.action == REPROMPT_PLAYBACK


def test_low_confidence_confirmation_is_refused():
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1002.0,
        confidence=settings.confirmation_confidence_floor - 0.1,
        playback=PlaybackRecord(turn_id="p1", completed_at=1000.0),
    )
    assert verdict.action == REPROMPT_CONFIDENCE


def test_clean_confirmation_is_accepted():
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1002.0,
        confidence=0.9,
        playback=PlaybackRecord(turn_id="p1", completed_at=1000.0),
    )
    assert verdict.action == ACCEPT


def test_text_modality_confirmation_has_no_playback_requirement():
    """confidence=None is the text path: typed input is trusted, and the
    playback rule only applies where audio exists."""
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1002.0,
        confidence=None,
        playback=PlaybackRecord(turn_id="p1", completed_at=1000.0),
    )
    assert verdict.action == ACCEPT


def test_confirmation_floor_is_config_driven(monkeypatch):
    monkeypatch.setattr(settings, "confirmation_confidence_floor", 0.95)
    verdict = evaluate_confirmation(
        utterance="yes",
        utterance_started_at=1002.0,
        confidence=0.9,
        playback=PlaybackRecord(turn_id="p1", completed_at=1000.0),
    )
    assert verdict.action == REPROMPT_CONFIDENCE


# ------------------------------------------------------------- audit trail


@pytest.fixture
async def booking_env(monkeypatch):
    mock.reset()
    transport = httpx.ASGITransport(app=mock.app)
    client = BookingClient(base_url="http://mock", api_key="test-key", transport=transport)
    redis = FakeAsyncRedis()
    monkeypatch.setattr(bt, "_client", client)
    monkeypatch.setattr(bt, "get_redis", lambda: redis)
    yield redis
    await client.aclose()


def _tool_graph():
    graph = StateGraph(ConversationState)
    graph.add_node("tools", tool_executor)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile()


_TOOL_GRAPH = _tool_graph()

CONFIRMATION_AUDIT = {
    "thread_id": "th-audit",
    "turn_id": "turn-9",
    "modality": "voice",
    "raw_transcript": "yeah that's right",
    "stt_confidence": 0.82,
    "proposal": {"kind": "create", "args": {"doctor_id": "doc-1"}},
    "prompt_text": "I have you down for Monday at nine with Dr. Rao -- yes or no?",
    "prompt_playback_completed_at": 1000.0,
    "utterance_started_at": 1002.5,
}


async def _book(state_extra: dict) -> dict:
    state = {
        "session_id": "th-audit",
        "patient_id": "pat-1",
        "turn_id": "turn-9",
        "modality": "voice",
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_appointment",
                        "args": {
                            "doctor_id": "doc-1",
                            "when": spoken(MONDAY),
                            "patient_id": "pat-1",
                        },
                        "id": "tc-1",
                        "type": "tool_call",
                    }
                ],
            )
        ],
        **state_extra,
    }
    out = await _TOOL_GRAPH.ainvoke(state)
    return json.loads(out["messages"][-1].content)


async def test_booking_writes_a_complete_audit_record(booking_env):
    appt = await _book({"confirmation_audit": CONFIRMATION_AUDIT})
    assert appt["status"] == "confirmed"

    (record,) = await AuditLog(booking_env).fetch()
    # everything an operator needs to reconstruct the decision
    for key in (
        "thread_id", "turn_id", "modality", "raw_transcript", "stt_confidence",
        "proposal", "prompt_text", "prompt_playback_completed_at",
        "utterance_started_at", "idempotency_key", "api_response", "ts",
    ):
        assert key in record, f"audit record missing {key}"
    assert record["raw_transcript"] == "yeah that's right"
    assert record["api_response"]["id"] == appt["id"]
    assert record["idempotent_replay"] is False


async def test_duplicate_confirmation_books_once_and_audits_the_replay(booking_env):
    """Idempotency holds and the log explains why there is no second booking."""
    first = await _book({"confirmation_audit": CONFIRMATION_AUDIT})
    second = await _book({"confirmation_audit": CONFIRMATION_AUDIT})

    assert first["id"] == second["id"]
    assert mock._call_counts["create"] == 1

    records = await AuditLog(booking_env).fetch()
    assert len(records) == 2
    assert [r["idempotent_replay"] for r in records] == [True, False]  # newest first


async def test_audit_survives_a_missing_decision_half(booking_env):
    """A booking with no confirmation context still records who/what/when
    -- a partial record beats no record."""
    await _book({})
    (record,) = await AuditLog(booking_env).fetch()
    assert record["thread_id"] == "th-audit"
    assert record["turn_id"] == "turn-9"
    assert record["idempotency_key"]
    assert record["api_response"]["status"] == "confirmed"


async def test_audit_fetch_filters_by_thread(booking_env):
    log = AuditLog(booking_env)
    await log.append({"thread_id": "a", "api_response": {}})
    await log.append({"thread_id": "b", "api_response": {}})
    assert [r["thread_id"] for r in await log.fetch(thread_id="a")] == ["a"]


async def test_confirmation_node_records_the_decision_half():
    pending = {
        "kind": "create",
        "tool_name": "create_appointment",
        "args": {"doctor_id": "doc-1", "when": SLOT_ISO_UTC},
        "readback": "Book Dr. Rao on Monday at nine -- yes or no?",
        "attempts": 0,
        "reject_key": "create|doc-1|x",
        "appointment_date": None,
    }
    result = await confirmation_resolve(
        {
            "session_id": "th-1",
            "turn_id": "turn-1",
            "modality": "voice",
            "input_confidence": 0.83,
            "user_utterance": "yes please",
            "pending_action": pending,
            "prompt_playback": {"completed_at": 1000.0, "utterance_started_at": 1002.0},
            "booking_context": {"in_progress": True, "awaiting_confirmation": True},
            "messages": [],
        }
    )
    audit = result["confirmation_audit"]
    assert audit["raw_transcript"] == "yes please"
    assert audit["stt_confidence"] == 0.83
    assert audit["prompt_text"] == pending["readback"]
    assert audit["prompt_playback_completed_at"] == 1000.0
    assert audit["utterance_started_at"] == 1002.0
    assert audit["proposal"]["args"]["when"] == SLOT_ISO_UTC
