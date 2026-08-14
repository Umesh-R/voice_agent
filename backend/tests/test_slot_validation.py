"""Phase 4: slot validation at the tool boundary.

Covers the dateparser-based resolver (deterministic via relative_base),
the BookingSlots validators (deterministic via validation context), and
the tool boundary end-to-end: invalid or unavailable slots must never
produce a create/reschedule API call."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

import app.agent.tools.booking_tools as bt
from app.agent.nodes.tool_executor import tool_executor
from app.agent.state import ConversationState
from app.models.slots import BookingSlots, speakable_errors
from app.services.booking_client import BookingClient
from app.services.slot_parser import parse_when, resolve_timezone, to_utc_iso
from tests.dates import MONDAY, SATURDAY, SUNDAY, TUESDAY, iso_local, iso_utc, spoken
from tests.fixtures import mock_booking_api as mock

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")

# Friday 2026-08-07 10:00 (naive; interpreted in the parsing zone)
BASE = datetime(2026, 8, 7, 10, 0)

# Deterministic validation context: Friday 10:00 IST
CTX = {
    "now": datetime(2026, 8, 7, 10, 0, tzinfo=IST),
    "clinic_tz": "Asia/Kolkata",
    "min_lead_minutes": 60,
    "business_hour_start": 9,
    "business_hour_end": 18,
    "open_weekdays": {0, 1, 2, 3, 4},
}


def _slots(start: datetime, duration: int = 30) -> dict:
    return {
        "patient_id": "pat-1",
        "provider_id": "doc-1",
        "start": start,
        "duration_min": duration,
    }


# ------------------------------------------------------------- parse_when


def test_parse_tomorrow_resolves_in_user_zone():
    parsed = parse_when("tomorrow at 2pm", "Asia/Kolkata", relative_base=BASE)
    assert parsed is not None
    assert (parsed.year, parsed.month, parsed.day, parsed.hour) == (2026, 8, 8, 14)
    assert parsed.utcoffset() == datetime(2026, 8, 8, tzinfo=IST).utcoffset()


def test_parse_next_thursday_is_future_thursday():
    parsed = parse_when("next thursday at 9am", "Asia/Kolkata", relative_base=BASE)
    assert parsed is not None
    assert parsed.weekday() == 3
    assert parsed.date() > BASE.date()
    assert parsed.hour == 9


def test_parse_respects_browser_timezone():
    parsed = parse_when("tomorrow at 9am", "America/New_York", relative_base=BASE)
    assert parsed is not None
    assert parsed.hour == 9
    assert parsed.utcoffset() == datetime(2026, 8, 8, tzinfo=NY).utcoffset()


def test_parse_iso_input_still_works():
    parsed = parse_when("2026-08-10T09:00:00", "Asia/Kolkata")
    assert parsed is not None
    assert to_utc_iso(parsed) == "2026-08-10T03:30:00+00:00"


def test_parse_garbage_returns_none():
    assert parse_when("blorp asdf qwert", "Asia/Kolkata", relative_base=BASE) is None


def test_unknown_timezone_falls_back_to_clinic():
    assert str(resolve_timezone("Not/AZone")) == "Asia/Kolkata"
    assert str(resolve_timezone(None)) == "Asia/Kolkata"
    parsed = parse_when("tomorrow at 2pm", "Not/AZone", relative_base=BASE)
    assert parsed is not None


# ----------------------------------------------------------- BookingSlots


def _validate(start: datetime, duration: int = 30) -> BookingSlots:
    return BookingSlots.model_validate(_slots(start, duration), context=CTX)


def test_naive_datetime_rejected():
    with pytest.raises(ValidationError, match="timezone"):
        _validate(datetime(2026, 8, 10, 10, 0))


def test_too_soon_rejected():
    with pytest.raises(ValidationError, match="in advance"):
        _validate(datetime(2026, 8, 7, 10, 30, tzinfo=IST))  # 30 min out


def test_weekend_rejected():
    with pytest.raises(ValidationError, match="closed on Saturdays"):
        _validate(datetime(2026, 8, 8, 10, 0, tzinfo=IST))


def test_before_opening_rejected():
    with pytest.raises(ValidationError, match="working hours"):
        _validate(datetime(2026, 8, 10, 8, 0, tzinfo=IST))


def test_running_past_close_rejected():
    with pytest.raises(ValidationError, match="working hours"):
        _validate(datetime(2026, 8, 10, 17, 45, tzinfo=IST))


def test_last_slot_ending_exactly_at_close_ok():
    slots = _validate(datetime(2026, 8, 10, 17, 30, tzinfo=IST))
    assert slots.duration_min == 30


def test_business_hours_checked_in_clinic_zone():
    # Monday 9am New York == 6:30pm IST -> outside clinic hours even though
    # it is mid-morning for the user
    with pytest.raises(ValidationError, match="working hours"):
        _validate(datetime(2026, 8, 10, 9, 0, tzinfo=NY))


def test_valid_slot_passes():
    slots = _validate(datetime(2026, 8, 10, 10, 0, tzinfo=IST))
    assert slots.start.tzinfo is not None


def test_speakable_errors_strips_pydantic_prefix():
    try:
        _validate(datetime(2026, 8, 8, 10, 0, tzinfo=IST))
    except ValidationError as exc:
        message = speakable_errors(exc)
    assert "Value error" not in message
    assert "closed on Saturdays" in message


# ------------------------------------------------------ tool boundary


@pytest.fixture
async def booking_env(monkeypatch):
    mock.reset()
    transport = httpx.ASGITransport(app=mock.app)
    client = BookingClient(base_url="http://mock", api_key="test-key", transport=transport)
    redis = FakeAsyncRedis()
    monkeypatch.setattr(bt, "_client", client)
    monkeypatch.setattr(bt, "get_redis", lambda: redis)
    yield client
    await client.aclose()


def _tool_graph():
    graph = StateGraph(ConversationState)
    graph.add_node("tools", tool_executor)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile()


_TOOL_GRAPH = _tool_graph()


async def _run_tool(
    name: str,
    args: dict,
    user_tz: str | None = None,
    patient_id: str | None = "pat-1",
) -> dict:
    state = {
        "session_id": "sess-1",
        "patient_id": patient_id,
        "user_timezone": user_tz,
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": "call-1", "type": "tool_call"}],
            )
        ],
    }
    out = await _TOOL_GRAPH.ainvoke(state)
    return json.loads(out["messages"][-1].content)


def _create_args(when: str) -> dict:
    return {"doctor_id": "doc-1", "when": when, "patient_id": "pat-1"}


async def test_unparseable_when_never_hits_network(booking_env):
    result = await _run_tool("create_appointment", _create_args("blorp asdf qwert"))
    assert result["validation_error"] == "unparseable_datetime"
    assert mock._call_counts.get("create", 0) == 0


async def test_weekend_rejected_locally(booking_env):
    result = await _run_tool("create_appointment", _create_args(iso_local(SATURDAY, 10)))
    assert result["validation_error"] == "invalid_slot"
    assert "closed" in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_short_lead_rejected_locally(booking_env):
    result = await _run_tool("create_appointment", _create_args("in 10 minutes"))
    assert result["validation_error"] == "invalid_slot"
    assert "in advance" in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_outside_hours_rejected_locally(booking_env):
    result = await _run_tool("create_appointment", _create_args(iso_local(MONDAY, 20)))
    assert result["validation_error"] == "invalid_slot"
    assert "working hours" in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_unavailable_slot_offers_alternatives(booking_env):
    # 12:00 is inside business hours but not one of the mock's open slots
    result = await _run_tool("create_appointment", _create_args(iso_local(MONDAY, 12)))
    assert result["validation_error"] == "slot_unavailable"
    assert "09:00" in result["available_times"]
    assert mock._call_counts.get("create", 0) == 0


async def test_natural_language_booking_transmits_utc(booking_env):
    result = await _run_tool("create_appointment", _create_args(spoken(MONDAY)))
    assert result.get("validation_error") is None
    assert result["status"] == "confirmed"
    # 09:00 IST == 03:30 UTC: resolved in user zone, stored/transmitted UTC
    assert result["slot_time"] == iso_utc(MONDAY, 9)
    assert mock._call_counts["create"] == 1


async def test_browser_timezone_changes_the_meaning_of_9am(booking_env):
    # 9 am in New York is 6:30 pm IST -- outside clinic hours. The same
    # words from a Bangalore browser book fine (previous test).
    result = await _run_tool(
        "create_appointment",
        _create_args(spoken(MONDAY)),
        user_tz="America/New_York",
    )
    assert result["validation_error"] == "invalid_slot"
    assert "working hours" in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_get_availability_accepts_natural_language_date(booking_env):
    date_words = f"{MONDAY.day} {MONDAY.strftime('%B')} {MONDAY.year}"
    result = await _run_tool(
        "get_availability", {"doctor_id": "doc-1", "date": date_words}
    )
    assert isinstance(result, list)
    assert all(s["date"] == MONDAY.isoformat() for s in result)


async def test_reschedule_validates_and_transmits_utc(booking_env):
    appt = await _run_tool("create_appointment", _create_args(spoken(MONDAY)))

    bad = await _run_tool(
        "reschedule_appointment",
        {"appointment_id": appt["id"], "when": iso_local(SUNDAY, 10)},
    )
    assert bad["validation_error"] == "invalid_slot"
    assert mock._call_counts.get("reschedule", 0) == 0

    moved = await _run_tool(
        "reschedule_appointment",
        {"appointment_id": appt["id"], "when": spoken(TUESDAY, "10 am")},
    )
    assert moved["status"] == "rescheduled"
    assert moved["slot_time"] == iso_utc(TUESDAY, 10)


async def test_reschedule_to_unavailable_time_blocked(booking_env):
    appt = await _run_tool("create_appointment", _create_args(spoken(MONDAY)))
    result = await _run_tool(
        "reschedule_appointment",
        {"appointment_id": appt["id"], "when": spoken(TUESDAY, "12 pm")},
    )
    assert result["validation_error"] == "slot_unavailable"
    assert mock._call_counts.get("reschedule", 0) == 0


# ------------------------------------------- session-supplied patient id


async def test_create_uses_session_patient_when_the_tool_omits_it(booking_env):
    """patient_id is optional on the tool precisely so an identified
    session never has to be asked for one."""
    appt = await _run_tool(
        "create_appointment",
        {"doctor_id": "doc-1", "when": spoken(MONDAY)},  # no patient_id
        patient_id="pat-7",
    )
    assert appt.get("validation_error") is None
    assert appt["patient_id"] == "pat-7"


async def test_session_patient_beats_one_the_model_supplied(booking_env):
    """The session is the authority: a model-invented id must never book
    against the wrong patient."""
    appt = await _run_tool(
        "create_appointment",
        {"doctor_id": "doc-1", "when": spoken(MONDAY), "patient_id": "made-up"},
        patient_id="pat-7",
    )
    assert appt["patient_id"] == "pat-7"


async def test_create_without_any_patient_id_is_refused(booking_env):
    """Reachable only because the argument became optional -- must fail
    speakably rather than book against an empty patient."""
    result = await _run_tool(
        "create_appointment",
        {"doctor_id": "doc-1", "when": spoken(MONDAY)},
        patient_id=None,
    )
    assert result["validation_error"] == "missing_patient_id"
    assert mock._call_counts.get("create", 0) == 0
