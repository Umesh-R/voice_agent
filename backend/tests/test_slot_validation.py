"""Phase 4: slot validation at the tool boundary.

Covers the dateparser-based resolver (deterministic via relative_base),
the BookingSlots validators (deterministic via validation context), and
the tool boundary end-to-end: invalid or unavailable slots must never
produce a create/reschedule API call."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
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
from app.config import settings
from app.models.slots import BookingSlots, speakable_errors
from app.services.booking_client import BookingClient
from app.services.slot_parser import (
    AmbiguousDate,
    parse_when,
    resolve_timezone,
    to_utc_iso,
)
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


# ------------------------------------------------- bare day of month
# dateparser resolves these silently and wrongly: days 1-12 are read as
# *month* numbers with the day carried over from RELATIVE_BASE, so "the
# 5th" on 2026-08-14 became 2027-05-14. Days 13-31 survived only because
# they aren't valid months, and a day already past this month resolved
# into the past rather than rolling forward. _rewrite_bare_day owns this
# now; these cases are the reason it exists.


@pytest.mark.parametrize(
    "today,expression,expected",
    [
        # the nine-months-out bug: 1-12 read as months
        ((2026, 8, 14), "5th", (2026, 9, 5)),
        ((2026, 8, 14), "the 2nd", (2026, 9, 2)),
        ((2026, 8, 14), "the 5th at 11am", (2026, 9, 5)),
        # still ahead this month -> this month
        ((2026, 8, 14), "26th", (2026, 8, 26)),
        ((2026, 8, 14), "26th at 11 am", (2026, 8, 26)),
        ((2026, 8, 14), "31st", (2026, 8, 31)),
        ((2026, 8, 14), "14th", (2026, 8, 14)),
        # already past this month -> next month, not backwards
        ((2026, 8, 28), "26th", (2026, 9, 26)),
        ((2026, 8, 28), "5th", (2026, 9, 5)),
        # short months are skipped, and year boundaries hold
        ((2026, 1, 30), "31st", (2026, 1, 31)),
        ((2026, 12, 20), "26th", (2026, 12, 26)),
    ],
)
def test_bare_day_resolves_to_next_occurrence(today, expression, expected):
    base = datetime(*today, 11, 0)
    parsed = parse_when(expression, "Asia/Kolkata", relative_base=base)
    assert parsed is not None
    assert (parsed.year, parsed.month, parsed.day) == expected


def test_bare_day_carries_its_time_through():
    parsed = parse_when("26th at 11 am", "Asia/Kolkata", relative_base=datetime(2026, 8, 14, 9, 0))
    assert (parsed.month, parsed.day, parsed.hour, parsed.minute) == (8, 26, 11, 0)


@pytest.mark.parametrize(
    "today,expression",
    [
        ((2026, 9, 14), "31st"),  # next 31st is 31 October -- 47 days out
        ((2026, 2, 1), "30th"),  # February has no 30th
    ],
)
def test_bare_day_beyond_the_window_asks_rather_than_guesses(today, expression):
    """Silently picking a month here is how a patient ends up booked two
    months from the day they said."""
    with pytest.raises(AmbiguousDate):
        parse_when(expression, "Asia/Kolkata", relative_base=datetime(*today, 11, 0))


@pytest.mark.parametrize(
    "expression,expected",
    [
        # times, not days of month
        ("11 am", (2026, 8, 8, 11)),
        ("2 pm", (2026, 8, 8, 14)),
        ("11:00", (2026, 8, 8, 11)),
        # a month is named -- dateparser's job, untouched by the rewrite
        ("26 august", (2026, 8, 26, 0)),
        ("26th August at 11 am", (2026, 8, 26, 11)),
        ("11 am 26th aug", (2026, 8, 26, 11)),
        ("2026-08-26T11:00:00", (2026, 8, 26, 11)),
    ],
)
def test_bare_day_rewrite_leaves_everything_else_alone(expression, expected):
    parsed = parse_when(expression, "Asia/Kolkata", relative_base=BASE)
    assert parsed is not None
    assert (parsed.year, parsed.month, parsed.day, parsed.hour) == expected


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


async def test_booking_agent_tells_the_model_todays_date(monkeypatch):
    """The model has no notion of "now"; left to guess it reaches for its
    training cutoff. It must not compute dates either way, but it needs an
    anchor to sanity-check one -- and that anchor has to sit *after* the
    cached system prompt, since it changes daily."""
    from langchain_core.messages import HumanMessage, SystemMessage

    import app.agent.nodes.booking_agent as ba

    sent: list = []

    class FakeLLM:
        async def ainvoke(self, messages):
            sent.extend(messages)
            return AIMessage(content="ok")

    monkeypatch.setattr(ba, "get_booking_llm", lambda: FakeLLM())
    await ba.booking_agent(
        {
            "messages": [HumanMessage(content="book me in")],
            "modality": "text",
            "patient_id": "pat-1",
            "user_timezone": "Asia/Kolkata",
        }
    )

    # the cached prompt is still first and byte-identical
    assert sent[0] is ba._SYSTEM_MESSAGES["text"]
    today = datetime.now(ZoneInfo("Asia/Kolkata"))
    assert today.strftime("%d %B %Y") in sent[1].content
    assert str(settings.booking_max_horizon_days) in sent[1].content
    # per-turn context only, and only before the conversation itself
    assert all(isinstance(m, SystemMessage) for m in sent[:3])
    assert sent[3].content == "book me in"


def test_no_booking_tool_advertises_a_computed_date_format():
    """The resolver still *accepts* ISO, but no tool may offer it as an
    argument format. get_availability used to say "or as YYYY-MM-DD -- do
    not compute calendar dates yourself" in the same breath; the model
    took the offer, and having decided to emit a date it had to invent a
    year. It picked 2025 in a 2026 conversation."""
    offenders = []
    for tool in bt.BOOKING_TOOLS:
        doc = (tool.description or "").lower()
        for banned in ("yyyy-mm-dd", "iso "):
            if banned in doc:
                offenders.append(f"{tool.name}: {banned!r}")
    assert not offenders, f"tool docstrings invite date arithmetic: {offenders}"


async def test_past_date_names_the_date_and_not_the_time(booking_env):
    """The regression that started all this: a date resolved a year into
    the past returned the same "too soon or already past" sentence as a
    slot ten minutes out, so the agent kept re-offering *times* on a dead
    date instead of asking which day the patient meant."""
    stale = date.today().replace(year=date.today().year - 1)
    result = await _run_tool("create_appointment", _create_args(iso_local(stale, 11)))

    assert result["validation_error"] == "invalid_slot"
    assert "already passed" in result["message"]
    assert "ask the patient which date" in result["message"]
    # the lead-time wording must NOT appear -- that is what misled the model
    assert "in advance" not in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_beyond_the_booking_horizon_is_rejected(booking_env):
    far = date.today() + timedelta(days=settings.booking_max_horizon_days + 7)
    result = await _run_tool("create_appointment", _create_args(iso_local(far, 11)))

    assert result["validation_error"] == "invalid_slot"
    assert "which month" in result["message"]
    assert mock._call_counts.get("create", 0) == 0


async def test_availability_refuses_a_past_date_without_calling_the_api(booking_env):
    """get_availability used to validate nothing, so the stub confirmed a
    year-old date had six open slots -- telling the agent its invented
    date was fine, one turn before any booking was attempted."""
    stale = date.today().replace(year=date.today().year - 1)
    before = mock._call_counts.get("availability", 0)
    result = await _run_tool(
        "get_availability", {"doctor_id": "doc-1", "date": stale.isoformat()}
    )

    assert result["validation_error"] == "invalid_slot"
    assert "already passed" in result["message"]
    assert mock._call_counts.get("availability", 0) == before


async def test_availability_asks_for_the_month_when_the_day_is_ambiguous(booking_env):
    # "the 31st" in a month whose successor is short: the next real 31st
    # lands outside the booking window, so there is nothing safe to guess.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            bt, "parse_when", lambda *a, **k: (_ for _ in ()).throw(AmbiguousDate("31st"))
        )
        result = await _run_tool("get_availability", {"doctor_id": "doc-1", "date": "31st"})
    assert result["validation_error"] == "ambiguous_month"
    assert "ask them for the month" in result["message"]


async def test_get_availability_accepts_natural_language_date(booking_env):
    date_words = f"{MONDAY.day} {MONDAY.strftime('%B')} {MONDAY.year}"
    result = await _run_tool(
        "get_availability", {"doctor_id": "doc-1", "date": date_words}
    )
    # The tool echoes the date it resolved alongside the slots, so the
    # model sees what the system understood rather than its own input.
    assert result["date"] == MONDAY.isoformat()
    assert all(s["date"] == MONDAY.isoformat() for s in result["slots"])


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
