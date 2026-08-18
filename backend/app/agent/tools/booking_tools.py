"""LangGraph/LangChain tool definitions bound to Claude Haiku 4.5 in the
booking_agent node. Each tool is a thin pass-through to BookingClient
(app/services/booking_client.py) -- the swap surface for the real
company booking API lives there, not here.

Structural rules enforced at this boundary (never by prompt text):

- Date/time arguments arrive as the *user's words* ("next Thursday at
  2pm", "the 26th at 11 am") and are resolved locally with dateparser in
  the user's browser timezone (InjectedState), then validated with
  BookingSlots (tz-aware, minimum lead time, booking horizon, clinic
  business hours) BEFORE any network call. Validation failures return a
  speakable error payload to the model instead of raising, so the agent
  can ask the right follow-up without a backend round trip. Wire format is
  always UTC ISO.

  **No docstring here may offer ISO or YYYY-MM-DD as an argument format.**
  The resolver still accepts both, but advertising them invites the model
  to do calendar arithmetic -- which it did, booking against 2025-08-25
  when the year was 2026, then retrying times on a dead date while the
  read-only availability tool confirmed the date was fine. A structural
  test pins this.

- Availability is checked against the API before booking/rescheduling,
  inside the idempotency guard's critical section -- so a checkpoint
  replay of an already-completed booking returns the stored result
  rather than re-checking a slot we ourselves now occupy.

- State-changing tools (create/cancel/reschedule) run inside the
  IdempotencyGuard with a key derived from the operation's semantic
  content (canonical UTC time, never the raw phrasing and never a random
  UUID), so retries and LangGraph checkpoint replays call the booking
  API exactly once.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import ValidationError

from app.config import settings
from app.models.slots import BookingSlots, check_booking_window, speakable_errors
from app.observability import observe_funnel_stage, traced_tool
from app.services.audit_log import AuditLog
from app.services.booking_client import BookingClient
from app.services.idempotency import (
    IdempotencyGuard,
    booking_idem_key,
    operation_idem_key,
)
from app.services.redis_client import get_redis
from app.services.slot_parser import AmbiguousDate, parse_when, resolve_timezone, to_utc_iso

_client = BookingClient()


def _guard() -> IdempotencyGuard:
    return IdempotencyGuard(get_redis())


async def _audit(state: dict, idempotency_key: str, api_response: dict, replayed: bool) -> None:
    """Persist the audit record for a state-changing call. The decision
    half (proposal, readback, transcript, confidence, playback timings)
    comes from the confirmation node via graph state; this adds the
    execution half. Replays are recorded too, flagged as such, so the log
    explains why a retry produced no second booking."""
    record = dict(state.get("confirmation_audit") or {})
    record.setdefault("thread_id", state.get("session_id"))
    record.setdefault("turn_id", state.get("turn_id"))
    record.setdefault("modality", state.get("modality") or "text")
    record["idempotency_key"] = idempotency_key
    record["api_response"] = api_response
    record["idempotent_replay"] = replayed
    try:
        await AuditLog(get_redis()).append(record)
    except Exception:  # auditing must never break a completed booking
        logging.getLogger("booking_audit").exception("failed to persist audit record")


def _validation_error(code: str, message: str, **extra: object) -> dict:
    return {"validation_error": code, "message": message, **extra}


_UNPARSEABLE_MESSAGE = (
    "I couldn't understand that date and time -- ask the patient to give "
    "the day and time again, for example 'next Tuesday at 2 pm'."
)

_MISSING_PATIENT_MESSAGE = (
    "I don't have a patient ID for this session -- ask the patient for "
    "theirs before booking."
)

_AMBIGUOUS_MONTH_MESSAGE = (
    "the patient gave a day of the month but it's not clear which month "
    "they mean -- ask them for the month explicitly, then try again."
)


def _resolve(when: str, state: dict) -> datetime | dict:
    """Resolve the patient's words to a datetime, or return a speakable
    error payload. Ambiguity is answered with a question about the month
    rather than a guess (see _rewrite_bare_day in services/slot_parser)."""
    try:
        parsed = parse_when(when, state.get("user_timezone"))
    except AmbiguousDate:
        return _validation_error("ambiguous_month", _AMBIGUOUS_MONTH_MESSAGE)
    if parsed is None:
        return _validation_error("unparseable_datetime", _UNPARSEABLE_MESSAGE)
    return parsed


class _SlotUnavailable(Exception):
    def __init__(self, available_times: list[str]):
        super().__init__("slot unavailable")
        self.available_times = available_times


def _parse_and_validate(
    when: str, state: dict, patient_id: str, provider_id: str
) -> datetime | dict:
    """Resolve `when` in the user's zone and validate it locally.
    Returns the tz-aware datetime, or a speakable error payload."""
    start = _resolve(when, state)
    if isinstance(start, dict):
        return start
    try:
        BookingSlots(patient_id=patient_id, provider_id=provider_id, start=start)
    except ValidationError as exc:
        return _validation_error("invalid_slot", speakable_errors(exc))
    return start


async def _check_availability(provider_id: str, start: datetime) -> None:
    """Raises _SlotUnavailable unless the clinic-local time of `start` is an
    open slot for this doctor. The availability API speaks clinic-local
    dates/times (see mock_booking_api.py)."""
    clinic_local = start.astimezone(resolve_timezone(None))
    slots = await _client.get_availability(
        doctor_id=provider_id, date=clinic_local.strftime("%Y-%m-%d")
    )
    times = [s.time for s in slots]
    if clinic_local.strftime("%H:%M") not in times:
        raise _SlotUnavailable(times)


@tool
@traced_tool
async def list_doctors(specialty: str | None = None) -> list[dict]:
    """List available doctors, optionally filtered by specialty (e.g. "Dermatology")."""
    doctors = await _client.list_doctors(specialty=specialty)
    return [d.model_dump() for d in doctors]


@tool
@traced_tool
async def get_availability(
    doctor_id: str, date: str, state: Annotated[dict, InjectedState]
) -> dict:
    """Get available appointment slots for a doctor on a given day. Pass the
    day in the patient's own words -- "next Thursday", "tomorrow", "the
    26th". Never compute or convert a calendar date yourself; this tool
    resolves it against the real clock."""
    parsed = _resolve(date, state)
    if isinstance(parsed, dict):
        return parsed
    # The same window rule the booking tools apply. Without it this tool
    # happily confirmed a date a year in the past -- the API stub returns
    # slots for any date string -- which told the agent its wrong date was
    # fine and sent the whole conversation down a dead end.
    window_error = check_booking_window(parsed)
    if window_error is not None:
        return _validation_error("invalid_slot", window_error)

    clinic_date = parsed.astimezone(resolve_timezone(None)).strftime("%Y-%m-%d")
    slots = await _client.get_availability(doctor_id=doctor_id, date=clinic_date)
    # Echo back the date we resolved, so the model sees what the system
    # understood rather than a reflection of whatever it sent.
    return {"date": clinic_date, "slots": [s.model_dump() for s in slots]}


@tool
@traced_tool
async def create_appointment(
    doctor_id: str,
    when: str,
    state: Annotated[dict, InjectedState],
    patient_id: str | None = None,
    notes: str | None = None,
) -> dict:
    """Book an appointment. Call this as soon as the doctor, date, and time
    are known -- the system asks the patient for explicit confirmation
    before the booking is actually made. Pass `when` in the patient's own
    words -- "next Thursday at 2 pm", "the 26th at 11 am". Never compute
    or convert a calendar date yourself; this tool resolves it against the
    real clock.

    Omit `patient_id` when the session already identifies the patient --
    it is optional precisely so an identified session never has to be
    asked. A session-supplied id always wins over one passed here."""
    session_id = state.get("session_id") or ""
    patient = state.get("patient_id") or patient_id
    if not patient:
        # Neither the session nor the model supplied one. Making the
        # argument optional means this is now reachable, so fail with a
        # speakable prompt rather than booking against an empty patient.
        return _validation_error("missing_patient_id", _MISSING_PATIENT_MESSAGE)

    start = _parse_and_validate(when, state, patient, doctor_id)
    if isinstance(start, dict):
        return start
    slot_iso = to_utc_iso(start)
    key = booking_idem_key(session_id, patient, slot_iso, doctor_id)

    async def _do() -> dict:
        await _check_availability(doctor_id, start)
        appt = await _client.create_appointment(
            doctor_id=doctor_id,
            slot_time=slot_iso,
            patient_id=patient,
            notes=notes,
            idempotency_key=key,
        )
        return appt.model_dump()

    try:
        result, replayed = await _guard().run(key, _do)
    except _SlotUnavailable as exc:
        return _validation_error(
            "slot_unavailable",
            "that time is not available for this doctor -- offer the nearest "
            "open times instead",
            available_times=exc.available_times,
        )
    if not replayed:
        observe_funnel_stage("api_success")
    await _audit(dict(state), key, result, replayed)
    return result


@tool
@traced_tool
async def cancel_appointment(
    appointment_id: str, state: Annotated[dict, InjectedState]
) -> dict:
    """Cancel an existing appointment by its ID."""
    key = operation_idem_key(appointment_id, "cancel")

    async def _do() -> dict:
        appt = await _client.cancel_appointment(
            appointment_id=appointment_id, idempotency_key=key
        )
        return appt.model_dump()

    result, replayed = await _guard().run(key, _do)
    await _audit(dict(state), key, result, replayed)
    return result


@tool
@traced_tool
async def reschedule_appointment(
    appointment_id: str, when: str, state: Annotated[dict, InjectedState]
) -> dict:
    """Reschedule an existing appointment to a new day/time. Pass `when` in
    the patient's own words -- "next Thursday at 2 pm", "the 26th at 11
    am". Never compute or convert a calendar date yourself; this tool
    resolves it against the real clock."""
    patient = state.get("patient_id") or ""
    start = _parse_and_validate(when, state, patient, provider_id="unknown")
    if isinstance(start, dict):
        return start
    slot_iso = to_utc_iso(start)
    # new time qualifies the key: rescheduling again to a different time is
    # a new operation, not a replay of the previous one.
    key = operation_idem_key(appointment_id, "reschedule", slot_iso)

    async def _do() -> dict:
        appt = await _client.get_appointment(appointment_id)
        await _check_availability(appt.doctor_id, start)
        moved = await _client.reschedule_appointment(
            appointment_id=appointment_id,
            new_slot_time=slot_iso,
            idempotency_key=key,
        )
        return moved.model_dump()

    try:
        result, replayed = await _guard().run(key, _do)
    except _SlotUnavailable as exc:
        return _validation_error(
            "slot_unavailable",
            "that time is not available for this doctor -- offer the nearest "
            "open times instead",
            available_times=exc.available_times,
        )
    await _audit(dict(state), key, result, replayed)
    return result


BOOKING_TOOLS = [
    list_doctors,
    get_availability,
    create_appointment,
    cancel_appointment,
    reschedule_appointment,
]
