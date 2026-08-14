"""Explicit confirmation for state-changing booking actions, as graph
structure -- not a prompt instruction.

The graph router intercepts every terminal tool call (create / cancel /
reschedule) the booking LLM emits and sends it here instead of to the
tool executor:

`confirmation_prepare` -- validates the proposal *before* asking (slot
parse + BookingSlots + availability, reusing the Phase 4 tool-boundary
helpers), auto-rejects anything the user already declined this session
(`rejected_slots`), answers the pending tool_call with a ToolMessage so
the Anthropic tool-use protocol stays valid, and asks a short readback
containing only the discriminating fields (long TTS invites barge-in).

`confirmation_resolve` -- pure token matching on the next user turn, zero
LLM calls. Outcomes map to conditional edges:
    confirmed -> a fresh AIMessage carrying the canonicalized tool call is
                 appended and routed to tool_executor (execution happens
                 only on this path -- there is no other edge into the
                 terminal tools)
    rejected  -> the declined slot is recorded in rejected_slots (prepare
                 refuses to re-propose it) and the booking LLM continues
                 slot-filling with the user's words
    unclear   -> re-prompt once, then abandon with nothing changed
                 (silence/garbling is never consent; the push-to-talk UI
                 has no true silence event -- empty transcripts stop in
                 ws_handler -- so "timeout" is modeled as unclear turns)

Cancellation has a stricter bar than booking: a bare "yes" is not enough,
the user must state the appointment's date (harder to undo, so we require
recall, not confirmation-shaped reflex).
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage

from app.agent.state import ConversationState
from app.agent.tools import booking_tools as bt
from app.config import settings
from app.observability import observe_funnel_stage
from app.services.booking_client import BookingAPIError
from app.services.slot_parser import parse_when, resolve_timezone, to_utc_iso

TERMINAL_TOOL_KINDS = {
    "create_appointment": "create",
    "cancel_appointment": "cancel",
    "reschedule_appointment": "reschedule",
}

PENDING_MSG = (
    "Confirmation request sent to the patient. Do not call any tools until "
    "they answer."
)
NOT_EXECUTED_MSG = "Not executed: another action is awaiting the patient's confirmation."
ALREADY_REJECTED_MSG = (
    "The patient already declined exactly this slot earlier in the "
    "conversation -- do not propose it again; offer a different time."
)
CANCEL_READBACK_TEMPLATE = (
    "You'd like to cancel your appointment with {doctor}. To confirm, "
    "please say the date of that appointment -- or say no to keep it."
)
CANCEL_DATE_REPROMPT_TEXT = (
    "For safety I can only cancel once you say the appointment's date. "
    "Please say the date, or say no to keep the appointment."
)
ABANDON_TEXT = (
    "Okay, I haven't made any changes. Say the details again whenever "
    "you'd like to continue."
)

_YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm",
    "confirmed", "correct", "right", "absolutely", "please",
}
_YES_PHRASES = ("go ahead", "book it", "do it", "that's right", "sounds good", "confirm")
_NO_WORDS = {"no", "nope", "nah", "don't", "dont", "stop", "wait", "actually", "change"}


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z']+", " ", text.lower()).split()


def _is_affirmative(text: str) -> bool:
    words = _words(text)
    if words and words[0] in _YES_WORDS:
        return True
    lowered = text.lower()
    return any(phrase in lowered for phrase in _YES_PHRASES)


def _is_negative(text: str) -> bool:
    words = _words(text)
    return bool(words) and words[0] in _NO_WORDS


def _speak_dt(dt: datetime) -> str:
    time = dt.strftime("%I:%M %p").lstrip("0").lower()
    return f"{dt.strftime('%A')} {dt.day} {dt.strftime('%B')} at {time}"


async def _doctor_name(doctor_id: str) -> str:
    try:
        doctors = await bt._client.list_doctors()
    except BookingAPIError:
        return doctor_id
    for doctor in doctors:
        if doctor.id == doctor_id:
            return doctor.name
    return doctor_id


def _error_tool_msg(tool_call: dict, code: str, message: str, **extra: object) -> ToolMessage:
    payload = {"validation_error": code, "message": message, **extra}
    return ToolMessage(
        content=json.dumps(payload), tool_call_id=tool_call["id"], name=tool_call["name"]
    )


def _slot_reject_key(kind: str, target_id: str, slot_iso: str) -> str:
    return f"{kind}|{target_id}|{slot_iso}"


async def confirmation_prepare(state: ConversationState) -> dict:
    last = state["messages"][-1]
    tool_calls = list(getattr(last, "tool_calls", None) or [])
    terminal = [tc for tc in tool_calls if tc["name"] in TERMINAL_TOOL_KINDS]
    chosen = terminal[0]
    kind = TERMINAL_TOOL_KINDS[chosen["name"]]

    # Every other tool_use in this message must still get a tool_result.
    messages: list = [
        ToolMessage(content=NOT_EXECUTED_MSG, tool_call_id=tc["id"], name=tc["name"])
        for tc in tool_calls
        if tc is not chosen
    ]

    def invalid(tool_msg: ToolMessage) -> dict:
        return {
            "messages": [*messages, tool_msg],
            "pending_action": None,
            "confirm_outcome": "invalid",
        }

    args = dict(chosen["args"])
    user_tz = resolve_timezone(state.get("user_timezone"))
    rejected = state.get("rejected_slots") or []
    appointment_date: str | None = None

    if kind == "create":
        doctor_id = args.get("doctor_id", "")
        patient = state.get("patient_id") or args.get("patient_id", "")
        if not patient:
            # Refuse before the readback, never after. create_appointment's
            # patient_id is optional so identified sessions are never asked
            # for one -- which makes an unidentified session reachable here.
            # Asking only at execution would mean confirming a booking that
            # cannot complete.
            return invalid(
                _error_tool_msg(
                    chosen, "missing_patient_id", bt._MISSING_PATIENT_MESSAGE
                )
            )
        start = bt._parse_and_validate(args.get("when", ""), dict(state), patient, doctor_id)
        if isinstance(start, dict):
            return invalid(
                _error_tool_msg(chosen, start["validation_error"], start["message"])
            )
        try:
            await bt._check_availability(doctor_id, start)
        except bt._SlotUnavailable as exc:
            return invalid(
                _error_tool_msg(
                    chosen,
                    "slot_unavailable",
                    "that time is not available -- offer the nearest open times",
                    available_times=exc.available_times,
                )
            )
        except BookingAPIError as exc:
            return invalid(_error_tool_msg(chosen, "api_error", str(exc)))
        slot_iso = to_utc_iso(start)
        reject_key = _slot_reject_key(kind, doctor_id, slot_iso)
        if reject_key in rejected:
            return invalid(_error_tool_msg(chosen, "slot_rejected", ALREADY_REJECTED_MSG))
        args["when"] = slot_iso
        doctor = await _doctor_name(doctor_id)
        readback = f"Book {doctor} on {_speak_dt(start.astimezone(user_tz))} -- yes or no?"

    elif kind == "reschedule":
        appointment_id = args.get("appointment_id", "")
        try:
            appt = await bt._client.get_appointment(appointment_id)
        except BookingAPIError as exc:
            return invalid(_error_tool_msg(chosen, "appointment_not_found", str(exc)))
        patient = state.get("patient_id") or appt.patient_id
        start = bt._parse_and_validate(
            args.get("when", ""), dict(state), patient, appt.doctor_id
        )
        if isinstance(start, dict):
            return invalid(
                _error_tool_msg(chosen, start["validation_error"], start["message"])
            )
        try:
            await bt._check_availability(appt.doctor_id, start)
        except bt._SlotUnavailable as exc:
            return invalid(
                _error_tool_msg(
                    chosen,
                    "slot_unavailable",
                    "that time is not available -- offer the nearest open times",
                    available_times=exc.available_times,
                )
            )
        except BookingAPIError as exc:
            return invalid(_error_tool_msg(chosen, "api_error", str(exc)))
        slot_iso = to_utc_iso(start)
        reject_key = _slot_reject_key(kind, appointment_id, slot_iso)
        if reject_key in rejected:
            return invalid(_error_tool_msg(chosen, "slot_rejected", ALREADY_REJECTED_MSG))
        args["when"] = slot_iso
        doctor = await _doctor_name(appt.doctor_id)
        readback = (
            f"Move your appointment with {doctor} to "
            f"{_speak_dt(start.astimezone(user_tz))} -- yes or no?"
        )

    else:  # cancel
        appointment_id = args.get("appointment_id", "")
        try:
            appt = await bt._client.get_appointment(appointment_id)
        except BookingAPIError as exc:
            return invalid(_error_tool_msg(chosen, "appointment_not_found", str(exc)))
        doctor = await _doctor_name(appt.doctor_id)
        # the date the user must state, in their own zone
        slot_dt = datetime.fromisoformat(appt.slot_time)
        appointment_date = slot_dt.astimezone(user_tz).date().isoformat()
        reject_key = _slot_reject_key(kind, appointment_id, appt.slot_time)
        readback = CANCEL_READBACK_TEMPLATE.format(doctor=doctor)

    observe_funnel_stage("slots_filled")
    pending = {
        "kind": kind,
        "tool_name": chosen["name"],
        "args": args,
        "readback": readback,
        "attempts": 0,
        "reject_key": reject_key,
        "appointment_date": appointment_date,
    }
    ctx = state.get("booking_context") or {}
    return {
        "messages": [
            *messages,
            ToolMessage(content=PENDING_MSG, tool_call_id=chosen["id"], name=chosen["name"]),
            AIMessage(content=readback),
        ],
        "pending_action": pending,
        "booking_context": {**ctx, "in_progress": True, "awaiting_confirmation": True},
        "final_response_text": readback,
        "confirm_outcome": "asked",
    }


def _cancel_date_matches(utterance: str, pending: dict, user_tz: str | None) -> bool:
    expected = pending.get("appointment_date")
    if not expected:
        return False
    parsed = parse_when(utterance, user_tz)
    return parsed is not None and parsed.date().isoformat() == expected


async def confirmation_resolve(state: ConversationState) -> dict:
    pending = state.get("pending_action")
    utterance = state["user_utterance"]
    base_ctx = {"in_progress": True}

    if not pending:  # defensive: stale awaiting_confirmation without a proposal
        return {
            "booking_context": base_ctx,
            "confirm_outcome": "abandoned",
            "messages": [AIMessage(content=ABANDON_TEXT)],
            "final_response_text": ABANDON_TEXT,
        }

    if _is_negative(utterance):
        decision = "rejected"
    elif pending["kind"] == "cancel":
        # stricter bar: only stating the appointment's date confirms
        decision = (
            "confirmed"
            if _cancel_date_matches(utterance, pending, state.get("user_timezone"))
            else "unclear"
        )
    elif _is_affirmative(utterance):
        decision = "confirmed"
    else:
        decision = "unclear"

    if decision == "confirmed":
        observe_funnel_stage("confirmed")
        execute = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": pending["tool_name"],
                    "args": pending["args"],
                    "id": f"confirmed-{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            ],
        )
        playback = state.get("prompt_playback") or {}
        return {
            "messages": [execute],
            "pending_action": None,
            "booking_context": base_ctx,
            "confirm_outcome": "confirmed",
            # Decision half of the audit record; the booking tool adds the
            # idempotency key and API response and persists the whole thing.
            "confirmation_audit": {
                "thread_id": state.get("session_id"),
                "turn_id": state.get("turn_id"),
                "modality": state.get("modality") or "text",
                "raw_transcript": utterance,
                "stt_confidence": state.get("input_confidence"),
                "proposal": {
                    "kind": pending["kind"],
                    "tool": pending["tool_name"],
                    "args": pending["args"],
                    "appointment_date": pending.get("appointment_date"),
                },
                "prompt_text": pending["readback"],
                "prompt_playback_completed_at": playback.get("completed_at"),
                "utterance_started_at": playback.get("utterance_started_at"),
            },
        }

    if decision == "rejected":
        rejected = [*(state.get("rejected_slots") or []), pending["reject_key"]]
        return {
            "pending_action": None,
            "booking_context": base_ctx,
            "rejected_slots": rejected,
            "confirm_outcome": "rejected",
        }

    attempts = pending["attempts"] + 1
    if attempts >= settings.confirmation_max_attempts:
        return {
            "pending_action": None,
            "booking_context": base_ctx,
            "confirm_outcome": "abandoned",
            "messages": [AIMessage(content=ABANDON_TEXT)],
            "final_response_text": ABANDON_TEXT,
        }

    text = (
        CANCEL_DATE_REPROMPT_TEXT
        if pending["kind"] == "cancel"
        else f"Sorry, I need a clear yes or no. {pending['readback']}"
    )
    ctx = state.get("booking_context") or {}
    return {
        "pending_action": {**pending, "attempts": attempts},
        "booking_context": {**ctx, "in_progress": True, "awaiting_confirmation": True},
        "confirm_outcome": "reprompt",
        "messages": [AIMessage(content=text)],
        "final_response_text": text,
    }
