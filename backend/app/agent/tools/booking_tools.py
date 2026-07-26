"""LangGraph/LangChain tool definitions bound to Claude Haiku 4.5 in the
booking_agent node. Each tool is a thin pass-through to BookingClient
(app/services/booking_client.py) -- the swap surface for the real
company booking API lives there, not here.
"""

from __future__ import annotations

import uuid

from langchain_core.tools import tool

from app.services.booking_client import BookingClient

_client = BookingClient()


@tool
async def list_doctors(specialty: str | None = None) -> list[dict]:
    """List available doctors, optionally filtered by specialty (e.g. "Dermatology")."""
    doctors = await _client.list_doctors(specialty=specialty)
    return [d.model_dump() for d in doctors]


@tool
async def get_availability(doctor_id: str, date: str) -> list[dict]:
    """Get available appointment slots for a doctor on a given date (YYYY-MM-DD)."""
    slots = await _client.get_availability(doctor_id=doctor_id, date=date)
    return [s.model_dump() for s in slots]


@tool
async def create_appointment(
    doctor_id: str, slot_time: str, patient_id: str, notes: str | None = None
) -> dict:
    """Book an appointment. Only call this after the doctor, date, and time
    have been explicitly confirmed back to the user and they said yes.
    slot_time should be an ISO 8601 timestamp."""
    appt = await _client.create_appointment(
        doctor_id=doctor_id,
        slot_time=slot_time,
        patient_id=patient_id,
        notes=notes,
        idempotency_key=str(uuid.uuid4()),
    )
    return appt.model_dump()


@tool
async def cancel_appointment(appointment_id: str) -> dict:
    """Cancel an existing appointment by its ID."""
    appt = await _client.cancel_appointment(appointment_id=appointment_id)
    return appt.model_dump()


@tool
async def reschedule_appointment(appointment_id: str, new_slot_time: str) -> dict:
    """Reschedule an existing appointment to a new slot (ISO 8601 timestamp)."""
    appt = await _client.reschedule_appointment(
        appointment_id=appointment_id, new_slot_time=new_slot_time
    )
    return appt.model_dump()


BOOKING_TOOLS = [
    list_doctors,
    get_availability,
    create_appointment,
    cancel_appointment,
    reschedule_appointment,
]
