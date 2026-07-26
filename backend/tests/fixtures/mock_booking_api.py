"""Standalone stub implementing the booking contract assumed by
app/services/booking_client.py. Runs as its own FastAPI process so
local dev / docker-compose / CI never need real company credentials.

Swapping BOOKING_API_BASE_URL to the real endpoint later requires no
changes here or in booking_client.py -- only the real API's base URL
and auth need to line up with the same shapes.
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, HTTPException, Request

app = FastAPI(title="Mock Booking API")

_DOCTORS = [
    {"id": "doc-1", "name": "Dr. Anjali Rao", "specialty": "General Physician", "clinic_location": "Koramangala"},
    {"id": "doc-2", "name": "Dr. Suresh Kumar", "specialty": "Dermatology", "clinic_location": "Indiranagar"},
    {"id": "doc-3", "name": "Dr. Priya Nair", "specialty": "Pediatrics", "clinic_location": "HSR Layout"},
]

_appointments: dict[str, dict] = {}
_idempotency_seen: dict[str, str] = {}  # idempotency_key -> appointment_id


@app.get("/doctors")
def list_doctors(specialty: str | None = None):
    if specialty:
        return [d for d in _DOCTORS if d["specialty"].lower() == specialty.lower()]
    return _DOCTORS


@app.get("/doctors/{doctor_id}/availability")
def get_availability(doctor_id: str, date: str):
    if not any(d["id"] == doctor_id for d in _DOCTORS):
        raise HTTPException(404, "doctor not found")
    slots = []
    for hour in (9, 10, 11, 14, 15, 16):
        slots.append(
            {
                "doctor_id": doctor_id,
                "date": date,
                "time": f"{hour:02d}:00",
                "slot_id": f"{doctor_id}-{date}-{hour:02d}00",
            }
        )
    return slots


@app.post("/appointments")
async def create_appointment(request: Request):
    body = await request.json()
    idempotency_key = body.get("idempotency_key")
    if idempotency_key and idempotency_key in _idempotency_seen:
        appt_id = _idempotency_seen[idempotency_key]
        return _appointments[appt_id]

    doctor_id = body.get("doctor_id")
    if not any(d["id"] == doctor_id for d in _DOCTORS):
        raise HTTPException(404, "doctor not found")

    appt_id = str(uuid.uuid4())
    appt = {
        "id": appt_id,
        "doctor_id": doctor_id,
        "patient_id": body.get("patient_id"),
        "slot_time": body.get("slot_time"),
        "status": "confirmed",
        "notes": body.get("notes"),
    }
    _appointments[appt_id] = appt
    if idempotency_key:
        _idempotency_seen[idempotency_key] = appt_id
    return appt


@app.get("/appointments/{appointment_id}")
def get_appointment(appointment_id: str):
    appt = _appointments.get(appointment_id)
    if not appt:
        raise HTTPException(404, "appointment not found")
    return appt


@app.post("/appointments/{appointment_id}/cancel")
def cancel_appointment(appointment_id: str):
    appt = _appointments.get(appointment_id)
    if not appt:
        raise HTTPException(404, "appointment not found")
    appt["status"] = "cancelled"
    return appt


@app.post("/appointments/{appointment_id}/reschedule")
async def reschedule_appointment(appointment_id: str, request: Request):
    appt = _appointments.get(appointment_id)
    if not appt:
        raise HTTPException(404, "appointment not found")
    body = await request.json()
    appt["slot_time"] = body.get("new_slot_time")
    appt["status"] = "rescheduled"
    return appt


@app.post("/_reset")
def reset():
    """Test-only helper to clear state between test runs."""
    _appointments.clear()
    _idempotency_seen.clear()
    return {"ok": True}
