from typing import Literal

from pydantic import BaseModel


class Doctor(BaseModel):
    id: str
    name: str
    specialty: str
    clinic_location: str | None = None


class AvailabilitySlot(BaseModel):
    doctor_id: str
    date: str  # YYYY-MM-DD
    time: str  # HH:MM, 24h
    slot_id: str


class Appointment(BaseModel):
    id: str
    doctor_id: str
    patient_id: str
    slot_time: str  # ISO 8601
    status: Literal["confirmed", "cancelled", "rescheduled"]
    notes: str | None = None


class CreateAppointmentRequest(BaseModel):
    doctor_id: str
    slot_time: str
    patient_id: str
    notes: str | None = None
    idempotency_key: str


class RescheduleAppointmentRequest(BaseModel):
    appointment_id: str
    new_slot_time: str


class CachedAnswer(BaseModel):
    question: str
    answer: str
    created_at: float
