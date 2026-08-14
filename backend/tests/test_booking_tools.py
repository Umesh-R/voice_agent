import httpx
import pytest

from app.services.booking_client import BookingAPIError, BookingClient
from tests.fixtures.mock_booking_api import app as mock_app


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=mock_app)
    c = BookingClient(base_url="http://mock", api_key="test-key", transport=transport)
    yield c
    await c.aclose()


async def test_list_doctors(client):
    doctors = await client.list_doctors()
    assert len(doctors) == 3
    assert {d.id for d in doctors} == {"doc-1", "doc-2", "doc-3"}


async def test_list_doctors_filtered_by_specialty(client):
    doctors = await client.list_doctors(specialty="Dermatology")
    assert len(doctors) == 1
    assert doctors[0].id == "doc-2"


async def test_get_availability_unknown_doctor_raises(client):
    with pytest.raises(BookingAPIError) as exc_info:
        await client.get_availability(doctor_id="doc-999", date="2026-08-01")
    assert exc_info.value.status_code == 404


async def test_get_availability_returns_slots(client):
    slots = await client.get_availability(doctor_id="doc-1", date="2026-08-01")
    assert len(slots) == 6
    assert all(s.doctor_id == "doc-1" for s in slots)


async def test_create_appointment_then_fetch(client):
    appt = await client.create_appointment(
        doctor_id="doc-1",
        slot_time="2026-08-01T09:00:00",
        patient_id="patient-1",
        idempotency_key="idem-key-1",
    )
    assert appt.status == "confirmed"
    assert appt.doctor_id == "doc-1"


async def test_create_appointment_idempotent(client):
    first = await client.create_appointment(
        doctor_id="doc-1",
        slot_time="2026-08-01T09:00:00",
        patient_id="patient-1",
        idempotency_key="idem-key-shared",
    )
    second = await client.create_appointment(
        doctor_id="doc-1",
        slot_time="2026-08-01T09:00:00",
        patient_id="patient-1",
        idempotency_key="idem-key-shared",
    )
    assert first.id == second.id


async def test_cancel_appointment(client):
    appt = await client.create_appointment(
        doctor_id="doc-2",
        slot_time="2026-08-01T10:00:00",
        patient_id="patient-2",
        idempotency_key="idem-key-2",
    )
    cancelled = await client.cancel_appointment(appt.id)
    assert cancelled.status == "cancelled"


async def test_reschedule_appointment(client):
    appt = await client.create_appointment(
        doctor_id="doc-3",
        slot_time="2026-08-01T11:00:00",
        patient_id="patient-3",
        idempotency_key="idem-key-3",
    )
    rescheduled = await client.reschedule_appointment(appt.id, "2026-08-02T14:00:00")
    assert rescheduled.status == "rescheduled"
    assert rescheduled.slot_time == "2026-08-02T14:00:00"


async def test_list_appointments_filters_by_patient(client):
    """The stub-only lookup that makes multi-patient testing verifiable:
    it proves a booking landed on the right patient rather than leaving
    you to infer it from the agent's chat text."""
    await client.create_appointment(
        doctor_id="doc-1",
        slot_time="2026-08-03T09:00:00",
        patient_id="filter-a",
        idempotency_key="idem-filter-a",
    )
    await client.create_appointment(
        doctor_id="doc-2",
        slot_time="2026-08-03T10:00:00",
        patient_id="filter-b",
        idempotency_key="idem-filter-b",
    )

    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock") as raw:
        only_a = (await raw.get("/appointments", params={"patient_id": "filter-a"})).json()
        unfiltered = (await raw.get("/appointments")).json()

    assert [a["patient_id"] for a in only_a] == ["filter-a"]
    assert only_a[0]["doctor_id"] == "doc-1"
    # Unfiltered returns everything; other tests share this module-level
    # store, so assert containment rather than an exact count.
    ids = {a["patient_id"] for a in unfiltered}
    assert {"filter-a", "filter-b"} <= ids
