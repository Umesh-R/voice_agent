"""Thin, swappable client for the company's existing booking REST API.

This is the highest-risk integration point: the exact contract (base URL,
auth scheme, endpoint paths/payloads) was not available at build time, so
this client assumes a conventional REST shape (documented per-method below)
and isolates that assumption here. If the real API differs, only this file
and app/models/schemas.py should need to change -- callers (the LangGraph
tool layer) depend only on the method signatures below.
"""

from __future__ import annotations

import httpx

from app.config import settings
from app.models.schemas import Appointment, AvailabilitySlot, Doctor


class BookingAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class BookingClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """`transport` is exposed only so tests can point this at an
        in-process ASGI app (httpx.ASGITransport) instead of the network."""
        self._client = httpx.AsyncClient(
            base_url=(base_url or settings.booking_api_base_url).rstrip("/"),
            timeout=10,
            transport=transport,
        )
        self._api_key = api_key or settings.booking_api_key

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if idempotency_key:
            # Server-side dedup layer. The mock API honors this header;
            # whether the real booking API does is unverified -- if it
            # doesn't, the client-side guard's crash window (API call
            # succeeded, result store failed) stays open. See
            # app/services/idempotency.py.
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def list_doctors(self, specialty: str | None = None) -> list[Doctor]:
        params = {"specialty": specialty} if specialty else {}
        resp = await self._client.get("/doctors", params=params, headers=self._headers())
        self._raise_for_status(resp)
        return [Doctor.model_validate(d) for d in resp.json()]

    async def get_availability(self, doctor_id: str, date: str) -> list[AvailabilitySlot]:
        resp = await self._client.get(
            f"/doctors/{doctor_id}/availability",
            params={"date": date},
            headers=self._headers(),
        )
        self._raise_for_status(resp)
        return [AvailabilitySlot.model_validate(s) for s in resp.json()]

    async def create_appointment(
        self,
        doctor_id: str,
        slot_time: str,
        patient_id: str,
        idempotency_key: str,
        notes: str | None = None,
    ) -> Appointment:
        payload = {
            "doctor_id": doctor_id,
            "slot_time": slot_time,
            "patient_id": patient_id,
            "notes": notes,
            "idempotency_key": idempotency_key,  # body copy kept for contract back-compat
        }
        resp = await self._client.post(
            "/appointments", json=payload, headers=self._headers(idempotency_key)
        )
        self._raise_for_status(resp)
        return Appointment.model_validate(resp.json())

    async def get_appointment(self, appointment_id: str) -> Appointment:
        resp = await self._client.get(
            f"/appointments/{appointment_id}", headers=self._headers()
        )
        self._raise_for_status(resp)
        return Appointment.model_validate(resp.json())

    async def cancel_appointment(
        self, appointment_id: str, idempotency_key: str | None = None
    ) -> Appointment:
        resp = await self._client.post(
            f"/appointments/{appointment_id}/cancel",
            headers=self._headers(idempotency_key),
        )
        self._raise_for_status(resp)
        return Appointment.model_validate(resp.json())

    async def reschedule_appointment(
        self, appointment_id: str, new_slot_time: str, idempotency_key: str | None = None
    ) -> Appointment:
        resp = await self._client.post(
            f"/appointments/{appointment_id}/reschedule",
            json={"new_slot_time": new_slot_time},
            headers=self._headers(idempotency_key),
        )
        self._raise_for_status(resp)
        return Appointment.model_validate(resp.json())

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise BookingAPIError(
                f"Booking API returned {resp.status_code}: {resp.text}",
                status_code=resp.status_code,
            )
