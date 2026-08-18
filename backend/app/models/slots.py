"""Pydantic validation for booking slots, applied at the tool boundary
*before* any network call. A backend rejection costs a full LLM + TTS
round trip of dead air; these checks are local and free, and their error
messages are written to be speakable so the agent can ask the right
follow-up immediately.

Business-hours and weekday checks run in the clinic's timezone regardless
of where the user is. "now" and the tunables are injectable via the
pydantic validation context so tests are deterministic; production
callers just use model_validate(..., context=None) and get settings +
real time.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from app.config import settings


def _open_weekdays(raw: str) -> set[int]:
    return {int(d) for d in raw.split(",") if d.strip() != ""}


_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def check_booking_window(
    start: datetime,
    *,
    now: datetime | None = None,
    lead_minutes: int | None = None,
    max_horizon_days: int | None = None,
) -> str | None:
    """Is `start` inside the bookable window? Returns a speakable error, or
    None when it is fine.

    Split into three distinct outcomes on purpose. These used to share one
    sentence ("too soon or already past"), which is how a booking resolved
    to a date a *year* in the past read to the agent as a problem with the
    time -- it obligingly re-offered other times on the same dead date
    instead of re-asking for the day. Each message now names which field
    to ask about.

    Lives at module level rather than inside BookingSlots so the read-only
    availability tool can apply the same rule without inventing a patient
    and provider id to satisfy the model.
    """
    now = now or datetime.now(timezone.utc)
    lead = settings.booking_min_lead_minutes if lead_minutes is None else lead_minutes
    horizon = (
        settings.booking_max_horizon_days if max_horizon_days is None else max_horizon_days
    )

    if start < now:
        spoken = start.strftime("%d %B %Y").lstrip("0")
        return (
            f"that resolves to {spoken}, which has already passed -- ask the "
            "patient which date they mean, and confirm the month; do not "
            "offer a different time on the same date"
        )
    if start < now + timedelta(minutes=lead):
        return (
            f"appointments must be booked at least {lead} minutes in "
            "advance -- that time is too soon"
        )
    if start > now + timedelta(days=horizon):
        spoken = start.strftime("%d %B %Y").lstrip("0")
        return (
            f"appointments can only be booked up to {horizon} days ahead, and "
            f"that resolves to {spoken} -- ask the patient which month they mean"
        )
    return None


class BookingSlots(BaseModel):
    patient_id: str
    provider_id: str
    start: datetime  # must be tz-aware; validated below
    duration_min: int = Field(default=30, gt=0)

    @field_validator("start")
    @classmethod
    def start_must_be_tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError(
                "the appointment time has no timezone -- naive datetimes are "
                "ambiguous and must be rejected"
            )
        return v

    @model_validator(mode="after")
    def must_be_bookable(self, info: ValidationInfo) -> "BookingSlots":
        ctx: dict[str, Any] = info.context or {}
        now: datetime = ctx.get("now") or datetime.now(timezone.utc)
        clinic_tz = ZoneInfo(ctx.get("clinic_tz") or settings.clinic_timezone)
        lead_min: int = ctx.get("min_lead_minutes", settings.booking_min_lead_minutes)
        horizon: int = ctx.get("max_horizon_days", settings.booking_max_horizon_days)
        hour_start: int = ctx.get("business_hour_start", settings.booking_business_hour_start)
        hour_end: int = ctx.get("business_hour_end", settings.booking_business_hour_end)
        open_days = ctx.get("open_weekdays") or _open_weekdays(settings.booking_open_weekdays)

        window_error = check_booking_window(
            self.start, now=now, lead_minutes=lead_min, max_horizon_days=horizon
        )
        if window_error is not None:
            raise ValueError(window_error)

        local = self.start.astimezone(clinic_tz)
        if local.weekday() not in open_days:
            raise ValueError(
                f"the clinic is closed on {_DAY_NAMES[local.weekday()]}s -- "
                "please pick a weekday"
            )

        opens = local.replace(hour=hour_start, minute=0, second=0, microsecond=0)
        closes = local.replace(hour=hour_end, minute=0, second=0, microsecond=0)
        if local < opens or local + timedelta(minutes=self.duration_min) > closes:
            raise ValueError(
                f"appointments run between {hour_start}:00 and {hour_end}:00 "
                "clinic time -- that time falls outside working hours"
            )
        return self


def speakable_errors(exc: Exception) -> str:
    """Flatten a pydantic ValidationError into one plain-language sentence
    the booking agent can relay verbatim."""
    errors = getattr(exc, "errors", None)
    if errors is None:
        return str(exc)
    messages = []
    for err in errors():
        msg = err.get("msg", "invalid value")
        messages.append(msg.removeprefix("Value error, "))
    return "; ".join(messages)
