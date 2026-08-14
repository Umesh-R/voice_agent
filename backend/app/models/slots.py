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
        hour_start: int = ctx.get("business_hour_start", settings.booking_business_hour_start)
        hour_end: int = ctx.get("business_hour_end", settings.booking_business_hour_end)
        open_days = ctx.get("open_weekdays") or _open_weekdays(settings.booking_open_weekdays)

        if self.start < now + timedelta(minutes=lead_min):
            raise ValueError(
                f"appointments must be booked at least {lead_min} minutes in "
                "advance -- that time is too soon or already past"
            )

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
