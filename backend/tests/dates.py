"""Dynamic future dates for slot-validation-aware tests.

The tool boundary rejects past/too-soon/weekend slots against the real
clock, so hardcoded calendar dates rot as time passes. These helpers
always yield a Monday at least 3 days in the future (so Tue/Wed derived
from it are weekdays too, and the Sunday before it is still beyond the
lead-time window)."""

from __future__ import annotations

from datetime import date, timedelta


def _next_monday(min_days_ahead: int = 3) -> date:
    d = date.today() + timedelta(days=min_days_ahead)
    while d.weekday() != 0:
        d += timedelta(days=1)
    return d


MONDAY = _next_monday()
TUESDAY = MONDAY + timedelta(days=1)
WEDNESDAY = MONDAY + timedelta(days=2)
SATURDAY = MONDAY + timedelta(days=5)
SUNDAY = MONDAY - timedelta(days=1)


def iso_local(d: date, hour: int) -> str:
    """Naive ISO timestamp; the tool boundary interprets it in IST."""
    return f"{d.isoformat()}T{hour:02d}:00:00"


def iso_utc(d: date, hour: int) -> str:
    """The canonical UTC wire form of `hour`:00 IST on day `d`."""
    return f"{d.isoformat()}T{hour - 6:02d}:30:00+00:00"


def spoken(d: date, time_phrase: str = "9 am") -> str:
    """Natural-language form, e.g. '24 August 2026 at 9 am'."""
    return f"{d.day} {d.strftime('%B')} {d.year} at {time_phrase}"
