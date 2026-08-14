"""Natural-language date/time resolution for booking slots.

The LLM never does date arithmetic: relative expressions ("next Thursday",
"tomorrow at 2") are passed through verbatim and resolved here with
dateparser, anchored to an explicit RELATIVE_BASE ("now" in the user's
timezone) -- an LLM has no reliable notion of today and is bad at calendar
math. The user's browser timezone is captured at session init
(frontend -> `tz` query param -> graph state); parsing happens in that
zone, storage and transmission are UTC.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import dateparser

from app.config import settings

# dateparser cannot parse "next <weekday>" (returns None), and voice users
# say it constantly. Rewriting to the bare weekday + PREFER_DATES_FROM
# "future" resolves to the coming one -- the right call for "next Thursday"
# said on a Friday, and an acceptable one mid-week (the agent reads the
# resolved date back, and the confirmation step re-states it).
_NEXT_WEEKDAY = re.compile(
    r"\bnext\s+((?:mon|tues|wednes|thurs|fri|satur|sun)day)\b", re.IGNORECASE
)


def resolve_timezone(user_tz: str | None) -> ZoneInfo:
    """The browser value is untrusted input -- fall back to the clinic zone
    on anything zoneinfo doesn't recognize."""
    if user_tz:
        try:
            return ZoneInfo(user_tz)
        except Exception:
            pass
    return ZoneInfo(settings.clinic_timezone)


def parse_when(
    expression: str,
    user_tz: str | None,
    relative_base: datetime | None = None,
) -> datetime | None:
    """Parse a natural-language or ISO date/time expression into a tz-aware
    datetime in the user's zone. Returns None when unparseable.

    `relative_base` (naive, interpreted in the user's zone) exists for
    deterministic tests; production uses "now" in the user's zone.
    """
    tz = resolve_timezone(user_tz)
    base = relative_base if relative_base is not None else datetime.now(tz).replace(tzinfo=None)
    return dateparser.parse(
        _NEXT_WEEKDAY.sub(r"\1", expression),
        settings={
            "TIMEZONE": str(tz),
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": base,
        },
    )


def to_utc_iso(dt: datetime) -> str:
    """Canonical wire/storage form: UTC ISO 8601."""
    return dt.astimezone(timezone.utc).isoformat()
