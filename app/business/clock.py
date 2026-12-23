"""Current time for business rules. Tests replace `now_utc`."""

import os
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "America/Chicago"


def business_timezone() -> ZoneInfo:
    return ZoneInfo(os.environ.get("CLAIMCONNECT_TIMEZONE") or DEFAULT_TIMEZONE)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def local_now() -> datetime:
    return now_utc().astimezone(business_timezone())


def today() -> date:
    return local_now().date()


def timestamp(moment: datetime) -> str:
    """Fixed-width UTC text, so stored values also sort by time."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
