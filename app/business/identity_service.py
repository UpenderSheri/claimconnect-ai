"""Deterministic identity verification for the demonstration."""

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from app.business import clock
from app.business.database import audit, transaction

MAX_SESSION_FAILURES = 3
MAX_POLICY_FAILURES = 5
POLICY_LOCK_WINDOW = timedelta(minutes=15)


@dataclass(frozen=True)
class Identity:
    policy_number: str
    date_of_birth: str
    zip_code: str


@dataclass(frozen=True)
class Verification:
    status: str  # verified, failed or locked
    customer_id: int | None = None
    policy_id: int | None = None
    first_name: str | None = None
    authorized: bool = False


_MONTH_FORMATS = (
    "%B %d %Y",  # April 12 1985
    "%b %d %Y",  # Apr 12 1985
    "%d %B %Y",  # 12 April 1985
    "%d %b %Y",  # 12 Apr 1985
    "%Y %B %d",  # 1985 April 12
    "%Y %b %d",  # 1985 Apr 12
)


def _parse_date_of_birth(raw: str) -> date | None:
    """Parse ISO YYYY-MM-DD or unambiguous named-month dates.

    Ambiguous numeric dates like 04/12/1985 remain rejected on purpose.
    """
    text = raw.strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None

    # Normalize punctuation and English ordinal suffixes ("April 12th, 1985").
    cleaned = re.sub(r"[,.\-]+", " ", text)
    cleaned = re.sub(r"\b([0-9]{1,2})(?:st|nd|rd|th)\b", r"\1", cleaned, flags=re.I)
    cleaned = " ".join(cleaned.split())

    for fmt in _MONTH_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def normalize_identity(
    policy_number: str, date_of_birth: str, zip_code: str
) -> Identity | None:
    """Return comparable values, or None if any value is malformed."""
    number = re.sub(r"[\s\-.]", "", policy_number).upper()
    number = number.removeprefix("CC")
    zip_digits = re.sub(r"[\s\-]", "", zip_code)

    if not re.fullmatch(r"[0-9]{6}", number):
        return None
    if not re.fullmatch(r"[0-9]{5}([0-9]{4})?", zip_digits):
        return None
    born = _parse_date_of_birth(date_of_birth)
    if born is None:
        return None

    return Identity(f"CC-{number}", born.isoformat(), zip_digits[:5])


def is_locked(connection, policy_number: str) -> bool:
    since = clock.timestamp(clock.now_utc() - POLICY_LOCK_WINDOW)
    failures = connection.execute(
        "SELECT COUNT(*) FROM verification_attempts"
        " WHERE policy_number = ? AND succeeded = 0 AND attempted_at > ?",
        (policy_number, since),
    ).fetchone()[0]
    return failures >= MAX_POLICY_FAILURES


def verify_identity(session_id: str, identity: Identity) -> Verification:
    with transaction() as connection:
        # The lock applies to unknown numbers too, so it reveals nothing.
        if is_locked(connection, identity.policy_number):
            audit(connection, session_id, "identity", "locked")
            return Verification("locked")

        matches = connection.execute(
            "SELECT c.customer_id, c.first_name, p.policy_id,"
            " pc.can_manage_claims"
            " FROM policies p"
            " JOIN policy_customers pc USING (policy_id)"
            " JOIN customers c USING (customer_id)"
            " WHERE p.policy_number = ? AND c.date_of_birth = ?"
            " AND c.zip_code = ?",
            (
                identity.policy_number,
                identity.date_of_birth,
                identity.zip_code,
            ),
        ).fetchall()

        # Two people with the same details cannot be told apart: fail.
        succeeded = len(matches) == 1

        connection.execute(
            "INSERT INTO verification_attempts"
            " (policy_number, succeeded, attempted_at) VALUES (?, ?, ?)",
            (
                identity.policy_number,
                int(succeeded),
                clock.timestamp(clock.now_utc()),
            ),
        )

        if not succeeded:
            audit(connection, session_id, "identity", "failed")
            return Verification("failed")

        match = matches[0]
        authorized = bool(match["can_manage_claims"])
        audit(
            connection,
            session_id,
            "identity",
            "verified" if authorized else "verified_not_authorized",
        )
        return Verification(
            "verified",
            customer_id=match["customer_id"],
            policy_id=match["policy_id"],
            first_name=match["first_name"],
            authorized=authorized,
        )
