"""Claim summaries, duplicate detection, creation and status lookup."""

import re
import secrets
from dataclasses import dataclass
from datetime import date

from app.business import clock
from app.business.confirmation_service import (
    check_token,
    consume_token,
    issue_token,
    summary_digest,
)
from app.business.database import audit, read, session_key, transaction
from app.business.policy_service import (
    can_manage_claims,
    get_active_vehicle,
    get_policy,
    policy_in_force,
    vehicle_name,
)

# Demonstration value: accidents closer together than this need a person.
DISTINCT_ACCIDENT_MINUTES = 60
MAX_STATUS_RESULTS = 5

LOCATION_WORDS = {
    "street": "st", "avenue": "ave", "av": "ave", "road": "rd",
    "boulevard": "blvd", "drive": "dr", "lane": "ln", "court": "ct",
    "place": "pl", "highway": "hwy", "parkway": "pkwy",
    "expressway": "expy", "interstate": "i", "north": "n", "south": "s",
    "east": "e", "west": "w",
}

CLAIM_COLUMNS = (
    "SELECT cl.*, v.year, v.make, v.model FROM claims cl"
    " JOIN vehicles v ON v.vehicle_id = cl.vehicle_id"
)


@dataclass(frozen=True)
class ClaimRequest:
    """Server-held facts for one claim. Never built from tool arguments."""

    session_id: str
    customer_id: int
    policy_id: int
    vehicle_id: int
    accident: dict


@dataclass(frozen=True)
class Summary:
    outcome: str  # ready, already_submitted or not_authorized
    vehicle: str | None = None
    policy_in_force: bool = True
    match: str = "distinct"
    existing: dict | None = None
    token: str | None = None


@dataclass(frozen=True)
class Submission:
    # created, already_submitted, same_accident, not_authorized
    # or a confirmation failure code
    outcome: str
    claim: dict | None = None
    unattached_photos: int = 0


def normalize_location(location: str) -> str:
    text = location.lower().replace("&", " and ")
    words = re.sub(r"[^\w\s]", " ", text).split()
    return " ".join(LOCATION_WORDS.get(word, word) for word in words)


def _minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def classify_duplicate(accident: dict, claim) -> str:
    """Compare with a claim for the same vehicle and accident date."""
    new_time = accident["incident_time"]
    old_time = claim["incident_time"]
    same_location = (
        normalize_location(accident["location"])
        == claim["location_normalized"]
    )

    if new_time == "unknown" or old_time is None:
        return "uncertain"

    if new_time == old_time and same_location:
        # The caller's word is not proof, so a person still reviews it.
        return "uncertain" if accident.get("separate_accident") else "same"

    gap = abs(_minutes(new_time) - _minutes(old_time))
    if gap > DISTINCT_ACCIDENT_MINUTES and not same_location:
        return "distinct"

    return "uncertain"


def _strongest_match(connection, request: ClaimRequest):
    rows = connection.execute(
        f"{CLAIM_COLUMNS} WHERE cl.vehicle_id = ? AND cl.policy_id = ?"
        " AND cl.incident_date = ? ORDER BY cl.claim_id",
        (
            request.vehicle_id,
            request.policy_id,
            request.accident["incident_date"],
        ),
    ).fetchall()

    results = [(classify_duplicate(request.accident, row), row) for row in rows]
    for wanted in ("same", "uncertain"):
        for result, row in results:
            if result == wanted:
                return result, row
    return "distinct", None


def _claim_view(row) -> dict:
    return {
        "claim_number": row["claim_number"],
        "claim_status": row["status"],
        "incident_date": row["incident_date"],
        "vehicle": vehicle_name(row),
        "possible_duplicate": row["possible_duplicate_of"] is not None,
    }


def _session_claim(connection, session_id: str):
    return connection.execute(
        f"{CLAIM_COLUMNS} WHERE cl.session_key = ?",
        (session_key(session_id),),
    ).fetchone()


def is_session_claim(session_id: str, claim_number: str) -> bool:
    """Whether this session created the claim, rather than matched it."""
    with read() as connection:
        claim = _session_claim(connection, session_id)
        return claim is not None and claim["claim_number"] == claim_number


def _check_request(connection, request: ClaimRequest):
    """Re-read authorization, vehicle and policy at the time of use."""
    vehicle = get_active_vehicle(
        connection, request.policy_id, request.vehicle_id
    )
    if vehicle is None or not can_manage_claims(
        connection, request.policy_id, request.customer_id
    ):
        return None

    in_force = policy_in_force(
        get_policy(connection, request.policy_id),
        date.fromisoformat(request.accident["incident_date"]),
    )
    digest = summary_digest(
        customer_id=request.customer_id,
        policy_id=request.policy_id,
        vehicle_id=request.vehicle_id,
        accident=request.accident,
        policy_in_force=in_force,
    )
    return vehicle, in_force, digest


def prepare_summary(request: ClaimRequest) -> Summary:
    with transaction() as connection:
        existing = _session_claim(connection, request.session_id)
        if existing:
            return Summary("already_submitted", existing=_claim_view(existing))

        checked = _check_request(connection, request)
        if checked is None:
            audit(connection, request.session_id, "summary", "not_authorized")
            return Summary("not_authorized")

        vehicle, in_force, digest = checked
        match, claim = _strongest_match(connection, request)
        token = issue_token(connection, request.session_id, digest)
        audit(connection, request.session_id, "summary", "issued")

        return Summary(
            "ready",
            vehicle=vehicle_name(vehicle),
            policy_in_force=in_force,
            match=match,
            existing=_claim_view(claim) if claim else None,
            token=token,
        )


def _new_claim_number(connection) -> str:
    while True:
        number = f"CLM-{secrets.randbelow(900_000) + 100_000}"
        if not connection.execute(
            "SELECT 1 FROM claims WHERE claim_number = ?", (number,)
        ).fetchone():
            return number


def create_claim(request: ClaimRequest, token: str) -> Submission:
    """Create at most one claim. All checks and writes are one transaction."""
    with transaction() as connection:
        existing = _session_claim(connection, request.session_id)
        if existing:
            audit(connection, request.session_id, "submit", "retry")
            return Submission("already_submitted", _claim_view(existing))

        checked = _check_request(connection, request)
        if checked is None:
            audit(connection, request.session_id, "submit", "not_authorized")
            return Submission("not_authorized")

        _, in_force, digest = checked
        failure = check_token(connection, request.session_id, token, digest)
        if failure:
            audit(connection, request.session_id, "submit", failure)
            return Submission(failure)

        consume_token(connection, token)
        match, other = _strongest_match(connection, request)

        if match == "same":
            unattached = connection.execute(
                "SELECT COUNT(*) AS total FROM claim_photos"
                " WHERE session_key = ? AND claim_id IS NULL",
                (session_key(request.session_id),),
            ).fetchone()["total"]
            if unattached:
                audit(
                    connection,
                    request.session_id,
                    "photo_upload",
                    "unattached_duplicate",
                )
            audit(connection, request.session_id, "submit", "same_accident")
            return Submission(
                "same_accident",
                _claim_view(other),
                unattached_photos=int(unattached),
            )

        if not in_force:
            status = "coverage_review"
        elif match == "uncertain":
            status = "duplicate_review"
        else:
            status = "submitted"

        accident = request.accident
        time = accident["incident_time"]
        connection.execute(
            "INSERT INTO claims (claim_number, session_key, policy_id,"
            " vehicle_id, reported_by, incident_date, incident_time,"
            " location, location_normalized, incident_type, description,"
            " injuries_reported, other_vehicle_involved, vehicle_drivable,"
            " police_report_number, status, policy_in_force,"
            " possible_duplicate_of, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _new_claim_number(connection),
                session_key(request.session_id),
                request.policy_id,
                request.vehicle_id,
                request.customer_id,
                accident["incident_date"],
                None if time == "unknown" else time,
                accident["location"],
                normalize_location(accident["location"]),
                accident["incident_type"],
                accident["description"],
                accident["injuries_reported"],
                accident["other_vehicle_involved"],
                accident["vehicle_drivable"],
                accident.get("police_report_number"),
                status,
                in_force,
                other["claim_id"] if other else None,
                clock.timestamp(clock.now_utc()),
            ),
        )
        audit(connection, request.session_id, "submit", status)
        created = _session_claim(connection, request.session_id)
        connection.execute(
            "UPDATE claim_photos SET claim_id = ?"
            " WHERE session_key = ? AND claim_id IS NULL",
            (created["claim_id"], session_key(request.session_id)),
        )
        return Submission("created", _claim_view(created))


def get_claims_for_policy(
    policy_id: int, customer_id: int, claim_number: str | None = None
) -> list[dict]:
    """Claims on the verified policy only, newest accident first."""
    query = f"{CLAIM_COLUMNS} WHERE cl.policy_id = ?"
    values = [policy_id]
    if claim_number:
        query += " AND cl.claim_number = ?"
        values.append(claim_number)
    query += " ORDER BY cl.incident_date DESC, cl.claim_id DESC LIMIT ?"
    values.append(MAX_STATUS_RESULTS)

    with read() as connection:
        if not can_manage_claims(connection, policy_id, customer_id):
            return []
        return [_claim_view(row) for row in connection.execute(query, values)]
