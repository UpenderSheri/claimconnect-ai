"""Business database and service rules, without HTTP."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pytest

from app.business import claim_service, clock, database, seed_data
from app.business.claim_service import (
    ClaimRequest,
    classify_duplicate,
    create_claim,
    normalize_location,
    prepare_summary,
)
from app.business.identity_service import normalize_identity, verify_identity
from app.business.policy_service import get_policy, policy_in_force
from conftest import ACCIDENT, MARIA, TODAY, day

ACTIVE, _, LAPSED, CANCELLED, EXPIRED = (1, 2, 3, 4, 5)


def request(session, **changes):
    return ClaimRequest(session, 1, 1, 1, {**ACCIDENT, **changes})


def file(session, **changes):
    claim = request(session, **changes)
    return create_claim(claim, prepare_summary(claim).token)


# Database ------------------------------------------------------

def test_seed_has_five_customers_and_every_policy_status(rows):
    assert len(rows("SELECT * FROM customers")) == 5
    statuses = {r["status"] for r in rows("SELECT status FROM policies")}
    assert statuses == {"active", "expired", "cancelled", "lapsed"}


def test_seeding_twice_changes_nothing(rows):
    assert seed_data.seed_if_empty() is False
    assert len(rows("SELECT * FROM customers")) == 5


def test_reset_restores_demo_data(rows, new_claims):
    file("one")
    seed_data.reset()
    assert new_claims() == []
    assert len(rows("SELECT * FROM claims")) == 1


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE policies SET status = 'paused' WHERE policy_id = 1",
        "UPDATE policies SET status_changed_on = NULL WHERE policy_id = 3",
        # Vehicle 1 belongs to policy 1, the existing claim to policy 2.
        "UPDATE claims SET vehicle_id = 1",
        "INSERT INTO policy_customers VALUES (1, 99, 'named_insured', 1)",
    ],
)
def test_database_rejects_inconsistent_data(statement):
    with pytest.raises(sqlite3.IntegrityError):
        with database.transaction() as connection:
            connection.execute(statement)


# Policy validity -----------------------------------------------

@pytest.mark.parametrize(
    ("policy_id", "offset", "expected"),
    [
        (ACTIVE, -1, True),
        (ACTIVE, -120, True),  # first day
        (ACTIVE, -121, False),
        (ACTIVE, 244, True),  # last day
        (ACTIVE, 245, False),
        (EXPIRED, -31, True),
        (EXPIRED, -30, False),  # expiration day
        (EXPIRED, -396, False),
        (LAPSED, -31, True),
        (LAPSED, -30, False),  # lapse day
        (LAPSED, -201, False),
        (CANCELLED, -21, True),
        (CANCELLED, -20, False),  # cancellation day
    ],
)
def test_policy_is_evaluated_on_the_accident_date(
    policy_id, offset, expected
):
    with database.read() as connection:
        policy = get_policy(connection, policy_id)
    assert policy_in_force(policy, date.fromisoformat(day(offset))) is expected


# Identity ------------------------------------------------------

@pytest.mark.parametrize(
    "number", ["CC-100001", "cc 100001", "100001", "1 0 0 0 0 1", "C.C.-100001"]
)
def test_spoken_policy_number_forms_match(number):
    identity = normalize_identity(number, "1985-04-12", "60601-1234")
    assert (
        identity.policy_number,
        identity.date_of_birth,
        identity.zip_code,
    ) == MARIA


@pytest.mark.parametrize(
    "values",
    [
        ("CC-10001", "1985-04-12", "60601"),
        ("CC-100001", "04/12/1985", "60601"),
        ("CC-100001", "1985-02-30", "60601"),
        ("CC-100001", "1985-04-12", "6060"),
        ("' OR 1=1 --", "1985-04-12", "60601"),
        ("١٠٠٠٠١", "1985-04-12", "60601"),
    ],
)
def test_malformed_identity_is_not_compared(values):
    assert normalize_identity(*values) is None


def test_ambiguous_identity_fails():
    with database.transaction() as connection:
        connection.execute(
            "INSERT INTO customers VALUES"
            " (9, 'Twin', 'Lopez', '1985-04-12', '60601')"
        )
        connection.execute(
            "INSERT INTO policy_customers VALUES (1, 9, 'listed_driver', 1)"
        )
    result = verify_identity("session", normalize_identity(*MARIA))
    assert result.status == "failed"


# Duplicate rules -----------------------------------------------

@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Main Street & 5th Avenue", "main st. and  5th ave"),
        ("North Lake Road", "N Lake Rd"),
    ],
)
def test_location_normalization(left, right):
    assert normalize_location(left) == normalize_location(right)


@pytest.mark.parametrize(
    ("time", "location", "separate", "expected"),
    [
        ("08:15", "main st & 5th ave, chicago", False, "same"),
        ("08:15", "main st & 5th ave, chicago", True, "uncertain"),
        ("08:15", "Oak Park Mall", False, "uncertain"),
        ("08:16", "main st & 5th ave, chicago", False, "uncertain"),
        ("17:30", "main st & 5th ave, chicago", False, "uncertain"),
        ("09:15", "Oak Park Mall", False, "uncertain"),  # exactly 60 minutes
        ("09:16", "Oak Park Mall", False, "distinct"),
        ("unknown", "Oak Park Mall", False, "uncertain"),
    ],
)
def test_duplicate_classification(time, location, separate, expected):
    existing = {
        "incident_time": ACCIDENT["incident_time"],
        "location_normalized": normalize_location(ACCIDENT["location"]),
    }
    accident = {
        "incident_time": time,
        "location": location,
        "separate_accident": separate,
    }
    assert classify_duplicate(accident, existing) == expected


def test_strongest_match_wins(new_claims):
    file("one", location="Oak Park Mall")
    first = file("two")
    third = file("three")
    assert third.outcome == "same_accident"
    assert third.claim["claim_number"] == first.claim["claim_number"]
    assert len(new_claims()) == 2


# Atomic creation, using separate database connections -----------

def run_together(work, items):
    with ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(work, items))


def test_parallel_submissions_in_one_session_create_one_claim(new_claims):
    claim = request("one")
    token = prepare_summary(claim).token

    results = run_together(lambda _: create_claim(claim, token), range(8))

    outcomes = sorted(r.outcome for r in results)
    assert outcomes == ["already_submitted"] * 7 + ["created"]
    assert len({r.claim["claim_number"] for r in results}) == 1
    assert len(new_claims()) == 1


def test_parallel_reports_of_one_accident_create_one_claim(new_claims):
    prepared = [
        (claim, prepare_summary(claim).token)
        for claim in (request(f"session-{n}") for n in range(8))
    ]

    results = run_together(lambda item: create_claim(*item), prepared)

    outcomes = sorted(r.outcome for r in results)
    assert outcomes == ["created"] + ["same_accident"] * 7
    assert len(new_claims()) == 1


def test_failed_insert_does_not_consume_the_token(monkeypatch, new_claims):
    claim = request("one")
    token = prepare_summary(claim).token

    with monkeypatch.context() as patch:
        patch.setattr(
            claim_service,
            "_new_claim_number",
            lambda _: seed_data.EXISTING_CLAIM_NUMBER,
        )
        with pytest.raises(sqlite3.IntegrityError):
            create_claim(claim, token)

    assert new_claims() == []
    assert create_claim(claim, token).outcome == "created"


def test_used_token_cannot_create_a_claim(new_claims):
    file("one")
    claim = request("two")
    token = prepare_summary(claim).token
    assert create_claim(claim, token).outcome == "same_accident"
    assert create_claim(claim, token).outcome == "confirmation_used"
    assert len(new_claims()) == 1


# Clock ---------------------------------------------------------

def test_chicago_is_the_default_timezone(fixed_clock, monkeypatch):
    fixed_clock.now = datetime(2026, 6, 16, 4, 30, tzinfo=timezone.utc)
    assert clock.today() == TODAY  # 23:30 the evening before
    fixed_clock.now += timedelta(hours=1)
    assert clock.today() == TODAY + timedelta(days=1)

    monkeypatch.setenv("CLAIMCONNECT_TIMEZONE", "America/Los_Angeles")
    assert clock.today() == TODAY
