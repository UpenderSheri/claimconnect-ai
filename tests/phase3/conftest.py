"""Phase 3 fixtures: a fresh business database and a fixed clock."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from app.business import clock, database, seed_data

NOW = datetime(2026, 6, 15, 17, 0, tzinfo=timezone.utc)  # noon in Chicago
TODAY = NOW.date()

MARIA = ("CC-100001", "1985-04-12", "60601")  # active, two vehicles
JAMES = ("CC-100002", "1978-09-30", "60614")  # active, existing claim
PRIYA = ("CC-100003", "1990-01-25", "60540")  # lapsed 30 days ago
DANIEL = ("CC-100004", "1996-07-08", "60201")  # cancelled 20 days ago
DANIEL_AS_DRIVER = ("CC-100001", "1996-07-08", "60201")  # not authorized
EMILY = ("CC-100005", "1969-11-17", "60302")  # expired 30 days ago


def day(offset):
    return (TODAY + timedelta(days=offset)).isoformat()


ACCIDENT = {
    "incident_date": day(-1),
    "incident_time": "08:15",
    "location": "Main Street and 5th Avenue, Chicago",
    "incident_type": "collision",
    "description": "Another car hit the rear bumper at a light.",
    "injuries_reported": False,
    "other_vehicle_involved": True,
    "vehicle_drivable": True,
}


class Clock:
    def __init__(self):
        self.now = NOW

    def advance(self, **delta):
        self.now += timedelta(**delta)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(clock, "now_utc", lambda: fake.now)
    monkeypatch.delenv("CLAIMCONNECT_TIMEZONE", raising=False)
    return fake


@pytest.fixture(autouse=True)
def business_db(fixed_clock, monkeypatch, tmp_path):
    path = tmp_path / "business.sqlite3"
    monkeypatch.setenv("CLAIMCONNECT_BUSINESS_DB", str(path))
    database.init_db()
    seed_data.seed_if_empty()
    return path


@pytest.fixture
def rows():
    def query(sql, *values):
        with database.read() as connection:
            return [dict(r) for r in connection.execute(sql, values)]

    return query


@pytest.fixture
def new_claims(rows):
    return lambda: rows(
        "SELECT * FROM claims WHERE claim_number != ? ORDER BY claim_id",
        seed_data.EXISTING_CLAIM_NUMBER,
    )


class Intake:
    """Drives a caller through the public tool API."""

    def __init__(self, caller):
        self.caller = caller

    def tool(self, name, **arguments):
        response = self.caller.raw_tool(json.dumps(arguments), name)
        assert response.status_code == 200, response.text
        return response.json()

    def rejected(self, name, **arguments):
        response = self.caller.raw_tool(json.dumps(arguments), name)
        assert response.status_code == 400, response.text
        return response.json()["detail"]

    def start(self, intent="new_claim", safety_status="safe"):
        return self.tool(
            "update_claim_workflow",
            intent=intent,
            safety_status=safety_status,
        )

    def verify(self, identity):
        number, born, zip_code = identity
        return self.tool(
            "verify_customer_identity",
            policy_number=number,
            date_of_birth=born,
            zip_code=zip_code,
        )

    def record(self, **details):
        return self.tool("record_accident_details", **details)

    def to_review(self, identity=MARIA, vehicle="vehicle_1", **changes):
        self.start()
        assert self.verify(identity)["success"]
        assert self.tool("select_insured_vehicle", vehicle_ref=vehicle)[
            "success"
        ]
        result = self.record(**{**ACCIDENT, **changes})
        assert result["stage"] == "claim_review"
        return result

    def summary(self):
        return self.tool("get_claim_summary")

    def submit(self, token, response="explicit_yes"):
        return self.tool(
            "submit_claim",
            confirmation_token=token,
            customer_response=response,
        )

    def file_claim(self, identity=MARIA, vehicle="vehicle_1", **changes):
        self.to_review(identity, vehicle, **changes)
        return self.submit(self.summary()["confirmation_token"])


@pytest.fixture
def new_intake(new_caller):
    return lambda: Intake(new_caller())


@pytest.fixture
def intake(new_intake):
    return new_intake()
