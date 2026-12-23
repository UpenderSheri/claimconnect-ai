"""New, duplicate and existing claims must be impossible to confuse."""

import json
import re

import pytest

from app.business import database
from app.main import build_instructions
from app.tools import claim_tools
from conftest import JAMES, MARIA

STATUSES = {
    "submitted": "submitted",
    "in_progress": "in progress",
    "coverage_review": "under policy review by a representative",
    "duplicate_review": (
        "under review by a representative as a possible duplicate"
    ),
    "closed": "closed",
}
SOUNDS_NEW = re.compile(r"new claim was created|was submitted", re.I)
INVENTED = re.compile(
    r"\b(days?|hours?|soon|shortly|adjuster|payment|paid|approved|denied)\b",
    re.I,
)


def test_new_claim_is_reported_as_new(intake):
    result = intake.file_claim()
    assert result["claim_outcome"] == "new_claim_created"
    assert "A new claim was created" in result["message"]


def test_retry_does_not_sound_like_a_second_claim(intake):
    intake.file_claim()
    result = intake.submit("again")
    assert result["claim_outcome"] == "already_created_this_session"
    assert "No other claim was created" in result["message"]


def test_duplicate_is_reported_as_existing_even_on_retry(new_intake):
    first = new_intake().file_claim()
    other = new_intake()
    other.to_review()
    summary = other.summary()
    assert "No new claim has been created" in summary["message"]

    for token in (summary["confirmation_token"], "again"):
        result = other.submit(token)
        assert result["claim_outcome"] == "existing_duplicate_claim"
        assert "no new claim was created" in result["message"]
        assert result["status_statement"] == (
            f"The current status of existing claim {first['claim_number']}"
            " is: submitted."
        )


@pytest.mark.parametrize(("status", "words"), STATUSES.items())
def test_lookup_states_the_recorded_status(intake, status, words):
    with database.transaction() as connection:
        connection.execute("UPDATE claims SET status = ?", (status,))
    intake.start(intent="claim_status")
    intake.verify(JAMES)

    result = intake.tool("get_claim_status")

    assert result["claim_outcome"] == "existing_claim_status"
    (claim,) = result["claims"]
    assert claim["claim_status"] == status
    assert claim["status_statement"] == (
        f"The current status of existing claim CLM-200001 is: {words}."
    )
    assert "Nothing was created or changed" in result["message"]
    assert not SOUNDS_NEW.search(json.dumps(result))
    assert not INVENTED.search(json.dumps(result["claims"]))


def test_every_database_status_has_wording(rows):
    (table,) = rows("SELECT sql FROM sqlite_master WHERE name = 'claims'")
    listed = re.search(r"status IN \((.*?)\)", table["sql"], re.S)[1]
    allowed = set(re.findall(r"'(\w+)'", listed))
    assert allowed == set(claim_tools.STATUS_WORDS) == set(STATUSES)


def test_lookup_of_several_claims_states_each_status(new_intake):
    new_intake().file_claim(MARIA)
    new_intake().file_claim(
        MARIA, incident_time="17:30", location="Oak Park Mall"
    )
    intake = new_intake()
    intake.start(intent="claim_status")
    intake.verify(MARIA)
    claims = intake.tool("get_claim_status")["claims"]
    assert len(claims) == 2
    for claim in claims:
        assert claim["claim_number"] in claim["status_statement"]


def test_lookup_changes_nothing(intake, rows):
    before = rows("SELECT * FROM claims")
    intake.start(intent="claim_status")
    intake.verify(JAMES)
    intake.tool("get_claim_status")
    assert rows("SELECT * FROM claims") == before


def test_instructions_separate_the_outcomes():
    text = " ".join(build_instructions().split())
    for rule in (
        "new_claim_created: say the new claim was created",
        "existing_duplicate_claim: say this accident was already reported",
        "Never say a claim was created, submitted or updated just now",
        "Always say the current status out loud",
        "say you do not have that information",
    ):
        assert rule in text
