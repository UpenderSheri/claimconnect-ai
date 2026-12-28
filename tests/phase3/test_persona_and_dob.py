"""Tests for natural persona instructions, voice configuration, and spoken DOB parsing."""

import json
import pytest
import httpx

from app.business.identity_service import normalize_identity
from app.main import build_instructions
from app.realtime_config import DEFAULT_VOICE, configured_voice
from tests.phase3.conftest import MARIA


def test_persona_instructions_enforce_natural_delivery():
    text = " ".join(build_instructions().split())
    assert "Never sound like a form-reading bot" in text
    assert "internal guidance, not a script to read verbatim" in text
    assert 'Never ask the customer for a specific date format like "year month day"' in text
    assert "Call every tool silently with ZERO spoken preamble beforehand." in text
    assert "anything else you can help with today" in text


def test_configured_voice_defaults_and_validates(monkeypatch):
    monkeypatch.delenv("CLAIMCONNECT_VOICE", raising=False)
    assert configured_voice() == DEFAULT_VOICE == "marin"

    monkeypatch.setenv("CLAIMCONNECT_VOICE", "coral")
    assert configured_voice() == "coral"

    monkeypatch.setenv("CLAIMCONNECT_VOICE", "  SAGE  ")
    assert configured_voice() == "sage"

    monkeypatch.setenv("CLAIMCONNECT_VOICE", "not-a-real-voice")
    assert configured_voice() == DEFAULT_VOICE


def test_realtime_session_uses_configured_voice(client, monkeypatch):
    captured = []
    real_client = httpx.AsyncClient

    def handle(request):
        captured.append(request)
        return httpx.Response(201, text="v=0\r\nanswer")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("CLAIMCONNECT_VOICE", "coral")
    monkeypatch.setattr(
        "app.main.httpx.AsyncClient",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(handle), **kwargs
        ),
    )

    response = client.post("/session", content="v=0\r\noffer")
    assert response.status_code == 200
    body = captured[0].content.decode()
    section = body.split('name="session"', 1)[1]
    config = json.JSONDecoder().raw_decode(section[section.index("{"):])[0]
    assert config["audio"]["output"]["voice"] == "coral"


@pytest.mark.parametrize(
    "spoken_dob",
    [
        "1985-04-12",
        "April 12, 1985",
        "April 12th, 1985",
        "Apr 12 1985",
        "12 April 1985",
        "12th Apr, 1985",
        "1985 April 12",
        "1985 April 12th",
    ],
)
def test_spoken_named_month_dob_formats_normalize(spoken_dob):
    identity = normalize_identity("CC-100001", spoken_dob, "60601")
    assert identity is not None
    assert (
        identity.policy_number,
        identity.date_of_birth,
        identity.zip_code,
    ) == MARIA


@pytest.mark.parametrize(
    "bad_dob",
    [
        "04/12/1985",
        "12/04/1985",
        "February 30, 1985",
        "April 12",
        "yesterday",
    ],
)
def test_ambiguous_or_invalid_dob_still_rejected(bad_dob):
    assert normalize_identity("CC-100001", bad_dob, "60601") is None


def test_verify_identity_api_accepts_spoken_month_dob(intake):
    intake.start()
    result = intake.tool(
        "verify_customer_identity",
        policy_number="CC-100001",
        date_of_birth="April 12th, 1985",
        zip_code="60601",
    )
    assert result["success"] is True
    assert result["customer_first_name"] == "Maria"
