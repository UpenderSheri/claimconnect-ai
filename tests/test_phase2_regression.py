"""Permanent baseline for Phase 1 and Phase 2 backend behaviour.

These tests were first run against the unmodified Phase 2 source. Later
phases must keep them passing without editing them.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from app.tools.workflow_tools import WORKFLOW_TOOL
from app.workflows import session_service
from app.workflows.claim_workflow import build_claim_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STATE_FIELDS = {"intent", "safety_status", "stage", "next_action", "message"}

UNDERSTAND_INTENT = ("understand_intent", "clarify_intent")
SAFETY_CHECK = ("safety_check", "ask_safety_question")
ESCALATION = ("safety_escalation", "prioritize_emergency")
IDENTITY = ("identity_verification", "collect_identity")
UNSUPPORTED = ("unsupported_request", "redirect_customer")


def step(result):
    return result["stage"], result["next_action"]


# ---------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------

def test_new_session_starts_with_unknown_facts(caller):
    assert set(caller.created) == STATE_FIELDS | {"session_id"}
    assert caller.created["intent"] == "unknown"
    assert caller.created["safety_status"] == "unknown"
    assert step(caller.created) == UNDERSTAND_INTENT


def test_state_endpoint_returns_only_public_fields(caller):
    state = caller.state()

    assert set(state) == STATE_FIELDS
    assert state == {
        key: value
        for key, value in caller.created.items()
        if key != "session_id"
    }


def test_sessions_are_isolated(new_caller):
    first, second = new_caller(), new_caller()
    assert first.session_id != second.session_id

    first.update(intent="new_claim", safety_status="unsafe")

    assert step(first.state()) == ESCALATION
    assert second.state()["safety_status"] == "unknown"
    assert step(second.state()) == UNDERSTAND_INTENT


def test_unknown_session_returns_404(client):
    headers = {"X-Workflow-Session": "not-a-session"}

    state = client.get("/workflow/state", headers=headers)
    tool = client.post(
        "/workflow/tool",
        headers=headers,
        json={
            "tool_name": "update_claim_workflow",
            "arguments": '{"intent": "new_claim"}',
        },
    )

    assert state.status_code == 404
    assert tool.status_code == 404
    assert tool.json() == {"detail": "Session not found"}


def test_missing_session_header_returns_422(client):
    assert client.get("/workflow/state").status_code == 422
    assert client.post(
        "/workflow/tool",
        json={"tool_name": "update_claim_workflow", "arguments": "{}"},
    ).status_code == 422


def test_workflow_responses_are_not_cached(client, caller):
    responses = [
        client.post("/workflow/sessions"),
        client.get("/workflow/state", headers=caller.headers),
        caller.raw_tool('{"intent": "new_claim"}'),
    ]
    assert [r.headers["cache-control"] for r in responses] == ["no-store"] * 3


# ---------------------------------------------------------------
# Workflow routing
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        ({"intent": "new_claim"}, SAFETY_CHECK),
        ({"intent": "claim_status"}, IDENTITY),
        ({"intent": "other"}, UNSUPPORTED),
        ({"safety_status": "safe"}, UNDERSTAND_INTENT),
        ({"safety_status": "unsafe"}, ESCALATION),
        ({"intent": "new_claim", "safety_status": "safe"}, IDENTITY),
        ({"intent": "claim_status", "safety_status": "safe"}, IDENTITY),
        ({"intent": "other", "safety_status": "safe"}, UNSUPPORTED),
        ({"intent": "new_claim", "safety_status": "unsafe"}, ESCALATION),
        ({"intent": "claim_status", "safety_status": "unsafe"}, ESCALATION),
        ({"intent": "other", "safety_status": "unsafe"}, ESCALATION),
    ],
)
def test_facts_route_to_expected_stage(caller, facts, expected):
    result = caller.update(**facts)

    assert result["success"] is True
    assert set(result) == STATE_FIELDS | {"success"}
    assert step(result) == expected
    assert result["message"]
    assert step(caller.state()) == expected


def test_new_claim_progresses_one_fact_at_a_time(caller):
    assert step(caller.update(intent="new_claim")) == SAFETY_CHECK

    result = caller.update(safety_status="safe")

    assert result["intent"] == "new_claim"
    assert step(result) == IDENTITY


def test_switching_to_new_claim_still_requires_safety_check(caller):
    assert step(caller.update(intent="claim_status")) == IDENTITY
    assert step(caller.update(intent="new_claim")) == SAFETY_CHECK


def test_unsupported_request_can_become_a_claim(caller):
    assert step(caller.update(intent="other")) == UNSUPPORTED
    assert step(caller.update(intent="new_claim")) == SAFETY_CHECK


# ---------------------------------------------------------------
# Permanent safety escalation
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "later_update",
    [
        {"safety_status": "safe"},
        {"intent": "new_claim"},
        {"intent": "claim_status"},
        {"intent": "other"},
        {"intent": "new_claim", "safety_status": "safe"},
    ],
)
def test_unsafe_cannot_be_cleared(caller, later_update):
    caller.update(intent="new_claim", safety_status="unsafe")

    result = caller.update(**later_update)

    assert result["safety_status"] == "unsafe"
    assert step(result) == ESCALATION
    assert caller.state()["safety_status"] == "unsafe"


def test_safe_caller_can_become_unsafe(caller):
    caller.update(intent="new_claim", safety_status="safe")
    assert step(caller.update(safety_status="unsafe")) == ESCALATION


def test_escalation_message_pauses_intake(caller):
    message = caller.update(safety_status="unsafe")["message"]
    assert "emergency services" in message
    assert "Pause claim intake" in message


# ---------------------------------------------------------------
# Unauthorized and invalid changes
# ---------------------------------------------------------------

@pytest.mark.parametrize(
    "arguments",
    [
        {"stage": "claim_created"},
        {"next_action": "create_claim"},
        {"message": "Claim approved"},
        {"identity_status": "verified"},
        {"intent": "new_claim", "stage": "claim_created"},
        {"intent": "approve_claim"},
        {"intent": "unknown"},
        {"safety_status": "unknown"},
        {"safety_status": True},
        {"intent": None},
        {"intent": ["new_claim"]},
    ],
)
def test_unauthorized_updates_are_rejected(caller, arguments):
    before = caller.state()

    response = caller.raw_tool(json.dumps(arguments))

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid workflow update."}
    assert caller.state() == before


@pytest.mark.parametrize(
    ("arguments", "detail"),
    [
        ("{}", "Invalid or empty arguments."),
        ("[]", "Invalid or empty arguments."),
        ('"new_claim"', "Invalid or empty arguments."),
        ("null", "Invalid or empty arguments."),
        ("", "Invalid arguments or session."),
        ("{not json", "Invalid arguments or session."),
    ],
)
def test_malformed_arguments_are_rejected(caller, arguments, detail):
    before = caller.state()

    response = caller.raw_tool(arguments)

    assert response.status_code == 400
    assert response.json() == {"detail": detail}
    assert caller.state() == before


def test_unknown_tool_is_rejected(caller):
    before = caller.state()

    response = caller.raw_tool('{"intent": "new_claim"}', "approve_claim")

    assert response.status_code == 400
    assert response.json() == {"detail": "Unsupported tool."}
    assert caller.state() == before


@pytest.mark.parametrize(
    "body",
    [
        {"tool_name": "x" * 101, "arguments": "{}"},
        {"tool_name": "update_claim_workflow", "arguments": "x" * 4001},
        {"tool_name": "update_claim_workflow", "arguments": {}},
        {"tool_name": "update_claim_workflow"},
    ],
)
def test_invalid_request_body_returns_422(client, caller, body):
    response = client.post(
        "/workflow/tool", headers=caller.headers, json=body
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "updates", [{"stage": "claim_created"}, {"intent": "approve_claim"}]
)
def test_session_service_rejects_untrusted_updates(caller, updates):
    with pytest.raises(ValueError):
        session_service.update_session(caller.session_id, updates)


# ---------------------------------------------------------------
# Graph and checkpoint persistence
# ---------------------------------------------------------------

def test_graph_runs_without_a_checkpointer():
    result = build_claim_workflow().invoke(
        {"intent": "new_claim", "safety_status": "safe"}
    )
    assert step(result) == IDENTITY


def run_in_new_process(database, code, *args):
    completed = subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=PROJECT_ROOT,
        env={**os.environ, "CLAIMCONNECT_CHECKPOINT_DB": str(database)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_state_and_escalation_survive_restart(tmp_path):
    database = tmp_path / "restart.sqlite3"

    created = run_in_new_process(
        database,
        "import json\n"
        "from app.workflows import session_service as s\n"
        "ids = [s.create_session()['session_id'] for _ in range(2)]\n"
        "s.update_session(ids[0],"
        " {'intent': 'new_claim', 'safety_status': 'safe'})\n"
        "s.update_session(ids[1], {'safety_status': 'unsafe'})\n"
        "print(json.dumps(ids))\n",
    )
    safe, still_unsafe = run_in_new_process(
        database,
        "import json, sys\n"
        "from app.workflows import session_service as s\n"
        "print(json.dumps([s.get_session(sys.argv[1]),"
        " s.update_session(sys.argv[2], {'safety_status': 'safe'})]))\n",
        *created,
    )

    assert safe["intent"] == "new_claim"
    assert step(safe) == IDENTITY
    assert still_unsafe["safety_status"] == "unsafe"
    assert step(still_unsafe) == ESCALATION


# ---------------------------------------------------------------
# Application endpoints and OpenAI Realtime session
# ---------------------------------------------------------------

def test_root_and_health(client, monkeypatch):
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["application"] == "ClaimConnect AI"
    assert root.json()["status"] == "running"

    health = client.get("/health").json()
    assert health["status"] == "healthy"
    assert health["openai_configured"] is False

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    health = client.get("/health")
    assert health.json()["openai_configured"] is True
    assert "test-key-not-real" not in health.text


def test_voice_page_keeps_its_backend_contract(client):
    response = client.get("/voice")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for contract in (
        '"/workflow/sessions"',
        '"/workflow/tool"',
        '"/session"',
        '"X-Workflow-Session"',
        '"oai-events"',
        "function_call_output",
    ):
        assert contract in response.text


@pytest.fixture
def openai_api(monkeypatch):
    """Replace OpenAI with an in-process fake and record its requests."""
    real_client = httpx.AsyncClient
    fake = {"requests": [], "reply": httpx.Response(201, text="v=0\r\nanswer")}

    def handle(request):
        fake["requests"].append(request)
        if isinstance(fake["reply"], Exception):
            raise fake["reply"]
        return fake["reply"]

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(
        "app.main.httpx.AsyncClient",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(handle), **kwargs
        ),
    )
    return fake


def sent_session_config(request):
    body = request.content.decode()
    section = body.split('name="session"', 1)[1]
    start = section.index("{")
    return json.JSONDecoder().raw_decode(section[start:])[0]


def test_realtime_session_returns_sdp_answer(client, openai_api):
    response = client.post("/session", content="v=0\r\noffer")

    assert response.status_code == 200
    assert response.text == "v=0\r\nanswer"
    assert response.headers["content-type"].startswith("application/sdp")
    assert response.headers["cache-control"] == "no-store"
    assert "test-key-not-real" not in response.text

    (request,) = openai_api["requests"]
    assert str(request.url) == "https://api.openai.com/v1/realtime/calls"
    assert request.headers["authorization"] == "Bearer test-key-not-real"
    assert "v=0\r\noffer" in request.content.decode()


def test_realtime_session_registers_workflow_tool(client, openai_api):
    client.post("/session", content="v=0\r\noffer")
    config = sent_session_config(openai_api["requests"][0])

    assert config["type"] == "realtime"
    assert config["tool_choice"] == "auto"
    assert WORKFLOW_TOOL in config["tools"]

    parameters = WORKFLOW_TOOL["parameters"]
    assert parameters["additionalProperties"] is False
    assert set(parameters["properties"]) == {"intent", "safety_status"}

    instructions = " ".join(config["instructions"].split())
    assert "Never assume that a customer is safe." in instructions


def test_realtime_session_requires_api_key(client):
    response = client.post("/session", content="v=0\r\noffer")
    assert response.status_code == 500
    assert response.json() == {"detail": "OpenAI API key is missing"}


def test_realtime_session_rejects_invalid_sdp(client, openai_api):
    response = client.post("/session", content="not an offer")
    assert response.status_code == 400
    assert openai_api["requests"] == []


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (
            httpx.Response(401, text="private upstream detail"),
            "OpenAI session error: 401",
        ),
        (
            httpx.ConnectError("private network detail"),
            "Unable to connect to OpenAI",
        ),
    ],
)
def test_realtime_failures_are_safe(client, openai_api, reply, detail):
    openai_api["reply"] = reply

    response = client.post("/session", content="v=0\r\noffer")

    assert response.status_code == 502
    assert response.json() == {"detail": detail}
