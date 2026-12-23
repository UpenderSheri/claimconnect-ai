"""Shared test setup.

The application opens its checkpoint database when it is imported, so the
environment must be redirected here, before any test imports `app`.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import pytest

TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="claimconnect-tests-"))

os.environ["CLAIMCONNECT_CHECKPOINT_DB"] = str(
    TEST_DATA_DIR / "checkpoints.sqlite3"
)
os.environ["CLAIMCONNECT_BUSINESS_DB"] = str(
    TEST_DATA_DIR / "business.sqlite3"
)

# Tests never use a real key and never send traces to another service.
os.environ.pop("OPENAI_API_KEY", None)
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.workflows import session_service  # noqa: E402


def pytest_sessionfinish(session, exitstatus):
    session_service.connection.close()
    shutil.rmtree(TEST_DATA_DIR, ignore_errors=True)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


class WorkflowCaller:
    """Drives one workflow session through the public HTTP API."""

    def __init__(self, client):
        self.client = client
        response = client.post("/workflow/sessions")
        assert response.status_code == 200
        self.created = response.json()
        self.session_id = self.created["session_id"]
        self.headers = {"X-Workflow-Session": self.session_id}

    def raw_tool(self, arguments, tool_name="update_claim_workflow"):
        return self.client.post(
            "/workflow/tool",
            headers=self.headers,
            json={"tool_name": tool_name, "arguments": arguments},
        )

    def update(self, **arguments):
        response = self.raw_tool(json.dumps(arguments))
        assert response.status_code == 200, response.text
        return response.json()

    def state(self):
        response = self.client.get("/workflow/state", headers=self.headers)
        assert response.status_code == 200
        return response.json()


@pytest.fixture
def new_caller(client):
    return lambda: WorkflowCaller(client)


@pytest.fixture
def caller(new_caller):
    return new_caller()
