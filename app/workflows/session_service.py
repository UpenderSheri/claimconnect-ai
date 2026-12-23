from uuid import uuid4
from threading import RLock

import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app.workflows.claim_workflow import build_claim_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = Path(
    os.environ.get(
        "CLAIMCONNECT_CHECKPOINT_DB",
        str(PROJECT_ROOT / ".data" / "claim_checkpoints.sqlite3")
    )
)

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

connection = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
    timeout=30
)

checkpointer = SqliteSaver(connection)
session_workflow = build_claim_workflow(
    checkpointer=checkpointer
)

lock = RLock()

# The only state fields that API callers may see.
PUBLIC_FIELDS = (
    "intent",
    "safety_status",
    "stage",
    "next_action",
    "message"
)

# Facts established by server-side checks, never by tool arguments.
VERIFIED_FACTS = {
    "safety_recheck",
    "identity_status",
    "failed_attempts",
    "customer_id",
    "policy_id",
    "authorized",
    "vehicle_id",
    "accident",
    "claim_number"
}


def public_view(state):
    return {
        field: state[field]
        for field in PUBLIC_FIELDS
        if field in state
    }


def session_config(session_id):
    return {
        "configurable": {
            "thread_id": session_id
        }
    }


def create_session():
    with lock:
        session_id = str(uuid4())

        state = session_workflow.invoke(
            {
                "intent": "unknown",
                "safety_status": "unknown"
            },
            config=session_config(session_id)
        )

        return {
            "session_id": session_id,
            **public_view(state)
        }


def get_session(session_id):
    with lock:
        snapshot = session_workflow.get_state(
            session_config(session_id)
        )

        if not snapshot.values:
            raise ValueError("Session not found.")

        return dict(snapshot.values)


def update_session(session_id, updates):
    with lock:
        current = get_session(session_id)

        allowed = {
            "intent": {
                "unknown",
                "new_claim",
                "claim_status",
                "other"
            },
            "safety_status": {
                "unknown",
                "safe",
                "unsafe"
            }
        }

        for key, value in updates.items():
            if key not in allowed or value not in allowed[key]:
                raise ValueError(f"Invalid update: {key}")

        if current.get("safety_status") == "unsafe":
            updates = {
                **updates,
                "safety_status": "unsafe"
            }

        if updates.get("safety_status") == "safe":
            updates = {**updates, "safety_recheck": False}

        return session_workflow.invoke(
            updates,
            config=session_config(session_id)
        )


def apply_verified_facts(session_id, facts):
    """Store facts that server code has checked, then re-run the graph.

    Tool arguments must never be passed here directly.
    """
    with lock:
        get_session(session_id)

        unknown = set(facts) - VERIFIED_FACTS
        if unknown:
            raise ValueError(f"Invalid facts: {sorted(unknown)}")

        return session_workflow.invoke(
            facts,
            config=session_config(session_id)
        )
