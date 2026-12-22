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
            **state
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

        return session_workflow.invoke(
            updates,
            config=session_config(session_id)
        )
