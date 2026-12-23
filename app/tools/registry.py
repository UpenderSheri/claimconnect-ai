"""One entry point for every function tool, whatever the voice channel.

Order of checks: known tool, valid arguments, safety, workflow stage.
"""

import json
import logging
import sqlite3
from dataclasses import dataclass
from typing import Callable

from pydantic import ValidationError

from app.business.confirmation_service import invalidate_tokens
from app.business.database import transaction
from app.tools import claim_tools
from app.tools.workflow_tools import WORKFLOW_TOOL, execute_workflow_tool
from app.workflows import session_service

# Uvicorn already prints this logger, so no logging setup is needed.
logger = logging.getLogger("uvicorn.error")

TOOL_SCHEMAS = [WORKFLOW_TOOL, *claim_tools.CLAIM_TOOL_SCHEMAS]

INTAKE_STAGES = frozenset(
    {"vehicle_selection", "accident_details", "claim_review"}
)


@dataclass(frozen=True)
class ClaimTool:
    arguments: type[claim_tools.Arguments]
    handler: Callable
    stages: frozenset


CLAIM_TOOLS = {
    "verify_customer_identity": ClaimTool(
        claim_tools.IdentityArguments,
        claim_tools.verify_customer_identity,
        frozenset({"identity_verification"}),
    ),
    "select_insured_vehicle": ClaimTool(
        claim_tools.VehicleArguments,
        claim_tools.select_insured_vehicle,
        INTAKE_STAGES,
    ),
    "record_accident_details": ClaimTool(
        claim_tools.AccidentArguments,
        claim_tools.record_accident_details,
        INTAKE_STAGES,
    ),
    "get_claim_summary": ClaimTool(
        claim_tools.NoArguments,
        claim_tools.get_claim_summary,
        frozenset({"claim_review"}),
    ),
    "submit_claim": ClaimTool(
        claim_tools.SubmitArguments,
        claim_tools.submit_claim,
        frozenset({"claim_review", "claim_created"}),
    ),
    "get_claim_status": ClaimTool(
        claim_tools.StatusArguments,
        claim_tools.get_claim_status,
        frozenset({"claim_status"}),
    ),
}


def _invalid_arguments(tool, error=None):
    """Name only known fields. Never echo what was sent."""
    known = set(tool.arguments.model_fields)
    fields = sorted(
        {
            str(item["loc"][0])
            for item in (error.errors() if error else [])
            if item["loc"] and item["loc"][0] in known
        }
    )
    detail = "Invalid arguments"
    if fields:
        detail += ": " + ", ".join(fields)
    return {"success": False, "error": detail + "."}


def _update_workflow(session_id, name, arguments):
    before = session_service.get_session(session_id)

    try:
        intent = json.loads(arguments).get("intent")
    except (ValueError, TypeError, AttributeError):
        intent = None

    if (
        intent
        and intent != before.get("intent")
        and before.get("identity_status") == "verified"
    ):
        with transaction() as connection:
            invalidate_tokens(connection, session_id)

    result = execute_workflow_tool(session_id, name, arguments)
    if result["success"]:
        state = session_service.get_session(session_id)
        result.update(claim_tools.stage_context(state))
    return result


def _run_claim_tool(session_id, tool, arguments):
    try:
        parsed = tool.arguments.model_validate(json.loads(arguments))
    except ValidationError as error:
        return _invalid_arguments(tool, error)
    except (ValueError, TypeError, RecursionError):
        return _invalid_arguments(tool)

    state = session_service.get_session(session_id)

    if state.get("safety_status") == "unsafe":
        return claim_tools.refused(
            state,
            "safety_escalation",
            "Claim intake is paused for safety.",
        )

    if state.get("stage") not in tool.stages:
        return claim_tools.refused(
            state,
            "step_not_allowed",
            "This step is not available now. Follow next_action.",
        )

    return tool.handler(session_id, state, parsed)


def _log_outcome(tool_name, result):
    """Log fixed names only: no session, arguments, tokens or details."""
    logger.info(
        "tool=%s success=%s code=%s stage=%s",
        tool_name,
        result["success"],
        result.get("code", "-" if result["success"] else "invalid_request"),
        result.get("stage", "-"),
    )


def execute_tool(session_id, tool_name, arguments):
    result = _execute_tool(session_id, tool_name, arguments)
    known = tool_name == WORKFLOW_TOOL["name"] or tool_name in CLAIM_TOOLS
    _log_outcome(tool_name if known else "unknown", result)
    return result


def _execute_tool(session_id, tool_name, arguments):
    if tool_name != WORKFLOW_TOOL["name"] and tool_name not in CLAIM_TOOLS:
        return {"success": False, "error": "Unsupported tool."}

    # One call at a time: the state that was checked is the state used.
    with session_service.lock:
        try:
            if tool_name == WORKFLOW_TOOL["name"]:
                return _update_workflow(session_id, tool_name, arguments)
            return _run_claim_tool(
                session_id, CLAIM_TOOLS[tool_name], arguments
            )
        except sqlite3.Error as error:
            logger.error(
                "Tool %s failed: %s", tool_name, type(error).__name__
            )
            return {
                "success": False,
                "code": "temporary_error",
                "error": (
                    "The system could not complete this step. Do not say it "
                    "succeeded. Try the same step once more."
                ),
            }
