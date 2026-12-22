import json

from app.workflows.session_service import update_session


WORKFLOW_TOOL = {
    "type": "function",
    "name": "update_claim_workflow",
    "description": (
        "Update the insurance claim workflow when "
        "the customer explicitly states their intent "
        "or safety status. Returns the next required "
        "business action. Never guess safety status."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": [
                    "new_claim",
                    "claim_status",
                    "other"
                ]
            },
            "safety_status": {
                "type": "string",
                "enum": [
                    "safe",
                    "unsafe"
                ]
            }
        },
        "additionalProperties": False
    }
}


def execute_workflow_tool(
    session_id,
    tool_name,
    arguments
):
    if tool_name != "update_claim_workflow":
        return {
            "success": False,
            "error": "Unsupported tool."
        }

    try:
        updates = json.loads(arguments)

        if not isinstance(updates, dict) or not updates:
            return {
                "success": False,
                "error": "Invalid or empty arguments."
            }

        allowed = {
            "intent": {
                "new_claim",
                "claim_status",
                "other"
            },
            "safety_status": {
                "safe",
                "unsafe"
            }
        }

        for key, value in updates.items():
            if (
                key not in allowed
                or not isinstance(value, str)
                or value not in allowed[key]
            ):
                return {
                    "success": False,
                    "error": "Invalid workflow update."
                }

        state = update_session(
            session_id,
            updates
        )

        return {
            "success": True,
            "intent": state.get("intent"),
            "safety_status": state.get("safety_status"),
            "stage": state.get("stage"),
            "next_action": state.get("next_action"),
            "message": state.get("message")
        }

    except (ValueError, TypeError):
        return {
            "success": False,
            "error": "Invalid arguments or session."
        }
