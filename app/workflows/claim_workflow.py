from typing_extensions import TypedDict
from typing import Literal

from langgraph.graph import StateGraph, START, END


# -----------------------------------------------
# Shared conversation state
# -----------------------------------------------

class ClaimState(TypedDict, total=False):

    intent: Literal[
        "unknown",
        "new_claim",
        "claim_status",
        "other"
    ]

    safety_status: Literal[
        "unknown",
        "safe",
        "unsafe"
    ]

    stage: str
    next_action: str
    message: str

    # Phase 3 facts. Only server code writes these, and Phase 2
    # checkpoints do not have them, so always read them with .get().
    safety_recheck: bool
    identity_status: Literal["unverified", "verified", "locked"]
    failed_attempts: int
    customer_id: int
    policy_id: int
    authorized: bool
    vehicle_id: int
    accident: dict
    claim_number: str


REQUIRED_ACCIDENT_FIELDS = (
    "incident_date",
    "incident_time",
    "location",
    "incident_type",
    "description",
    "injuries_reported",
    "other_vehicle_involved",
    "vehicle_drivable"
)


def missing_accident_fields(state: ClaimState) -> list[str]:

    accident = state.get("accident") or {}

    return [
        field for field in REQUIRED_ACCIDENT_FIELDS
        if field not in accident
    ]


# -----------------------------------------------
# Determine the customer workflow
# -----------------------------------------------

def route_request(state: ClaimState) -> str:

    if state.get("safety_status") == "unsafe":
        return "safety_escalation"

    # A pending recheck applies to every intent, so that changing
    # the request cannot be used to skip it.
    if state.get("safety_recheck"):
        return "safety_recheck"

    intent = state.get("intent", "unknown")

    if intent == "other":
        return "unsupported_request"

    if intent not in ("new_claim", "claim_status"):
        return "clarify_request"

    if (
        intent == "new_claim"
        and state.get("safety_status") != "safe"
    ):
        return "safety_check"

    identity = state.get("identity_status", "unverified")

    if identity == "locked":
        return "verification_locked"

    if identity != "verified":
        if intent == "claim_status":
            return "existing_claim"
        return "safety_check"

    if not state.get("authorized"):
        return "not_authorized"

    if intent == "claim_status":
        return "claim_status"

    if state.get("claim_number"):
        return "claim_created"

    if not state.get("vehicle_id"):
        return "vehicle_selection"

    if missing_accident_fields(state):
        return "accident_details"

    return "claim_review"


# -----------------------------------------------
# Business workflow nodes
# -----------------------------------------------

def assess_safety(state: ClaimState):

    if state.get("safety_status") == "safe":
        return {
            "stage": "identity_verification",
            "next_action": "collect_identity",
            "message": (
                "Ask for the customer's details "
                "to verify their identity."
            )
        }

    return {
        "stage": "safety_check",
        "next_action": "ask_safety_question",
        "message": (
            "Ask whether anyone is injured "
            "or in immediate danger."
        )
    }


def safety_escalation(state: ClaimState):

    return {
        "stage": "safety_escalation",
        "next_action": "prioritize_emergency",
        "message": (
            "Prioritize immediate safety. "
            "If anyone is injured or in immediate "
            "danger, advise contacting emergency "
            "services. Pause claim intake."
        )
    }


def existing_claim(state: ClaimState):

    return {
        "stage": "identity_verification",
        "next_action": "collect_identity",
        "message": (
            "Verify the customer's identity "
            "before retrieving an existing claim."
        )
    }


def unsupported_request(state: ClaimState):

    return {
        "stage": "unsupported_request",
        "next_action": "redirect_customer",
        "message": (
            "Explain that this assistant handles "
            "new insurance claims and claim status."
        )
    }


def clarify_request(state: ClaimState):

    return {
        "stage": "understand_intent",
        "next_action": "clarify_intent",
        "message": (
            "Ask whether the customer wants to "
            "report a new claim or check an "
            "existing claim."
        )
    }


def safety_recheck(state: ClaimState):

    return {
        "stage": "safety_check",
        "next_action": "ask_safety_question",
        "message": (
            "An injury was reported. Ask whether anyone "
            "still needs urgent help or is in immediate "
            "danger, then update the safety status."
        )
    }


def verification_locked(state: ClaimState):

    return {
        "stage": "human_handoff",
        "next_action": "refer_to_representative",
        "message": (
            "Identity could not be verified on this call. "
            "Explain that a representative must help. "
            "Do not try again or share any information."
        )
    }


def not_authorized(state: ClaimState):

    return {
        "stage": "human_handoff",
        "next_action": "refer_to_representative",
        "message": (
            "This customer is not permitted to manage "
            "claims on this policy. Refer them to a "
            "representative. Do not share policy, "
            "vehicle or claim information."
        )
    }


def claim_status(state: ClaimState):

    return {
        "stage": "claim_status",
        "next_action": "look_up_claim_status",
        "message": (
            "Call get_claim_status and tell the "
            "customer the status it returns."
        )
    }


def claim_created(state: ClaimState):

    return {
        "stage": "claim_created",
        "next_action": "share_claim_number",
        "message": (
            "The claim is already recorded and cannot be "
            "changed on this call. Share its claim number. "
            "Refer corrections to a representative."
        )
    }


def vehicle_selection(state: ClaimState):

    return {
        "stage": "vehicle_selection",
        "next_action": "select_vehicle",
        "message": (
            "Ask which listed vehicle was involved. "
            "If it is not listed, refer the customer "
            "to a representative."
        )
    }


def accident_details(state: ClaimState):

    return {
        "stage": "accident_details",
        "next_action": "collect_accident_details",
        "message": (
            "Ask for the missing accident details, "
            "one question at a time."
        )
    }


def claim_review(state: ClaimState):

    return {
        "stage": "claim_review",
        "next_action": "confirm_claim",
        "message": (
            "Call get_claim_summary, read the summary "
            "aloud and ask for a clear yes or no."
        )
    }


# -----------------------------------------------
# Build LangGraph
# -----------------------------------------------

WORKFLOW_NODES = {
    "safety_check": assess_safety,
    "safety_escalation": safety_escalation,
    "existing_claim": existing_claim,
    "unsupported_request": unsupported_request,
    "clarify_request": clarify_request,
    "safety_recheck": safety_recheck,
    "verification_locked": verification_locked,
    "not_authorized": not_authorized,
    "claim_status": claim_status,
    "claim_created": claim_created,
    "vehicle_selection": vehicle_selection,
    "accident_details": accident_details,
    "claim_review": claim_review
}

def build_claim_workflow(checkpointer=None):

    graph = StateGraph(ClaimState)

    for name, node in WORKFLOW_NODES.items():
        graph.add_node(name, node)
        graph.add_edge(name, END)

    graph.add_conditional_edges(
        START,
        route_request,
        {name: name for name in WORKFLOW_NODES}
    )

    return graph.compile(checkpointer=checkpointer)


claim_workflow = build_claim_workflow()
