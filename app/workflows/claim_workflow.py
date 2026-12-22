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


# -----------------------------------------------
# Determine the customer workflow
# -----------------------------------------------

def route_request(state: ClaimState) -> str:

    if state.get("safety_status") == "unsafe":
        return "safety_escalation"

    intent = state.get("intent", "unknown")

    if intent == "new_claim":
        return "safety_check"

    if intent == "claim_status":
        return "existing_claim"

    if intent == "other":
        return "unsupported_request"

    return "clarify_request"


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


# -----------------------------------------------
# Build LangGraph
# -----------------------------------------------

def build_claim_workflow(checkpointer=None):

    graph = StateGraph(ClaimState)

    graph.add_node(
        "safety_check", assess_safety
    )

    graph.add_node(
        "safety_escalation", safety_escalation
    )

    graph.add_node(
        "existing_claim", existing_claim
    )

    graph.add_node(
        "unsupported_request", unsupported_request
    )

    graph.add_node(
        "clarify_request", clarify_request
    )

    graph.add_conditional_edges(
        START,
        route_request,
        {
            "safety_check": "safety_check",
            "safety_escalation": "safety_escalation",
            "existing_claim": "existing_claim",
            "unsupported_request": "unsupported_request",
            "clarify_request": "clarify_request"
        }
    )

    for node in [
        "safety_check",
        "safety_escalation",
        "existing_claim",
        "unsupported_request",
        "clarify_request"
    ]:
        graph.add_edge(node, END)

    return graph.compile(checkpointer=checkpointer)


claim_workflow = build_claim_workflow()
