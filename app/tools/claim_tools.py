"""Phase 3 function tools: schemas, argument checks and handlers.

Handlers take facts such as the policy and customer from the session, never
from arguments. The registry has already checked the session, safety status
and workflow stage before a handler runs.
"""

import re
from datetime import date
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
)

from app.business import clock, identity_service, photo_service, policy_service
from app.business.claim_service import (
    ClaimRequest,
    create_claim,
    get_claims_for_policy,
    is_session_claim,
    prepare_summary,
)
from app.business.confirmation_service import invalidate_tokens
from app.business.database import read, transaction
from app.workflows.claim_workflow import (
    REQUIRED_ACCIDENT_FIELDS,
    missing_accident_fields,
)
from app.workflows.session_service import apply_verified_facts, public_view

INCIDENT_TYPES = [
    "collision",
    "single_vehicle",
    "hit_and_run",
    "parked_vehicle",
    "theft",
    "vandalism",
    "weather",
    "other",
]
CUSTOMER_RESPONSES = ["explicit_yes", "no", "ambiguous", "no_response"]


# ---------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------

def _clean(value):
    return " ".join(value.split()) if isinstance(value, str) else value


def _iso_date(value: str) -> str:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("expected YYYY-MM-DD")
    return date.fromisoformat(value).isoformat()


def _clock_time(value: str) -> str:
    if value != "unknown" and not re.fullmatch(
        r"([01][0-9]|2[0-3]):[0-5][0-9]", value
    ):
        raise ValueError("expected HH:MM or unknown")
    return value


def text(minimum: int, maximum: int):
    return Annotated[
        StrictStr,
        BeforeValidator(_clean),
        Field(min_length=minimum, max_length=maximum),
    ]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IdentityArguments(Arguments):
    policy_number: text(1, 40)
    date_of_birth: text(1, 20)
    zip_code: text(1, 20)


class VehicleArguments(Arguments):
    vehicle_ref: text(1, 20)


class AccidentArguments(Arguments):
    # The None defaults only mark a field as not sent. A null value sent
    # by the model is rejected.
    incident_date: Annotated[text(1, 10), AfterValidator(_iso_date)] = None
    incident_time: Annotated[text(1, 7), AfterValidator(_clock_time)] = None
    location: text(3, 200) = None
    incident_type: Literal[*INCIDENT_TYPES] = None
    description: text(3, 500) = None
    injuries_reported: StrictBool = None
    other_vehicle_involved: StrictBool = None
    vehicle_drivable: StrictBool = None
    police_report_number: text(1, 40) = None
    separate_accident: StrictBool = None


class NoArguments(Arguments):
    pass


class SubmitArguments(Arguments):
    confirmation_token: text(1, 100)
    customer_response: Literal[*CUSTOMER_RESPONSES]


class StatusArguments(Arguments):
    claim_number: text(1, 40) = None


# ---------------------------------------------------------------
# OpenAI Realtime schemas
# ---------------------------------------------------------------

def _tool(name, description, properties, required=()):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
    }


def _string(description, **extra):
    return {"type": "string", "description": description, **extra}


def _boolean(description):
    return {"type": "boolean", "description": description}


CLAIM_TOOL_SCHEMAS = [
    _tool(
        "verify_customer_identity",
        "Verify the customer after they have stated all three details. "
        "Never guess or fill in a missing detail.",
        {
            "policy_number": _string("Policy number, for example CC-123456."),
            "date_of_birth": _string(
                "Date of birth normalized to YYYY-MM-DD (convert natural "
                "spoken dates like 'April 12, 1985' before calling)."
            ),
            "zip_code": _string("Five-digit ZIP code."),
        },
        ["policy_number", "date_of_birth", "zip_code"],
    ),
    _tool(
        "select_insured_vehicle",
        "Record which insured vehicle was involved, using a vehicle_ref "
        "from the vehicles list in an earlier tool result.",
        {"vehicle_ref": _string("For example vehicle_1.")},
        ["vehicle_ref"],
    ),
    _tool(
        "record_accident_details",
        "Save or correct accident details the customer has stated. Send only "
        "details they gave. Any change requires a new claim summary.",
        {
            "incident_date": _string(
                "Accident date normalized to YYYY-MM-DD (convert natural "
                "spoken dates like 'yesterday' or 'December 23' before calling)."
            ),
            "incident_time": _string(
                "Local 24-hour time as HH:MM, or unknown if the customer "
                "does not know."
            ),
            "location": _string("Street, intersection or place, and city."),
            "incident_type": _string(
                "Kind of accident.", enum=INCIDENT_TYPES
            ),
            "description": _string("What happened, in one or two sentences."),
            "injuries_reported": _boolean("Whether anyone was injured."),
            "other_vehicle_involved": _boolean(
                "Whether another vehicle was involved."
            ),
            "vehicle_drivable": _boolean(
                "Whether the insured vehicle can be driven."
            ),
            "police_report_number": _string("Only if the customer has one."),
            "separate_accident": _boolean(
                "True only if the customer was told about a matching claim "
                "and said this was a different accident."
            ),
        },
    ),
    _tool(
        "get_claim_summary",
        "Get the exact summary to read aloud. Call it once, and again only "
        "after a detail or the vehicle changes.",
        {},
    ),
    _tool(
        "submit_claim",
        "Report how the customer answered after hearing the full summary. "
        "Never call this in the same turn as the question: wait until the "
        "customer has spoken. "
        "A claim is created only for explicit_yes. Silence, interruption, "
        "unrelated speech or an unclear answer is never explicit_yes.",
        {
            "customer_response": _string(
                "The customer's answer to the confirmation question.",
                enum=CUSTOMER_RESPONSES,
            ),
        },
        # The voice channel adds confirmation_token. The model never sees it.
        ["customer_response"],
    ),
    _tool(
        "get_claim_status",
        "Look up existing claims on the verified customer's policy and "
        "their current status. This never creates or changes a claim.",
        {
            "claim_number": _string(
                "Only if the customer gave one, for example CLM-123456."
            )
        },
    ),
]


# ---------------------------------------------------------------
# Results
# ---------------------------------------------------------------

def stage_context(state) -> dict:
    """Extra data the model needs to act on the current stage."""
    stage = state.get("stage")

    if stage == "vehicle_selection":
        with read() as connection:
            vehicles = policy_service.list_active_vehicles(
                connection, state["policy_id"]
            )
        return {
            "vehicles": [
                {"vehicle_ref": v["vehicle_ref"], "vehicle": v["vehicle"]}
                for v in vehicles
            ]
        }

    if stage == "accident_details":
        return {"missing_fields": missing_accident_fields(state)}

    if stage == "claim_created":
        return {"claim_number": state["claim_number"]}

    return {}


def succeeded(state, message=None, **data) -> dict:
    result = {"success": True, **public_view(state), **stage_context(state)}
    if message:
        result["message"] = message
    return {**result, **data}


def refused(state, code, error, **data) -> dict:
    """A business outcome the model should explain or correct."""
    return {
        "success": False,
        "code": code,
        "error": error,
        **public_view(state),
        **stage_context(state),
        **data,
    }


# What to say after creating a claim.
CLAIM_MESSAGES = {
    "submitted": "A new claim was created. Share the claim number.",
    "coverage_review": (
        "A new claim was created. Share the claim number. A representative will review the policy "
        "dates. Do not say or guess what the review will decide."
    ),
    "duplicate_review": (
        "A new claim was created. Share the claim number. A representative will check whether it "
        "relates to another report from the same day."
    ),
}

# How to say the current status of a claim that already exists. These state
# the recorded status and nothing about timing, progress or decisions.
STATUS_WORDS = {
    "submitted": "submitted",
    "in_progress": "in progress",
    "coverage_review": "under policy review by a representative",
    "duplicate_review": (
        "under review by a representative as a possible duplicate"
    ),
    "closed": "closed",
}


def status_statement(claim) -> str:
    return (
        f"The current status of existing claim {claim['claim_number']} is: "
        f"{STATUS_WORDS[claim['claim_status']]}."
    )


def _claim_request(session_id, state) -> ClaimRequest:
    return ClaimRequest(
        session_id=session_id,
        customer_id=state["customer_id"],
        policy_id=state["policy_id"],
        vehicle_id=state["vehicle_id"],
        accident=state["accident"],
    )


def _finish_with_claim(session_id, claim, message, outcome, **data) -> dict:
    state = apply_verified_facts(
        session_id, {"claim_number": claim["claim_number"]}
    )
    return succeeded(
        state, message, claim=claim, claim_outcome=outcome, **data
    )


def _already_submitted(session_id, claim) -> dict:
    return _finish_with_claim(
        session_id,
        claim,
        "This claim was already created earlier in this call and is "
        "unchanged. No other claim was created. Share the claim number. "
        "Refer any corrections to a representative.",
        "already_created_this_session",
        already_submitted=True,
    )


def _existing_duplicate(
    session_id, claim, *, unattached_photos: int = 0
) -> dict:
    message = (
        "This accident was already reported, so no new claim was created. "
        "Share the existing claim number and say its status_statement."
    )
    extra = {}
    if unattached_photos > 0:
        message += (
            " Photos uploaded on this call were not attached to the existing "
            "claim; a representative can help add them."
        )
        extra["unattached_photos"] = unattached_photos
    return _finish_with_claim(
        session_id,
        claim,
        message,
        "existing_duplicate_claim",
        existing_claim=True,
        status_statement=status_statement(claim),
        **extra,
    )


def _not_authorized(session_id) -> dict:
    state = apply_verified_facts(session_id, {"authorized": False})
    return refused(
        state, "not_authorized", "This request needs a representative."
    )


# ---------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------

def verify_customer_identity(session_id, state, arguments):
    identity = identity_service.normalize_identity(
        arguments.policy_number,
        arguments.date_of_birth,
        arguments.zip_code,
    )
    if identity is None:
        return refused(
            state,
            "invalid_identity_format",
            "Ask for the details again: a policy number with six digits, "
            "a full date of birth and a five-digit ZIP code.",
        )

    result = identity_service.verify_identity(session_id, identity)

    if result.status == "verified":
        state = apply_verified_facts(
            session_id,
            {
                "identity_status": "verified",
                "customer_id": result.customer_id,
                "policy_id": result.policy_id,
                "authorized": result.authorized,
            },
        )
        return succeeded(state, customer_first_name=result.first_name)

    failures = state.get("failed_attempts", 0) + 1
    locked = (
        result.status == "locked"
        or failures >= identity_service.MAX_SESSION_FAILURES
    )
    state = apply_verified_facts(
        session_id,
        {
            "failed_attempts": failures,
            "identity_status": "locked" if locked else "unverified",
        },
    )
    if locked:
        return refused(
            state,
            "verification_locked",
            "Identity could not be verified. A representative must help.",
        )
    return refused(
        state,
        "identity_not_verified",
        "The details could not be verified. Ask the customer to repeat all "
        "three. Do not suggest which one may be wrong.",
    )


def select_insured_vehicle(session_id, state, arguments):
    with transaction() as connection:
        vehicles = policy_service.list_active_vehicles(
            connection, state["policy_id"]
        )
        chosen = next(
            (
                v
                for v in vehicles
                if v["vehicle_ref"] == arguments.vehicle_ref
            ),
            None,
        )
        if chosen and chosen["vehicle_id"] != state.get("vehicle_id"):
            invalidate_tokens(connection, session_id)

    if chosen is None:
        return refused(
            state,
            "vehicle_not_found",
            "That vehicle is not on the list. Ask again, or refer the "
            "customer to a representative if it is missing.",
            vehicles=[
                {"vehicle_ref": v["vehicle_ref"], "vehicle": v["vehicle"]}
                for v in vehicles
            ],
        )

    state = apply_verified_facts(
        session_id, {"vehicle_id": chosen["vehicle_id"]}
    )
    return succeeded(state, vehicle=chosen["vehicle"])


def record_accident_details(session_id, state, arguments):
    updates = arguments.model_dump(exclude_unset=True)
    if not updates:
        return refused(state, "no_details", "No accident details were sent.")

    incident_date = updates.get("incident_date")
    if incident_date and date.fromisoformat(incident_date) > clock.today():
        return refused(
            state,
            "future_date",
            "The accident date is in the future. Ask for the date again.",
        )

    current = state.get("accident") or {}
    accident = {**current, **updates}
    facts = {"accident": accident}

    if accident.get("injuries_reported") and not current.get(
        "injuries_reported"
    ):
        facts["safety_recheck"] = True

    if accident != current:
        # Before the draft changes, so an old token can never outlive it.
        with transaction() as connection:
            invalidate_tokens(connection, session_id)

    state = apply_verified_facts(session_id, facts)
    return succeeded(state, recorded_fields=sorted(updates))


def get_claim_summary(session_id, state, arguments):
    summary = prepare_summary(_claim_request(session_id, state))

    if summary.outcome == "already_submitted":
        return _already_submitted(session_id, summary.existing)
    if summary.outcome == "not_authorized":
        return _not_authorized(session_id)

    message = (
        "Read the whole summary aloud, then ask the customer to answer yes "
        "or no to submitting it. Wait for their answer."
    )
    data = {}

    if summary.match == "same":
        number = summary.existing["claim_number"]
        data["matching_claim_number"] = number
        message = (
            f"Claim {number} already has the same vehicle, date, time and "
            "place. No new claim has been created. Ask whether this is the same accident. If it is, share "
            "that claim number and do not submit. If the customer says it "
            "is different, call record_accident_details with "
            "separate_accident set to true, then get a new summary."
        )
    elif summary.match == "uncertain":
        data["possible_duplicate"] = True
        message += (
            " Mention that a representative will compare it with another "
            "report from the same day."
        )

    if not summary.policy_in_force:
        data["policy_date_review"] = True
        message += (
            " Mention that a representative will review the policy dates. "
            "Do not say or guess what the review will decide."
        )

    accident = state["accident"]
    details = {
        field: accident[field]
        for field in (*REQUIRED_ACCIDENT_FIELDS, "police_report_number")
        if field in accident
    }
    return succeeded(
        state,
        message,
        summary={"vehicle": summary.vehicle, **details},
        confirmation_token=summary.token,
        **data,
    )


CONFIRMATION_ERRORS = {
    "confirmation_invalid": "The confirmation does not match this summary.",
    "confirmation_expired": "The confirmation has expired.",
    "confirmation_used": "The confirmation was already used.",
}


def submit_claim(session_id, state, arguments):
    if state.get("claim_number"):
        claims = get_claims_for_policy(
            state["policy_id"], state["customer_id"], state["claim_number"]
        )
        if not claims:
            return _not_authorized(session_id)
        if is_session_claim(session_id, state["claim_number"]):
            return _already_submitted(session_id, claims[0])
        return _existing_duplicate(
            session_id,
            claims[0],
            unattached_photos=photo_service.count_unattached_session_photos(
                session_id
            ),
        )

    if arguments.customer_response != "explicit_yes":
        if arguments.customer_response == "no":
            with transaction() as connection:
                invalidate_tokens(connection, session_id)
            error = (
                "No claim was created. Ask what should be corrected, or "
                "whether the customer wants to stop."
            )
            message = "Save any correction, then get and read a new summary."
        else:
            error = (
                "No claim was created. Ask the customer again for a clear "
                "yes or no."
            )
            # Replaces the stage message, which would ask for a new summary.
            message = "Do not get a new summary. Repeat the question and wait."
        return refused(state, "not_confirmed", error, message=message)

    submission = create_claim(
        _claim_request(session_id, state), arguments.confirmation_token
    )
    claim = submission.claim

    if submission.outcome == "created":
        return _finish_with_claim(
            session_id,
            claim,
            CLAIM_MESSAGES[claim["claim_status"]],
            "new_claim_created",
        )
    if submission.outcome == "already_submitted":
        return _already_submitted(session_id, claim)
    if submission.outcome == "same_accident":
        return _existing_duplicate(
            session_id,
            claim,
            unattached_photos=submission.unattached_photos,
        )
    if submission.outcome == "not_authorized":
        return _not_authorized(session_id)

    return refused(
        state,
        submission.outcome,
        CONFIRMATION_ERRORS[submission.outcome]
        + " No claim was created. Call get_claim_summary, read it again and "
        "ask for a new answer.",
    )


def get_claim_status(session_id, state, arguments):
    number = None
    if arguments.claim_number:
        digits = re.sub(r"[^0-9]", "", arguments.claim_number)
        number = f"CLM-{digits}"

    claims = get_claims_for_policy(
        state["policy_id"], state["customer_id"], number
    )
    if not claims:
        return refused(
            state,
            "claim_not_found",
            "No matching claim was found for this customer.",
        )
    return succeeded(
        state,
        "This was a lookup of existing claims. Nothing was created or "
        "changed. Say the status_statement for the claim the customer asked "
        "about. Do not add timing, next steps or any other detail.",
        claim_outcome="existing_claim_status",
        claims=[
            {**claim, "status_statement": status_statement(claim)}
            for claim in claims
        ],
    )
