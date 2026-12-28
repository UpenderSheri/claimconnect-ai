"""Receives browser-reported telemetry for the demonstration dashboard.

The browser could report anything, so these figures are not billing data.
Nothing here reads or changes the claim workflow, and nothing is logged,
stored on disk or sent to a model.
"""

import hashlib
from typing import Annotated, Literal, Union

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from app.metrics.collector import ConversationMetrics, MetricsStore
from app.metrics.pricing import load_pricing
from app.realtime_config import MODEL
from app.workflows.session_service import get_session

router = APIRouter(prefix="/metrics", tags=["Demo Metrics"])

store = MetricsStore()

EventId = Annotated[str, Field(min_length=1, max_length=200)]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Started(Event):
    type: Literal["started"]


class ResponseStarted(Event):
    type: Literal["response_started"]
    response_id: EventId


class ResponseFinished(Event):
    type: Literal["response_finished"]
    response_id: EventId
    status: Literal["completed", "cancelled", "failed", "incomplete"]
    # Only known token counts are read from this. The rest is dropped.
    usage: dict | None = None


class ToolStarted(Event):
    type: Literal["tool_started"]
    call_id: EventId


class ToolFinished(Event):
    type: Literal["tool_finished"]
    call_id: EventId
    success: bool
    claim_created: bool = False


class Ended(Event):
    type: Literal["ended"]


class EventBatch(BaseModel):
    events: list[
        Annotated[
            Union[
                Started, ResponseStarted, ResponseFinished,
                ToolStarted, ToolFinished, Ended,
            ],
            Field(discriminator="type"),
        ]
    ] = Field(min_length=1, max_length=50)


def _apply(metrics: ConversationMetrics, event) -> None:
    match event:
        case ResponseStarted():
            metrics.response_started(event.response_id)
        case ResponseFinished():
            metrics.response_finished(
                event.response_id, event.status, event.usage
            )
        case ToolStarted():
            metrics.tool_started(event.call_id)
        case ToolFinished():
            metrics.tool_finished(
                event.call_id, event.success, event.claim_created
            )
        case Ended():
            metrics.end()


@router.post("/events")
def record_events(
    batch: EventBatch,
    response: Response,
    x_workflow_session: str = Header(),
):
    response.headers["Cache-Control"] = "no-store"

    # The session ID grants access, so only its hash is kept.
    key = hashlib.sha256(x_workflow_session.encode()).hexdigest()

    with store.lock:
        metrics = store.get(key)

        if metrics is None and isinstance(batch.events[0], Started):
            try:
                get_session(x_workflow_session)
            except ValueError:
                pass
            else:
                metrics = store.start(
                    key,
                    lambda: ConversationMetrics(MODEL, load_pricing(MODEL)),
                )

        if metrics is None:
            raise HTTPException(
                status_code=404, detail="Conversation metrics not found"
            )

        for event in batch.events:
            _apply(metrics, event)
        return metrics.snapshot()


def record_vision_usage(
    session_id: str,
    *,
    call_id: str,
    model: str,
    status: str,
    usage: dict | None,
) -> dict | None:
    """Record one server-side Vision API call into the session's metrics.

    Best-effort: never interrupts or blocks photo upload if metrics are
    disabled or unavailable.
    """
    if store is None:
        return None

    key = hashlib.sha256(session_id.encode()).hexdigest()

    with store.lock:
        metrics = store.get(key)
        if metrics is None:
            try:
                get_session(session_id)
            except ValueError:
                return None
            metrics = store.start(
                key,
                lambda: ConversationMetrics(MODEL, load_pricing(MODEL)),
            )

        metrics.vision_finished(
            call_id=call_id,
            model=model,
            status=status,
            usage=usage,
            pricing=load_pricing(model),
        )
        return metrics.snapshot()
