"""Mid-call damage photo upload API for verified claim sessions.

Accepts raw image bytes (`image/jpeg`, `image/png`, `image/webp`) with an
`X-Workflow-Session` header, validates authorization, safety status, stage,
streaming body size, container structure, and dimensions, strips identifying
metadata (EXIF/GPS/XMP/IPTC/comments/PNG text chunks), atomically reserves
an upload slot before invoking Vision, records Vision token usage/cost into
session analytics, revalidates safety & stage under the session lock after
Vision completes, and stores the sanitized photo atomically.
"""

import logging
import sqlite3
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException, Request, Response

from app.api import metrics_api
from app.business import claim_service, photo_service, vision_service
from app.workflows import session_service

logger = logging.getLogger("uvicorn.error")

router = APIRouter(prefix="/workflow/photos", tags=["Claim Photos"])

PHOTO_ALLOWED_STAGES = frozenset(
    {
        "vehicle_selection",
        "accident_details",
        "claim_review",
        "claim_created",
    }
)

_ALLOWED_REQUEST_CONTENT_TYPES = frozenset(
    {
        "",
        "application/octet-stream",
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    }
)


def _require_photo_access(session_id: str, *, for_upload: bool = False) -> dict:
    try:
        state = session_service.get_session(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")

    if state.get("safety_status") == "unsafe":
        raise HTTPException(
            status_code=409,
            detail="Photo upload is paused during safety escalation.",
        )

    if state.get("safety_recheck"):
        raise HTTPException(
            status_code=409,
            detail="Photo upload is paused until safety is reconfirmed.",
        )

    if state.get("identity_status") != "verified":
        raise HTTPException(
            status_code=403,
            detail="Verify your identity before uploading accident photos.",
        )

    if not state.get("authorized") or not state.get("policy_id"):
        raise HTTPException(
            status_code=403,
            detail="This caller is not authorized to attach claim photos.",
        )

    stage = state.get("stage")
    if stage not in PHOTO_ALLOWED_STAGES:
        raise HTTPException(
            status_code=409,
            detail="Photo upload is only available during claim intake.",
        )

    if for_upload and stage == "claim_created":
        claim_number = state.get("claim_number")
        if not claim_number or not claim_service.is_session_claim(
            session_id, claim_number
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "This accident matched an existing claim, so photos "
                    "cannot be attached on this call."
                ),
            )

    return state


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Read request stream with a hard cap to prevent chunked-upload memory DoS."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        stripped = content_length.strip()
        if not stripped.isdigit():
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.")
        if int(stripped) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Photo is too large. Maximum size is 5 MB.",
            )

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Photo is too large. Maximum size is 5 MB.",
            )
        buf.extend(chunk)
    return bytes(buf)


@router.get("")
def list_photos(
    response: Response,
    x_workflow_session: str = Header(),
):
    response.headers["Cache-Control"] = "no-store"
    with session_service.lock:
        _require_photo_access(x_workflow_session, for_upload=False)
    photos = photo_service.list_session_photos(x_workflow_session)
    return {
        "photos": photos,
        "photo_count": len(photos),
        "max_photos": photo_service.MAX_PHOTOS_PER_SESSION,
    }


@router.post("")
async def upload_photo(
    request: Request,
    response: Response,
    x_workflow_session: str = Header(),
):
    response.headers["Cache-Control"] = "no-store"

    # 1. Pre-check session, safety, authorization, and stage under session lock.
    with session_service.lock:
        _require_photo_access(x_workflow_session, for_upload=True)

    # 2. Validate Content-Type header (if provided) and read bounded stream.
    raw_ct = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if raw_ct not in _ALLOWED_REQUEST_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Please upload a JPEG, PNG, or WebP photo.",
        )

    image_bytes = await _read_bounded_body(request, vision_service.MAX_PHOTO_BYTES)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Photo body is empty.")

    # 3. Validate image container/dimensions and strip EXIF/XMP/text metadata
    # BEFORE reserving a slot, calling Vision, or writing to disk.
    try:
        validated = vision_service.validate_and_strip_image(image_bytes)
    except vision_service.ImageValidationError as exc:
        raise HTTPException(status_code=415, detail=str(exc))

    # 4. Atomically reserve an upload slot in SQLite BEFORE calling Vision so
    # concurrent uploads cannot exceed MAX_PHOTOS_PER_SESSION or waste API cost.
    try:
        reservation_id = photo_service.reserve_photo_slot(x_workflow_session)
    except photo_service.PhotoLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except sqlite3.Error as exc:
        logger.error("Photo slot reservation DB error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Unable to save photo right now. Please try again.",
        )

    reservation_consumed = False
    try:
        # 5. Run Vision inspection outside the session lock (async network I/O).
        assessment = await vision_service.analyze_damage_photo(
            validated.sanitized_bytes, validated.content_type
        )

        # 6. Record Vision API token usage & cost in session analytics
        # (even if post-Vision safety revalidation later blocks saving).
        metrics_snapshot = None
        if assessment.vision_status is not None and assessment.vision_model:
            try:
                metrics_snapshot = metrics_api.record_vision_usage(
                    x_workflow_session,
                    call_id=assessment.vision_response_id or f"vision-{uuid4().hex}",
                    model=assessment.vision_model,
                    status=assessment.vision_status,
                    usage=assessment.vision_usage,
                )
            except Exception as exc:
                logger.warning(
                    "Vision metrics update skipped: %s", type(exc).__name__
                )

        # 7. Serialize with submit_claim & workflow tools under session_service.lock:
        # revalidate safety status, auth, and stage AFTER Vision finishes, then
        # save & link atomically inside SQLite.
        with session_service.lock:
            fresh_state = _require_photo_access(
                x_workflow_session, for_upload=True
            )
            try:
                photo = photo_service.save_session_photo(
                    session_id=x_workflow_session,
                    policy_id=fresh_state["policy_id"],
                    image_bytes=validated.sanitized_bytes,
                    content_type=validated.content_type,
                    assessment=assessment,
                    reservation_id=reservation_id,
                )
                reservation_consumed = True
            except photo_service.PhotoLimitError as exc:
                raise HTTPException(status_code=429, detail=str(exc))
            except sqlite3.Error as exc:
                logger.error("Photo upload DB error: %s", type(exc).__name__)
                raise HTTPException(
                    status_code=503,
                    detail="Unable to save photo right now. Please try again.",
                )
    finally:
        if not reservation_consumed:
            try:
                photo_service.release_photo_slot(reservation_id)
            except sqlite3.Error:
                pass

    logger.info(
        "photo_upload status=%s severity=%s count=%s metadata_stripped=%s",
        photo["analysis_status"],
        photo["severity_band"],
        photo["photo_count"],
        validated.metadata_stripped,
    )

    return {
        "success": True,
        "photo": photo,
        "agent_context": vision_service.format_agent_context(
            assessment,
            photo["photo_count"],
            linked_to_claim=photo["linked_claim_id"] is not None,
        ),
        "metrics": metrics_snapshot,
    }
