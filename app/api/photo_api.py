"""Mid-call damage photo upload API for verified claim sessions.

Accepts raw image bytes (`image/jpeg`, `image/png`, `image/webp`) with an
`X-Workflow-Session` header — no multipart dependency required — validates
authorization, safety status, stage, file size, and magic bytes, then runs
observable-only Vision inspection and stores the photo atomically.
"""

import logging
import sqlite3

from fastapi import APIRouter, Header, HTTPException, Request, Response

from app.business import photo_service, vision_service
from app.workflows.session_service import get_session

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


def _require_photo_access(session_id: str) -> dict:
    try:
        state = get_session(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")

    if state.get("safety_status") == "unsafe":
        raise HTTPException(
            status_code=409,
            detail="Photo upload is paused during safety escalation.",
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

    if state.get("stage") not in PHOTO_ALLOWED_STAGES:
        raise HTTPException(
            status_code=409,
            detail="Photo upload is only available during claim intake.",
        )

    return state


@router.get("")
def list_photos(
    response: Response,
    x_workflow_session: str = Header(),
):
    response.headers["Cache-Control"] = "no-store"
    _require_photo_access(x_workflow_session)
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
    state = _require_photo_access(x_workflow_session)

    if (
        photo_service.count_session_photos(x_workflow_session)
        >= photo_service.MAX_PHOTOS_PER_SESSION
    ):
        raise HTTPException(
            status_code=429,
            detail=(
                f"Maximum of {photo_service.MAX_PHOTOS_PER_SESSION} photos "
                "already attached to this call."
            ),
        )

    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit():
        if int(content_length) > vision_service.MAX_PHOTO_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Photo is too large. Maximum size is 5 MB.",
            )

    image_bytes = await request.body()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Photo body is empty.")

    if len(image_bytes) > vision_service.MAX_PHOTO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Photo is too large. Maximum size is 5 MB.",
        )

    detected_mime = vision_service.detect_image_mime(image_bytes)
    if detected_mime is None:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format. Please upload a JPEG, PNG, or WebP photo.",
        )

    assessment = await vision_service.analyze_damage_photo(
        image_bytes, detected_mime
    )

    try:
        photo = photo_service.save_session_photo(
            session_id=x_workflow_session,
            policy_id=state["policy_id"],
            image_bytes=image_bytes,
            content_type=detected_mime,
            assessment=assessment,
        )
    except photo_service.PhotoLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except sqlite3.Error as exc:
        logger.error("Photo upload DB error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Unable to save photo right now. Please try again.",
        )

    logger.info(
        "photo_upload status=%s severity=%s count=%s",
        photo["analysis_status"],
        photo["severity_band"],
        photo["photo_count"],
    )

    return {
        "success": True,
        "photo": photo,
        "agent_context": vision_service.format_agent_context(
            assessment, photo["photo_count"]
        ),
    }
