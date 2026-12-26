"""Validated damage photo storage and session/claim linking.

Photos are kept inside the gitignored runtime `.data/photos/` directory (or
CLAIMCONNECT_PHOTOS_DIR in tests) and linked to the hashed session key. When a
claim is submitted, `claim_service.create_claim` attaches all pending session
photos inside the same database transaction.
"""

import json
import os
from pathlib import Path
from uuid import uuid4

from app.business import clock
from app.business.database import PROJECT_ROOT, audit, read, session_key, transaction
from app.business.vision_service import ALLOWED_MIME_TYPES, DamageAssessment

DEFAULT_PHOTOS_DIR = PROJECT_ROOT / ".data" / "photos"
MAX_PHOTOS_PER_SESSION = 5


class PhotoLimitError(Exception):
    """Raised when a session already holds the maximum number of photos."""


def photos_dir() -> Path:
    return Path(os.environ.get("CLAIMCONNECT_PHOTOS_DIR") or DEFAULT_PHOTOS_DIR)


def _photo_view(row) -> dict:
    return {
        "photo_id": row["photo_id"],
        "content_type": row["content_type"],
        "file_size": row["file_size"],
        "analysis_status": row["analysis_status"],
        "is_vehicle_photo": row["analysis_status"] != "not_vehicle",
        "severity_band": row["severity_band"],
        "damaged_areas": json.loads(row["damaged_areas_json"] or "[]"),
        "observable_damage": json.loads(row["observable_damage_json"] or "[]"),
        "image_quality_note": row["image_quality_note"],
        "spoken_summary": row["spoken_summary"],
        "linked_claim_id": row["claim_id"],
        "created_at": row["created_at"],
    }


def count_session_photos(session_id: str) -> int:
    with read() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total FROM claim_photos WHERE session_key = ?",
            (session_key(session_id),),
        ).fetchone()
        return int(row["total"]) if row else 0


def list_session_photos(session_id: str) -> list[dict]:
    with read() as connection:
        rows = connection.execute(
            "SELECT * FROM claim_photos WHERE session_key = ?"
            " ORDER BY photo_id ASC",
            (session_key(session_id),),
        ).fetchall()
        return [_photo_view(row) for row in rows]


def save_session_photo(
    *,
    session_id: str,
    policy_id: int,
    image_bytes: bytes,
    content_type: str,
    assessment: DamageAssessment,
) -> dict:
    """Persist photo bytes on disk and attach metadata atomically in SQLite."""
    ext = ALLOWED_MIME_TYPES.get(content_type)
    if not ext:
        raise ValueError("Unsupported image type.")

    hashed_session = session_key(session_id)
    folder = photos_dir() / hashed_session[:12]
    filename = f"{uuid4().hex}{ext}"
    file_path = folder / filename

    created_at = clock.timestamp(clock.now_utc())
    wrote_file = False

    try:
        with transaction() as connection:
            existing_count = connection.execute(
                "SELECT COUNT(*) AS total FROM claim_photos WHERE session_key = ?",
                (hashed_session,),
            ).fetchone()["total"]
            if existing_count >= MAX_PHOTOS_PER_SESSION:
                audit(connection, session_id, "photo_upload", "limit_reached")
                raise PhotoLimitError(
                    f"Maximum of {MAX_PHOTOS_PER_SESSION} photos reached for this call."
                )

            existing_claim = connection.execute(
                "SELECT claim_id FROM claims WHERE session_key = ?",
                (hashed_session,),
            ).fetchone()
            claim_id = existing_claim["claim_id"] if existing_claim else None

            folder.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(image_bytes)
            wrote_file = True

            cursor = connection.execute(
                "INSERT INTO claim_photos ("
                " session_key, claim_id, policy_id, content_type, file_size,"
                " storage_path, analysis_status, severity_band,"
                " damaged_areas_json, observable_damage_json,"
                " image_quality_note, spoken_summary, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    hashed_session,
                    claim_id,
                    policy_id,
                    content_type,
                    len(image_bytes),
                    str(file_path),
                    assessment.analysis_status,
                    assessment.severity_band,
                    json.dumps(list(assessment.damaged_areas)),
                    json.dumps(list(assessment.observable_damage)),
                    assessment.image_quality_note,
                    assessment.spoken_summary,
                    created_at,
                ),
            )
            audit(connection, session_id, "photo_upload", assessment.analysis_status)
            row = connection.execute(
                "SELECT * FROM claim_photos WHERE photo_id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            photo = _photo_view(row)
            photo["photo_count"] = existing_count + 1
            photo["max_photos"] = MAX_PHOTOS_PER_SESSION
            return photo
    except BaseException:
        if wrote_file:
            file_path.unlink(missing_ok=True)
        raise
