"""Tests for mid-call damage photo upload, observable-only Vision, and claim linking."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.business import photo_service, seed_data, vision_service
from app.main import build_instructions
from tests.phase3.conftest import DANIEL_AS_DRIVER, JAMES, MARIA
from tests.phase3.test_realtime_and_restart import needs_node, run_page

# Minimal valid image headers/payloads for offline magic-byte validation tests.
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
TINY_WEBP = b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"


@pytest.fixture(autouse=True)
def isolated_photos_dir(monkeypatch, tmp_path):
    directory = tmp_path / "photos"
    monkeypatch.setenv("CLAIMCONNECT_PHOTOS_DIR", str(directory))
    return directory


@pytest.fixture
def mock_vision():
    assessment = vision_service.DamageAssessment(
        analysis_status="analyzed",
        is_vehicle_photo=True,
        severity_band="minor_cosmetic",
        damaged_areas=("rear bumper", "tailgate"),
        observable_damage=("dent on center rear bumper", "paint transfer scuffs"),
        image_quality_note="Clear daylight view.",
        spoken_summary="The photo shows a dent and paint scuffs on the rear bumper.",
    )
    with patch.object(
        vision_service,
        "analyze_damage_photo",
        new=AsyncMock(return_value=assessment),
    ) as mocked:
        yield mocked


# ---------------------------------------------------------------
# Vision validation & observable-only guardrails
# ---------------------------------------------------------------

def test_magic_byte_detection_accepts_known_formats_and_rejects_spoofing():
    assert vision_service.detect_image_mime(TINY_PNG) == "image/png"
    assert vision_service.detect_image_mime(TINY_JPEG) == "image/jpeg"
    assert vision_service.detect_image_mime(TINY_WEBP) == "image/webp"
    assert vision_service.detect_image_mime(b"<html>not an image</html>") is None
    assert vision_service.detect_image_mime(b"short") is None


def test_sanitize_assessment_strips_cost_fault_and_coverage_conclusions():
    raw = {
        "is_vehicle_photo": True,
        "severity_band": "moderate_body",
        "damaged_areas": ["rear bumper", "definitely covered bumper"],
        "observable_damage": [
            "deep dent on rear bumper",
            "about $1,200 to fix",
            "other driver is at fault",
            "scuffed paint",
        ],
        "image_quality_note": "Clear photo, claim will be approved.",
        "spoken_summary": "Looks like $1,200 in repair cost and the other driver is at fault.",
    }
    cleaned = vision_service.sanitize_assessment(raw)

    assert cleaned.analysis_status == "analyzed"
    assert cleaned.is_vehicle_photo is True
    assert cleaned.damaged_areas == ("rear bumper",)
    assert cleaned.observable_damage == ("deep dent on rear bumper", "scuffed paint")
    assert "$" not in cleaned.spoken_summary
    assert "fault" not in cleaned.spoken_summary.lower()
    assert "cost" not in cleaned.spoken_summary.lower()
    assert "deep dent on rear bumper" in cleaned.spoken_summary


def test_sanitize_assessment_handles_non_vehicle_images():
    cleaned = vision_service.sanitize_assessment(
        {
            "is_vehicle_photo": False,
            "severity_band": "minor_cosmetic",
            "damaged_areas": ["kitchen counter"],
            "observable_damage": ["coffee cup"],
            "image_quality_note": "Indoor photo.",
            "spoken_summary": "This is a coffee cup.",
        }
    )
    assert cleaned.analysis_status == "not_vehicle"
    assert cleaned.is_vehicle_photo is False
    assert cleaned.damaged_areas == ()
    assert cleaned.observable_damage == ()
    assert "does not appear to show a vehicle" in cleaned.spoken_summary


def test_analyze_damage_photo_falls_back_cleanly_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = asyncio.run(
        vision_service.analyze_damage_photo(TINY_PNG, "image/png", api_key="")
    )
    assert result.analysis_status == "pending_review"
    assert result.is_vehicle_photo is True


# ---------------------------------------------------------------
# API authorization, safety, stage, and file validation gates
# ---------------------------------------------------------------

def test_photo_upload_requires_existing_verified_authorized_session(
    intake, mock_vision
):
    c = intake.caller
    # Unknown session -> 404
    res = c.client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": "nonexistent-session",
            "Content-Type": "image/png",
        },
        content=TINY_PNG,
    )
    assert res.status_code == 404

    # Unverified session -> 403
    intake.start()
    res = c.client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": c.session_id,
            "Content-Type": "image/png",
        },
        content=TINY_PNG,
    )
    assert res.status_code == 403
    mock_vision.assert_not_awaited()


def test_photo_upload_blocks_unauthorized_driver_and_safety_escalation(
    client, intake, mock_vision
):
    c = intake.caller
    # Unauthorized listed driver -> 403
    intake.start()
    intake.verify(DANIEL_AS_DRIVER)
    res = c.client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": c.session_id,
            "Content-Type": "image/png",
        },
        content=TINY_PNG,
    )
    assert res.status_code == 403

    # Safety escalation -> 409
    unsafe_session = client.post("/workflow/sessions").json()["session_id"]
    client.post(
        "/workflow/tool",
        headers={"X-Workflow-Session": unsafe_session},
        json={
            "tool_name": "update_claim_workflow",
            "arguments": json.dumps({"intent": "new_claim", "safety_status": "unsafe"}),
        },
    )
    res_unsafe = client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": unsafe_session,
            "Content-Type": "image/png",
        },
        content=TINY_PNG,
    )
    assert res_unsafe.status_code == 409
    mock_vision.assert_not_awaited()


def test_photo_upload_blocks_claim_status_stage_and_invalid_files(
    client, intake, mock_vision
):
    c = intake.caller
    # Existing claim status lookup stage -> 409
    status_session = client.post("/workflow/sessions").json()["session_id"]
    client.post(
        "/workflow/tool",
        headers={"X-Workflow-Session": status_session},
        json={
            "tool_name": "update_claim_workflow",
            "arguments": json.dumps({"intent": "claim_status"}),
        },
    )
    client.post(
        "/workflow/tool",
        headers={"X-Workflow-Session": status_session},
        json={
            "tool_name": "verify_customer_identity",
            "arguments": json.dumps(
                {
                    "policy_number": JAMES[0],
                    "date_of_birth": JAMES[1],
                    "zip_code": JAMES[2],
                }
            ),
        },
    )
    assert (
        client.post(
            "/workflow/photos",
            headers={
                "X-Workflow-Session": status_session,
                "Content-Type": "image/png",
            },
            content=TINY_PNG,
        ).status_code
        == 409
    )

    # Verified new claim intake: check empty, bad magic bytes, and oversized
    intake.start()
    assert intake.verify(MARIA)["success"]

    headers = {
        "X-Workflow-Session": c.session_id,
        "Content-Type": "image/png",
    }
    assert c.client.post("/workflow/photos", headers=headers, content=b"").status_code == 400
    assert (
        c.client.post(
            "/workflow/photos", headers=headers, content=b"plain text disguised as png"
        ).status_code
        == 415
    )
    assert (
        c.client.post(
            "/workflow/photos",
            headers=headers,
            content=b"\x89PNG\r\n\x1a\n" + b"0" * (vision_service.MAX_PHOTO_BYTES + 1),
        ).status_code
        == 413
    )


# ---------------------------------------------------------------
# End-to-end storage, atomic claim linking, cap, and audit hygiene
# ---------------------------------------------------------------

def test_mid_call_photo_links_atomically_on_submit_and_supports_post_submit_upload(
    intake, rows, mock_vision, isolated_photos_dir
):
    c = intake.caller
    intake.to_review(MARIA)

    # Upload 1 mid-call BEFORE claim submission
    res1 = c.client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": c.session_id,
            "Content-Type": "image/jpeg",
        },
        content=TINY_JPEG,
    )
    assert res1.status_code == 200, res1.text
    assert res1.headers.get("cache-control") == "no-store"
    body1 = res1.json()
    assert body1["success"] is True
    assert body1["photo"]["photo_count"] == 1
    assert body1["photo"]["linked_claim_id"] is None
    assert "OBSERVABLE EVIDENCE ONLY" in body1["agent_context"]
    assert Path(rows("SELECT storage_path FROM claim_photos")[0]["storage_path"]).exists()

    # Submit the claim -> photo 1 must link automatically inside the same transaction
    summary = intake.tool("get_claim_summary")
    submitted = intake.tool(
        "submit_claim",
        confirmation_token=summary["confirmation_token"],
        customer_response="explicit_yes",
    )
    assert submitted["success"] is True

    created_claim = rows(
        "SELECT * FROM claims WHERE claim_number = ?",
        submitted["claim"]["claim_number"],
    )[0]
    linked = rows("SELECT * FROM claim_photos ORDER BY photo_id")
    assert len(linked) == 1
    assert linked[0]["claim_id"] == created_claim["claim_id"]

    # Upload 2 AFTER submission (claim_created stage) -> links immediately
    res2 = c.client.post(
        "/workflow/photos",
        headers={
            "X-Workflow-Session": c.session_id,
            "Content-Type": "image/webp",
        },
        content=TINY_WEBP,
    )
    assert res2.status_code == 200
    assert res2.json()["photo"]["linked_claim_id"] == created_claim["claim_id"]
    assert res2.json()["photo"]["photo_count"] == 2

    # GET /workflow/photos returns both
    listed = c.client.get(
        "/workflow/photos",
        headers={"X-Workflow-Session": c.session_id},
    )
    assert listed.status_code == 200
    assert listed.json()["photo_count"] == 2

    # Audit events store only outcome codes, never image descriptions
    audits = rows("SELECT event, outcome FROM audit_events WHERE event = 'photo_upload'")
    assert audits == [
        {"event": "photo_upload", "outcome": "analyzed"},
        {"event": "photo_upload", "outcome": "analyzed"},
    ]

    # Seed reset cleanly deletes claim_photos before claims (no FK error)
    seed_data.reset()
    assert rows("SELECT COUNT(*) AS n FROM claim_photos")[0]["n"] == 0


def test_session_photo_limit_enforced_at_five_photos(intake, mock_vision):
    c = intake.caller
    intake.start()
    assert intake.verify(MARIA)["success"]
    headers = {
        "X-Workflow-Session": c.session_id,
        "Content-Type": "image/png",
    }
    for idx in range(photo_service.MAX_PHOTOS_PER_SESSION):
        r = c.client.post("/workflow/photos", headers=headers, content=TINY_PNG)
        assert r.status_code == 200, f"failed on upload {idx + 1}: {r.text}"

    sixth = c.client.post("/workflow/photos", headers=headers, content=TINY_PNG)
    assert sixth.status_code == 429


def test_instructions_include_photo_evidence_guardrails():
    text = " ".join(build_instructions().split())
    assert "PHOTO EVIDENCE:" in text
    assert "Never ask for a damage photo before the customer's identity is verified." in text
    assert "Never estimate repair costs, never assign fault" in text


@needs_node
def test_voice_page_unlocks_photo_panel_and_injects_context_over_datachannel():
    out = run_page("""
    call = make();
    // Before verification: photo panel is visible in locked/disabled state
    showToolResult(call, "update_claim_workflow", {
        success: true, stage: "identity_verification"
    });
    out.beforeVerifyAllowed = call.photoUploadAllowed;
    out.beforeVerifyDisabled = elements.photoButton.disabled;
    out.beforeVerifyStatus = elements.photoStatus.textContent;

    // After verification (vehicle_selection): photo upload button unlocks
    showToolResult(call, "verify_customer_identity", {
        success: true, stage: "vehicle_selection"
    });
    out.afterVerifyAllowed = call.photoUploadAllowed;
    out.afterVerifyDisabled = elements.photoButton.disabled;
    out.afterVerifyStatus = elements.photoStatus.textContent;

    // Live mid-call WebRTC injection sends user context + response.create
    injectPhotoContext(call, "[VERIFIED PHOTO UPLOAD #1] Rear bumper dent.");
    out.sentTypes = sent.map(m => m.type);
    out.injectedText = sent[0]?.item?.content?.[0]?.text || "";

    // Safety escalation immediately re-locks and disables photo upload
    showToolResult(call, "update_claim_workflow", {
        success: true, stage: "safety_escalation"
    });
    out.afterSafetyAllowed = call.photoUploadAllowed;
    out.afterSafetyDisabled = elements.photoButton.disabled;
    out.afterSafetyStatus = elements.photoStatus.textContent;
    """)
    assert out["beforeVerifyAllowed"] is False
    assert out["beforeVerifyDisabled"] is True
    assert "after identity verification" in out["beforeVerifyStatus"].lower()
    assert out["afterVerifyAllowed"] is True
    assert out["afterVerifyDisabled"] is False
    assert "verified" in out["afterVerifyStatus"].lower()
    assert out["sentTypes"] == ["conversation.item.create", "response.create"]
    assert "Rear bumper dent" in out["injectedText"]
    assert out["afterSafetyAllowed"] is False
    assert out["afterSafetyDisabled"] is True
    assert "safety escalation" in out["afterSafetyStatus"].lower()
