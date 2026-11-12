"""API integration, RBAC, workspace isolation, minor consent, and E2E video pipeline tests."""

from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.core.database import SyncSessionLocal
from app.cv.decoding.ffmpeg_decoder import get_ffmpeg_executable
from app.models import AnalysisSession, Athlete, ComparisonSession, Report, UploadedVideo
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_SQUAT_VIDEO = REPO_ROOT / "datasets" / "benchmark_clips" / "squat_mathworks.mp4"


def _login(client: TestClient, email: str, password: str = "AthletiQ2026!") -> dict[str, Any]:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_auth_jwt_refresh_and_me(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    bad = client.post("/api/v1/auth/login", json={"email": "coach@athletiq.ai", "password": "wrong"})
    assert bad.status_code == 401

    data = _login(client, "coach@athletiq.ai")
    assert data["user"]["role"] == "coach"
    assert "access_token" in data and "refresh_token" in data

    me = client.get("/api/v1/auth/me", headers=_auth_header(data["access_token"]))
    assert me.status_code == 200
    assert me.json()["email"] == "coach@athletiq.ai"

    refreshed = client.post("/api/v1/auth/refresh", json={"refresh_token": data["refresh_token"]})
    assert refreshed.status_code == 200
    assert refreshed.json()["access_token"]


def test_rbac_enforcement_across_roles(client: TestClient) -> None:
    athlete_auth = _login(client, "athlete@athletiq.ai")
    viewer_auth = _login(client, "viewer@athletiq.ai")

    for tok in (athlete_auth["access_token"], viewer_auth["access_token"]):
        hdr = _auth_header(tok)
        assert client.get("/api/v1/admin/users", headers=hdr).status_code == 403
        assert (
            client.post(
                "/api/v1/athletes",
                json={"full_name": "Unauthorized Kid", "primary_sport": "Squat"},
                headers=hdr,
            ).status_code
            == 403
        )


def test_workspace_isolation_prevents_cross_tenant_reads(client: TestClient) -> None:
    coach_main = _login(client, "coach@athletiq.ai")
    coach_other = _login(client, "other.coach@athletiq.ai")

    main_athletes = client.get("/api/v1/athletes", headers=_auth_header(coach_main["access_token"])).json()
    main_sessions = client.get("/api/v1/sessions", headers=_auth_header(coach_main["access_token"])).json()
    assert len(main_athletes) >= 6
    assert len(main_sessions) >= 15

    other_hdr = _auth_header(coach_other["access_token"])
    other_athletes = client.get("/api/v1/athletes", headers=other_hdr).json()
    other_sessions = client.get("/api/v1/sessions", headers=other_hdr).json()
    assert other_athletes == []
    assert other_sessions == []

    # Direct resource lookup across workspaces must return 404
    assert client.get(f"/api/v1/athletes/{main_athletes[0]['id']}", headers=other_hdr).status_code == 404
    assert client.get(f"/api/v1/sessions/{main_sessions[0]['id']}", headers=other_hdr).status_code == 404


def test_research_registry_benchmarks_and_licensing_gate(client: TestClient) -> None:
    hdr = _auth_header(_login(client, "coach@athletiq.ai")["access_token"])

    models = client.get("/api/v1/research/models", headers=hdr).json()
    by_key = {m["model_key"]: m for m in models}
    assert by_key["rtmpose_m_coco"]["selection_status"] == "selected_primary"
    assert by_key["posemamba_l"]["selection_status"] == "selected_primary"
    assert by_key["posemamba_l"]["commercial_status"] == "requires_dataset_review"
    assert by_key["mediapipe_heavy"]["selection_status"] == "rollback_baseline"
    assert by_key["mediapipe_full"]["selection_status"] == "rollback_baseline"
    assert by_key["videopose3d"]["selection_status"] == "rejected"
    assert by_key["videopose3d"]["commercial_status"] == "prohibited"

    benchmarks = client.get("/api/v1/research/benchmarks", headers=hdr).json()
    assert benchmarks["db_benchmark_count"] >= 27
    assert "squat_mathworks" in benchmarks["local_benchmark_clips"]

    datasets = {d["name"]: d for d in client.get("/api/v1/research/datasets", headers=hdr).json()}
    assert datasets["COCO Keypoints (2017)"]["commercial_use"] is True
    assert datasets["Human3.6M"]["commercial_use"] is False


def test_e2e_minor_gate_upload_pipeline_report_ai_and_dtw(client: TestClient, tmp_path: Path) -> None:
    hdr = _auth_header(_login(client, "coach@athletiq.ai")["access_token"])

    # Trim a crisp 2-second 30 FPS squat segment (~60 frames) from our real online squat video for fast E2E verification
    clip_path = tmp_path / "squat_short_e2e.mp4"
    ffmpeg_bin = get_ffmpeg_executable()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        "2.0",
        "-t",
        "2.0",
        "-i",
        str(REAL_SQUAT_VIDEO),
        "-vf",
        "fps=30,scale=360:-2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-an",
        str(clip_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0 and clip_path.exists(), res.stderr

    created_ids: dict[str, str] = {}
    try:
        # 1. Create minor athlete initially WITHOUT guardian consent
        ath_res = client.post(
            "/api/v1/athletes",
            json={
                "full_name": "E2E Junior Squat Tester",
                "primary_sport": "Strength & Conditioning",
                "dominant_side": "right",
                "is_minor": True,
                "guardian_name": "Parent Tester",
                "guardian_consent_status": "pending",
            },
            headers=hdr,
        )
        assert ath_res.status_code == 201, ath_res.text
        athlete_id = ath_res.json()["id"]
        created_ids["athlete_id"] = athlete_id

        # 2. Upload real trimmed clip & detect people
        with clip_path.open("rb") as f:
            up_res = client.post(
                "/api/v1/videos/upload",
                files={"file": ("squat_short_e2e.mp4", f, "video/mp4")},
                headers=hdr,
            )
        assert up_res.status_code == 201, up_res.text
        video_id = up_res.json()["id"]
        created_ids["video_id"] = video_id
        assert up_res.json()["has_thumbnail"] is True
        assert up_res.json()["metadata"]["duration_seconds"] > 1.0

        det_res = client.get(f"/api/v1/videos/{video_id}/detect-people", headers=hdr)
        assert det_res.status_code == 200, det_res.text
        assert det_res.json()["people_detected"] >= 1

        # 3. Verify minor without verified guardian consent is BLOCKED from session creation
        blocked_sess = client.post(
            "/api/v1/sessions",
            json={
                "athlete_id": athlete_id,
                "activity_slug": "squat",
                "uploaded_video_id": video_id,
                "title": "Blocked Minor Squat",
                "camera_angle": "side",
            },
            headers=hdr,
        )
        assert blocked_sess.status_code == 403
        assert "guardian consent" in blocked_sess.json()["detail"].lower()

        # 4. Grant guardian consent, then create real Squat Analysis session
        patch_res = client.patch(
            f"/api/v1/athletes/{athlete_id}",
            json={"guardian_consent_status": "granted"},
            headers=hdr,
        )
        assert patch_res.status_code == 200

        sess_res = client.post(
            "/api/v1/sessions",
            json={
                "athlete_id": athlete_id,
                "activity_slug": "squat",
                "uploaded_video_id": video_id,
                "title": "Pytest Live E2E Squat Clip",
                "camera_angle": "side",
                "sample_fps": 15.0,
            },
            headers=hdr,
        )
        assert sess_res.status_code == 201, sess_res.text
        session_id = sess_res.json()["session_id"]
        created_ids["session_id"] = session_id

        # Poll when dispatched asynchronously to a live Celery worker; instant when BackgroundTasks ran sync
        deadline = time.monotonic() + 120.0
        djson: dict[str, Any] = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/v1/sessions/{session_id}", headers=hdr)
            assert detail.status_code == 200, detail.text
            djson = detail.json()
            if djson["status"] in {"completed", "partially_completed", "failed", "cancelled"}:
                break
            time.sleep(0.5)
        assert djson["status"] == "completed", djson.get("job")
        assert djson["has_2d_pose"] is True
        assert djson["has_3d_pose"] is True
        assert djson["models"]["pose_2d"]["key"] == "rtmpose_m_coco"
        assert djson["models"]["pose_3d"]["key"] == "posemamba_l"
        assert len(djson["joint_measurements"]) >= 5
        assert len(djson["metrics"]) >= 2

        pose2d = client.get(f"/api/v1/sessions/{session_id}/pose-2d", headers=hdr)
        assert pose2d.status_code == 200
        assert pose2d.json()["schema"] == "coco_17"
        assert len(pose2d.json()["smoothed_2d_norm"]) >= 20

        pose3d = client.get(f"/api/v1/sessions/{session_id}/pose-3d", headers=hdr)
        assert pose3d.status_code == 200
        assert pose3d.json()["schema"] == "h36m_17"
        assert pose3d.json()["coordinate_system"] == "root_relative_m"
        assert pose3d.json()["is_calibrated_world"] is False

        # Verify annotated MP4 stream works (HTTP 200/206)
        stream_res = client.get(f"/api/v1/videos/{video_id}/stream?kind=annotated", headers=hdr)
        assert stream_res.status_code in (200, 206)
        assert b"ftyp" in stream_res.content[:64]

        # 5. Generate AI Explanation (graceful deterministic structured explanation without fabricated numbers)
        ai_res = client.post(
            "/api/v1/ai/explain",
            json={"session_id": session_id, "question": "Summarize knee flexion and posture."},
            headers=hdr,
        )
        assert ai_res.status_code == 201, ai_res.text
        assert "response_markdown" in ai_res.json()

        # 6. Generate and download branded PDF report
        rep_res = client.post(
            "/api/v1/reports/generate",
            json={"session_id": session_id, "include_ai_explanation": True},
            headers=hdr,
        )
        assert rep_res.status_code == 201, rep_res.text
        report_id = rep_res.json()["id"]
        created_ids["report_id"] = report_id
        pdf_res = client.get(f"/api/v1/reports/{report_id}/download", headers=hdr)
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"].startswith("application/pdf")
        assert pdf_res.content.startswith(b"%PDF-")

        # 7. Run DTW Technique Comparison against seeded squat session
        sessions_list = client.get("/api/v1/sessions?activity_slug=squat", headers=hdr).json()
        ref_candidate = next(s["id"] for s in sessions_list if s["id"] != session_id)
        comp_res = client.post(
            "/api/v1/comparisons",
            json={"primary_session_id": session_id, "reference_session_id": ref_candidate},
            headers=hdr,
        )
        assert comp_res.status_code == 201, comp_res.text
        comp_json = comp_res.json()
        created_ids["comparison_id"] = comp_json["id"]
        assert comp_json["alignment_method"] == "dtw"
        assert 0.0 <= comp_json["similarity_score"] <= 100.0
    finally:
        # Clean up ephemeral pytest test fixtures so demo workspace stays clean
        if "video_id" in created_ids:
            client.delete(f"/api/v1/videos/{created_ids['video_id']}", headers=hdr)
        if "athlete_id" in created_ids:
            with SyncSessionLocal() as db:
                if "comparison_id" in created_ids:
                    db.execute(delete(ComparisonSession).where(ComparisonSession.id == uuid.UUID(created_ids["comparison_id"])))
                if "report_id" in created_ids:
                    db.execute(delete(Report).where(Report.id == uuid.UUID(created_ids["report_id"])))
                if "session_id" in created_ids:
                    db.execute(delete(AnalysisSession).where(AnalysisSession.id == uuid.UUID(created_ids["session_id"])))
                if "video_id" in created_ids:
                    db.execute(delete(UploadedVideo).where(UploadedVideo.id == uuid.UUID(created_ids["video_id"])))
                db.execute(delete(Athlete).where(Athlete.id == uuid.UUID(created_ids["athlete_id"])))
                db.commit()
