"""Downloadable PDF report generation and storage endpoints."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, record_audit_log, require_roles
from app.models import (
    Activity,
    AIExplanation,
    AnalysisSession,
    Athlete,
    JointMeasurement,
    ModelRegistry,
    MovementMetric,
    MovementPhase,
    Report,
    Sport,
    TechniqueObservation,
    UploadedVideo,
    VideoMetadata,
)
from app.schemas.common import ReportGenerateRequest
from app.services.report_generator import extract_keyframe_jpegs, generate_session_pdf_bytes
from app.services.storage import generate_storage_key, get_storage

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.get("")
async def list_reports(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(
            select(Report)
            .where(Report.workspace_id == auth.workspace.id)
            .order_by(Report.generated_at.desc())
        )
    ).all()
    sessions = {
        s.id: s
        for s in (
            await db.scalars(select(AnalysisSession).where(AnalysisSession.workspace_id == auth.workspace.id))
        ).all()
    }
    if auth.role_name == "athlete":
        ath = await db.scalar(
            select(Athlete).where(Athlete.workspace_id == auth.workspace.id, Athlete.user_id == auth.user.id)
        )
        rows = [r for r in rows if ath and r.session_id in sessions and sessions[r.session_id].athlete_id == ath.id]
    return [
        {
            "id": str(r.id),
            "session_id": str(r.session_id),
            "session_title": sessions[r.session_id].title if r.session_id in sessions else "",
            "format": r.format,
            "file_size_bytes": r.file_size_bytes,
            "include_ai_explanation": r.include_ai_explanation,
            "generated_at": r.generated_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/generate", status_code=status.HTTP_201_CREATED)
async def generate_report(
    body: ReportGenerateRequest,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin", "coach", "athlete")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s = await db.scalar(
        select(AnalysisSession).where(
            AnalysisSession.id == body.session_id,
            AnalysisSession.workspace_id == auth.workspace.id,
            AnalysisSession.deleted_at.is_(None),
        )
    )
    if s is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    ath = await db.scalar(select(Athlete).where(Athlete.id == s.athlete_id))
    if auth.role_name == "athlete" and (ath is None or ath.user_id != auth.user.id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    act = await db.scalar(select(Activity).where(Activity.id == s.activity_id))
    sp = await db.scalar(select(Sport).where(Sport.id == act.sport_id)) if act else None
    vid = await db.scalar(select(UploadedVideo).where(UploadedVideo.id == s.uploaded_video_id)) if s.uploaded_video_id else None
    vmeta = await db.scalar(select(VideoMetadata).where(VideoMetadata.uploaded_video_id == vid.id)) if vid else None
    m2d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_2d_id)) if s.model_2d_id else None
    m3d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_3d_id)) if s.model_3d_id else None

    phases = (
        await db.scalars(select(MovementPhase).where(MovementPhase.session_id == s.id).order_by(MovementPhase.start_frame))
    ).all()
    joints = (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s.id))).all()
    metrics = (await db.scalars(select(MovementMetric).where(MovementMetric.session_id == s.id))).all()
    obs = (await db.scalars(select(TechniqueObservation).where(TechniqueObservation.session_id == s.id))).all()
    ai_expl = (
        await db.scalar(
            select(AIExplanation).where(AIExplanation.session_id == s.id).order_by(AIExplanation.created_at.desc())
        )
        if body.include_ai_explanation
        else None
    )

    storage = get_storage()
    keyframe_images: list[tuple[int, bytes]] = []
    if vid and (vid.annotated_storage_key or vid.storage_key):
        src_key = vid.annotated_storage_key or vid.storage_key
        try:
            local_p = storage.resolve_local_path(src_key)
            key_indices = [0]
            if phases:
                key_indices.append(phases[len(phases) // 2].start_frame)
            if vmeta and vmeta.frame_count_estimated > 10:
                key_indices.append(min(vmeta.frame_count_estimated - 2, max(10, vmeta.frame_count_estimated // 2)))
            keyframe_images = extract_keyframe_jpegs(local_p, key_indices, max_frames=3)
        except Exception:
            keyframe_images = []

    pdf_bytes = generate_session_pdf_bytes(
        session={
            "title": s.title,
            "sport_name": sp.name if sp else "",
            "activity_name": act.name if act else "",
            "camera_angle": s.camera_angle,
            "analysis_quality": s.analysis_quality,
            "created_at": s.created_at.isoformat(),
            "model_2d_label": f"{m2d.name} {m2d.variant} ({m2d.version})" if m2d else "N/A",
            "model_3d_label": f"{m3d.name} {m3d.variant} (Uncalibrated)" if (m3d and s.has_3d_pose) else "Unavailable (2D Only)",
            "is_demo": s.is_demo,
            "demo_label": s.demo_label,
        },
        athlete={"full_name": ath.full_name if ath else "Unknown"},
        video_meta={
            "width": vmeta.width,
            "height": vmeta.height,
            "fps": vmeta.fps,
            "duration_seconds": vmeta.duration_seconds,
            "codec": vmeta.codec,
        }
        if vmeta
        else None,
        metrics=[
            {
                "metric_key": m.metric_key,
                "label": m.label,
                "value": m.value,
                "unit": m.unit,
                "is_estimate": m.is_estimate,
                "confidence_level": m.confidence_level,
            }
            for m in metrics
        ],
        joint_measurements=[
            {
                "joint_name": j.joint_name,
                "label": j.label,
                "min_value": j.min_value,
                "max_value": j.max_value,
                "mean_value": j.mean_value,
                "rom_value": j.rom_value,
                "valid_frame_pct": j.valid_frame_pct,
            }
            for j in joints
        ],
        phases=[
            {
                "repetition_number": p.repetition_number,
                "phase_name": p.phase_name,
                "start_frame": p.start_frame,
                "end_frame": p.end_frame,
                "duration_ms": p.duration_ms,
                "detection_confidence": p.detection_confidence,
            }
            for p in phases
        ],
        observations=[
            {
                "severity": o.severity,
                "title": o.title,
                "description": o.description,
                "start_frame": o.start_frame,
                "end_frame": o.end_frame,
            }
            for o in obs
        ],
        ai_explanation_text=ai_expl.response_markdown if ai_expl else None,
        keyframe_images=keyframe_images,
    )

    rep_key = generate_storage_key("reports", str(auth.workspace.id), "pdf")
    storage.save_bytes(rep_key, pdf_bytes)
    rep = Report(
        workspace_id=auth.workspace.id,
        session_id=s.id,
        comparison_id=body.comparison_id,
        format="pdf",
        storage_key=rep_key,
        file_size_bytes=len(pdf_bytes),
        include_ai_explanation=body.include_ai_explanation,
        generated_by=auth.user.id,
    )
    db.add(rep)
    await db.flush()
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="report.generated",
        resource_type="report",
        resource_id=str(rep.id),
        metadata={"session_id": str(s.id), "bytes": len(pdf_bytes)},
        request=request,
    )
    await db.commit()
    return {
        "id": str(rep.id),
        "session_id": str(s.id),
        "file_size_bytes": rep.file_size_bytes,
        "generated_at": rep.generated_at.isoformat(),
    }


@router.get("/{report_id}/download")
async def download_report(
    report_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> Response:
    rep = await db.scalar(
        select(Report).where(Report.id == report_id, Report.workspace_id == auth.workspace.id)
    )
    if rep is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found")
    data = get_storage().read_bytes(rep.storage_key)
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="athletiq-report-{rep.id}.pdf"'},
    )

