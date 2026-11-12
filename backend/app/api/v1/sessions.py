"""Analysis session creation, job status, pose artifact retrieval, and lifecycle control."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, record_audit_log, require_roles
from app.models import (
    Activity,
    AIExplanation,
    AnalysisSession,
    Athlete,
    Coach,
    JointMeasurement,
    ModelRegistry,
    MovementMetric,
    MovementPhase,
    PosePrediction,
    ProcessingJob,
    Report,
    Sport,
    TechniqueObservation,
    UploadedVideo,
    VideoMetadata,
)
from app.schemas.common import SessionCreateRequest
from app.services.storage import get_storage
from app.tasks.video_pipeline import process_analysis_session_sync, process_analysis_session_task

router = APIRouter(prefix="/sessions", tags=["Sessions"])


def _dispatch_pipeline(session_id: str, job_id: str, background_tasks: BackgroundTasks) -> str | None:
    """Enqueue onto Celery/Redis when workers are active, or safely run in BackgroundTasks."""
    try:
        from app.workers.celery_app import celery_app

        insp = celery_app.control.inspect(timeout=0.4)
        active_workers = insp.ping() if insp else None
        if active_workers:
            res = process_analysis_session_task.delay(session_id, job_id)
            return str(res.id)
    except Exception:
        pass
    background_tasks.add_task(process_analysis_session_sync, session_id, job_id)
    return None


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_session(
    body: SessionCreateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    settings = get_settings()
    athlete = await db.scalar(
        select(Athlete).where(
            Athlete.id == body.athlete_id,
            Athlete.workspace_id == auth.workspace.id,
            Athlete.deleted_at.is_(None),
        )
    )
    if athlete is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Athlete not found")

    if athlete.is_minor and athlete.guardian_consent_status != "granted":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Minor athlete requires verified guardian consent before video processing.",
        )

    activity = await db.scalar(select(Activity).where(Activity.slug == body.activity_slug))
    if activity is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown activity")

    video = await db.scalar(
        select(UploadedVideo).where(
            UploadedVideo.id == body.uploaded_video_id,
            UploadedVideo.workspace_id == auth.workspace.id,
            UploadedVideo.deleted_at.is_(None),
        )
    )
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded video not found")

    coach = await db.scalar(
        select(Coach).where(Coach.workspace_id == auth.workspace.id, Coach.user_id == auth.user.id)
    )

    model_2d_key = body.model_2d_key or settings.DEFAULT_2D_POSE_MODEL
    model_3d_key = body.model_3d_key if body.model_3d_key is not None else settings.DEFAULT_3D_POSE_MODEL

    for selected_key in (model_2d_key, model_3d_key):
        if not selected_key or selected_key in {"none", "deferred"}:
            continue
        reg_row = await db.scalar(select(ModelRegistry).where(ModelRegistry.model_key == selected_key))
        if reg_row and reg_row.commercial_status == "prohibited":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Model '{selected_key}' is prohibited by licensing policy")
        if reg_row and reg_row.commercial_status == "research_only" and not settings.ALLOW_NON_COMMERCIAL_RESEARCH_MODELS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Model '{selected_key}' is research-only and disabled in active mode.",
            )

    sess = AnalysisSession(
        workspace_id=auth.workspace.id,
        athlete_id=athlete.id,
        coach_id=coach.id if coach else athlete.primary_coach_id,
        activity_id=activity.id,
        uploaded_video_id=video.id,
        title=body.title,
        camera_angle=body.camera_angle,
        target_person_bbox=body.target_person_bbox,
        status="queued",
        pipeline_config_snapshot={
            "model_2d_key": model_2d_key,
            "model_3d_key": model_3d_key,
            "temporal_filter": body.temporal_filter,
            "sample_fps": body.sample_fps,
            "max_width": settings.INFERENCE_MAX_WIDTH,
        },
        is_demo=False,
    )
    db.add(sess)
    await db.flush()

    job = ProcessingJob(
        workspace_id=auth.workspace.id,
        session_id=sess.id,
        stage="queued",
        progress_pct=2,
        device_used=settings.PROCESSING_DEVICE,
    )
    db.add(job)
    await db.flush()

    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="session.created",
        resource_type="analysis_session",
        resource_id=str(sess.id),
        metadata={"activity": activity.slug, "model_2d": model_2d_key},
        request=request,
    )
    await db.commit()

    celery_id = _dispatch_pipeline(str(sess.id), str(job.id), background_tasks)
    if celery_id:
        job.celery_task_id = celery_id
        await db.commit()

    return {
        "session_id": str(sess.id),
        "job_id": str(job.id),
        "status": sess.status,
        "celery_task_id": celery_id,
    }


@router.get("")
async def list_sessions(
    athlete_id: uuid.UUID | None = Query(default=None),
    activity_slug: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    stmt = select(AnalysisSession).where(
        AnalysisSession.workspace_id == auth.workspace.id,
        AnalysisSession.deleted_at.is_(None),
    )
    if auth.role_name == "athlete":
        my_athlete = await db.scalar(
            select(Athlete).where(Athlete.workspace_id == auth.workspace.id, Athlete.user_id == auth.user.id)
        )
        if my_athlete is None:
            return []
        stmt = stmt.where(AnalysisSession.athlete_id == my_athlete.id)
    elif athlete_id:
        stmt = stmt.where(AnalysisSession.athlete_id == athlete_id)

    if status_filter:
        stmt = stmt.where(AnalysisSession.status == status_filter)

    activities = {a.id: a for a in (await db.scalars(select(Activity))).all()}
    if activity_slug:
        matching_ids = [aid for aid, a in activities.items() if a.slug == activity_slug]
        if not matching_ids:
            return []
        stmt = stmt.where(AnalysisSession.activity_id.in_(matching_ids))

    sessions = (await db.scalars(stmt.order_by(AnalysisSession.created_at.desc()))).all()
    if not sessions:
        return []

    athletes = {
        a.id: a
        for a in (
            await db.scalars(select(Athlete).where(Athlete.workspace_id == auth.workspace.id))
        ).all()
    }
    sports = {s.id: s for s in (await db.scalars(select(Sport))).all()}
    jobs_list = (
        await db.scalars(
            select(ProcessingJob)
            .where(ProcessingJob.session_id.in_([s.id for s in sessions]))
            .order_by(ProcessingJob.created_at.desc())
        )
    ).all()
    latest_jobs: dict[uuid.UUID, ProcessingJob] = {}
    for j in jobs_list:
        latest_jobs.setdefault(j.session_id, j)

    out: list[dict[str, Any]] = []
    for s in sessions:
        act = activities.get(s.activity_id)
        sp = sports.get(act.sport_id) if act else None
        ath = athletes.get(s.athlete_id)
        lj = latest_jobs.get(s.id)
        out.append(
            {
                "id": str(s.id),
                "title": s.title,
                "athlete_id": str(s.athlete_id),
                "athlete_name": ath.full_name if ath else "Unknown",
                "activity_slug": act.slug if act else "",
                "activity_name": act.name if act else "",
                "sport_name": sp.name if sp else "",
                "camera_angle": s.camera_angle,
                "status": s.status,
                "analysis_quality": s.analysis_quality,
                "has_2d_pose": s.has_2d_pose,
                "has_3d_pose": s.has_3d_pose,
                "is_demo": s.is_demo,
                "demo_label": s.demo_label,
                "uploaded_video_id": str(s.uploaded_video_id) if s.uploaded_video_id else None,
                "job_progress_pct": lj.progress_pct if lj else (100 if s.status == "completed" else 0),
                "job_stage": lj.stage if lj else s.status,
                "recorded_at": s.recorded_at.isoformat(),
                "created_at": s.created_at.isoformat(),
            }
        )
    return out


async def _load_authorized_session(
    session_id: uuid.UUID, auth: AuthContext, db: AsyncSession
) -> AnalysisSession:
    sess = await db.scalar(
        select(AnalysisSession).where(
            AnalysisSession.id == session_id,
            AnalysisSession.workspace_id == auth.workspace.id,
            AnalysisSession.deleted_at.is_(None),
        )
    )
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    if auth.role_name == "athlete":
        ath = await db.scalar(select(Athlete).where(Athlete.id == sess.athlete_id))
        if ath is None or ath.user_id != auth.user.id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    return sess


@router.get("/{session_id}")
async def get_session_detail(
    session_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s = await _load_authorized_session(session_id, auth, db)
    ath = await db.scalar(select(Athlete).where(Athlete.id == s.athlete_id))
    act = await db.scalar(select(Activity).where(Activity.id == s.activity_id))
    sp = await db.scalar(select(Sport).where(Sport.id == act.sport_id)) if act else None
    vid = await db.scalar(select(UploadedVideo).where(UploadedVideo.id == s.uploaded_video_id)) if s.uploaded_video_id else None
    vmeta = await db.scalar(select(VideoMetadata).where(VideoMetadata.uploaded_video_id == vid.id)) if vid else None
    job = await db.scalar(
        select(ProcessingJob).where(ProcessingJob.session_id == s.id).order_by(ProcessingJob.created_at.desc())
    )
    m2d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_2d_id)) if s.model_2d_id else None
    m3d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_3d_id)) if s.model_3d_id else None

    phases = (
        await db.scalars(select(MovementPhase).where(MovementPhase.session_id == s.id).order_by(MovementPhase.start_frame))
    ).all()
    joints = (
        await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s.id))
    ).all()
    metrics = (
        await db.scalars(select(MovementMetric).where(MovementMetric.session_id == s.id))
    ).all()
    observations = (
        await db.scalars(select(TechniqueObservation).where(TechniqueObservation.session_id == s.id))
    ).all()
    explanations = (
        await db.scalars(
            select(AIExplanation).where(AIExplanation.session_id == s.id).order_by(AIExplanation.created_at.desc())
        )
    ).all()
    reports = (
        await db.scalars(select(Report).where(Report.session_id == s.id).order_by(Report.generated_at.desc()))
    ).all()

    return {
        "id": str(s.id),
        "title": s.title,
        "camera_angle": s.camera_angle,
        "status": s.status,
        "analysis_quality": s.analysis_quality,
        "quality_notes": s.quality_notes,
        "has_2d_pose": s.has_2d_pose,
        "has_3d_pose": s.has_3d_pose,
        "is_demo": s.is_demo,
        "demo_label": s.demo_label,
        "pipeline_config_snapshot": s.pipeline_config_snapshot,
        "recorded_at": s.recorded_at.isoformat(),
        "completed_at": s.completed_at.isoformat() if s.completed_at else None,
        "created_at": s.created_at.isoformat(),
        "athlete": {"id": str(ath.id), "full_name": ath.full_name, "primary_sport": ath.primary_sport} if ath else None,
        "activity": {
            "slug": act.slug,
            "name": act.name,
            "sport_name": sp.name if sp else "",
            "config": act.config_json,
        } if act else None,
        "video": {
            "id": str(vid.id),
            "filename": vid.original_filename_sanitized,
            "has_annotated": bool(vid.annotated_storage_key),
            "has_thumbnail": bool(vid.thumbnail_storage_key),
            "metadata": {
                "duration_seconds": vmeta.duration_seconds,
                "width": vmeta.width,
                "height": vmeta.height,
                "fps": vmeta.fps,
                "codec": vmeta.codec,
                "quality_warnings": vmeta.quality_warnings,
            } if vmeta else None,
        } if vid else None,
        "job": {
            "id": str(job.id),
            "stage": job.stage,
            "progress_pct": job.progress_pct,
            "stage_timings_ms": job.stage_timings_ms,
            "peak_memory_mb": job.peak_memory_mb,
            "device_used": job.device_used,
            "error_stage": job.error_stage,
            "error_message": job.error_message,
        } if job else None,
        "models": {
            "pose_2d": {"key": m2d.model_key, "name": m2d.name, "variant": m2d.variant, "version": m2d.version} if m2d else None,
            "pose_3d": {"key": m3d.model_key, "name": m3d.name, "variant": m3d.variant, "version": m3d.version} if m3d else None,
        },
        "phases": [
            {
                "id": str(p.id),
                "repetition_number": p.repetition_number,
                "phase_name": p.phase_name,
                "start_frame": p.start_frame,
                "end_frame": p.end_frame,
                "start_ms": p.start_ms,
                "end_ms": p.end_ms,
                "duration_ms": p.duration_ms,
                "detection_confidence": p.detection_confidence,
            }
            for p in phases
        ],
        "joint_measurements": [
            {
                "id": str(j.id),
                "joint_name": j.joint_name,
                "label": j.label,
                "side": j.side,
                "unit": j.unit,
                "coordinate_basis": j.coordinate_basis,
                "min_value": j.min_value,
                "max_value": j.max_value,
                "mean_value": j.mean_value,
                "rom_value": j.rom_value,
                "min_frame": j.min_frame,
                "max_frame": j.max_frame,
                "valid_frame_pct": j.valid_frame_pct,
                "series": j.series_json,
            }
            for j in joints
        ],
        "metrics": [
            {
                "id": str(m.id),
                "metric_key": m.metric_key,
                "label": m.label,
                "value": m.value,
                "unit": m.unit,
                "is_estimate": m.is_estimate,
                "confidence_level": m.confidence_level,
                "trace_metadata": m.trace_metadata_json,
            }
            for m in metrics
        ],
        "observations": [
            {
                "id": str(o.id),
                "rule_id": o.rule_id,
                "category": o.category,
                "severity": o.severity,
                "title": o.title,
                "description": o.description,
                "measured_value": o.measured_value,
                "reference_threshold": o.reference_threshold,
                "unit": o.unit,
                "start_frame": o.start_frame,
                "end_frame": o.end_frame,
                "evidence": o.evidence_json,
            }
            for o in observations
        ],
        "ai_explanations": [
            {
                "id": str(e.id),
                "prompt_type": e.prompt_type,
                "model_id": e.model_id,
                "user_question": e.user_question,
                "response_markdown": e.response_markdown,
                "created_at": e.created_at.isoformat(),
            }
            for e in explanations
        ],
        "reports": [
            {
                "id": str(r.id),
                "format": r.format,
                "file_size_bytes": r.file_size_bytes,
                "generated_at": r.generated_at.isoformat(),
            }
            for r in reports
        ],
    }


@router.get("/{session_id}/pose-2d")
async def get_session_pose_2d(
    session_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s = await _load_authorized_session(session_id, auth, db)
    pred = await db.scalar(
        select(PosePrediction).where(PosePrediction.session_id == s.id, PosePrediction.dimension == "2d")
    )
    if pred is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="2D pose predictions unavailable")
    raw_bytes = get_storage().read_bytes(pred.artifact_storage_key)
    data = json.loads(raw_bytes.decode("utf-8"))
    data["temporal_filter_type"] = pred.temporal_filter_type
    data["coordinate_system"] = pred.coordinate_system
    return data


@router.get("/{session_id}/pose-3d")
async def get_session_pose_3d(
    session_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s = await _load_authorized_session(session_id, auth, db)
    pred = await db.scalar(
        select(PosePrediction).where(PosePrediction.session_id == s.id, PosePrediction.dimension == "3d")
    )
    if pred is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="3D pose unavailable for this session")
    raw_bytes = get_storage().read_bytes(pred.artifact_storage_key)
    data = json.loads(raw_bytes.decode("utf-8"))
    data["is_calibrated_world"] = pred.is_calibrated_world
    data["disclaimer"] = "Uncalibrated monocular root-relative 3D estimate; not metric physical distance."
    return data


@router.post("/{session_id}/cancel")
async def cancel_session_job(
    session_id: uuid.UUID,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    s = await _load_authorized_session(session_id, auth, db)
    job = await db.scalar(
        select(ProcessingJob).where(ProcessingJob.session_id == s.id).order_by(ProcessingJob.created_at.desc())
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    job.cancel_requested = True
    if job.stage in {"uploaded", "queued"}:
        job.stage = "cancelled"
        s.status = "cancelled"
        job.finished_at = datetime.now(timezone.utc)
    await db.commit()
    return {"status": "cancel_requested"}


@router.post("/{session_id}/retry")
async def retry_session_job(
    session_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s = await _load_authorized_session(session_id, auth, db)
    if s.uploaded_video_id is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot retry precomputed demo session without video")
    prev = await db.scalar(
        select(ProcessingJob).where(ProcessingJob.session_id == s.id).order_by(ProcessingJob.created_at.desc())
    )
    new_job = ProcessingJob(
        workspace_id=auth.workspace.id,
        session_id=s.id,
        stage="queued",
        progress_pct=2,
        retry_count=(prev.retry_count + 1) if prev else 1,
        device_used=get_settings().PROCESSING_DEVICE,
    )
    s.status = "queued"
    db.add(new_job)
    await db.commit()
    celery_id = _dispatch_pipeline(str(s.id), str(new_job.id), background_tasks)
    return {"session_id": str(s.id), "job_id": str(new_job.id), "celery_task_id": celery_id}

