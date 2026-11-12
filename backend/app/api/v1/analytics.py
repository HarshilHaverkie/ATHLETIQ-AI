"""Real database-backed analytics & athlete session progression endpoints."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth
from app.models import (
    Activity,
    AnalysisSession,
    Athlete,
    JointMeasurement,
    ModelRegistry,
    MovementMetric,
    ProcessingJob,
    UploadedVideo,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/dashboard")
async def get_dashboard_analytics(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    ws_id = auth.workspace.id
    athletes = (
        await db.scalars(select(Athlete).where(Athlete.workspace_id == ws_id, Athlete.deleted_at.is_(None)).order_by(Athlete.created_at.desc()))
    ).all()
    if auth.role_name == "athlete":
        athletes = [a for a in athletes if a.user_id == auth.user.id]

    athlete_ids = [a.id for a in athletes]
    sess_stmt = select(AnalysisSession).where(AnalysisSession.workspace_id == ws_id, AnalysisSession.deleted_at.is_(None))
    if auth.role_name == "athlete":
        sess_stmt = sess_stmt.where(AnalysisSession.athlete_id.in_(athlete_ids or [uuid.uuid4()]))
    sessions = (await db.scalars(sess_stmt.order_by(AnalysisSession.created_at.desc()))).all()

    videos = (
        await db.scalars(select(UploadedVideo).where(UploadedVideo.workspace_id == ws_id, UploadedVideo.deleted_at.is_(None)))
    ).all()
    activities = {a.id: a for a in (await db.scalars(select(Activity))).all()}
    athlete_map = {a.id: a for a in athletes}

    completed = [s for s in sessions if s.status in {"completed", "partially_completed"}]
    act_counts = Counter(
        activities[s.activity_id].name if s.activity_id in activities else "Other" for s in sessions
    )
    quality_counts = Counter(s.analysis_quality for s in completed)

    jobs = (
        await db.scalars(select(ProcessingJob).where(ProcessingJob.workspace_id == ws_id))
    ).all()
    total_durations = [sum((j.stage_timings_ms or {}).values()) for j in jobs if j.stage_timings_ms]
    avg_proc_ms = round(sum(total_durations) / len(total_durations), 1) if total_durations else None

    models = {m.id: m for m in (await db.scalars(select(ModelRegistry))).all()}
    model_usage = Counter(
        f"{models[s.model_2d_id].name} {models[s.model_2d_id].variant}"
        for s in completed
        if s.model_2d_id and s.model_2d_id in models
    )

    # Trend across completed sessions (ordered chronologically)
    session_ids = [s.id for s in completed]
    metrics_rows = (
        await db.scalars(select(MovementMetric).where(MovementMetric.session_id.in_(session_ids or [uuid.uuid4()])))
    ).all()
    conf_by_sess = {
        m.session_id: m.value for m in metrics_rows if m.metric_key == "mean_landmark_confidence"
    }
    trends = [
        {
            "session_id": str(s.id),
            "date": s.recorded_at.date().isoformat(),
            "title": s.title,
            "activity": activities[s.activity_id].slug if s.activity_id in activities else "",
            "mean_confidence_pct": conf_by_sess.get(s.id),
            "is_demo": s.is_demo,
        }
        for s in reversed(completed[:15])
    ]

    return {
        "counts": {
            "total_athletes": len(athletes),
            "total_sessions": len(sessions),
            "completed_sessions": len(completed),
            "videos_processed": len(videos),
        },
        "activity_breakdown": [{"activity": k, "count": v} for k, v in act_counts.items()],
        "quality_breakdown": [{"quality": k, "count": v} for k, v in quality_counts.items()],
        "model_processing_stats": {
            "jobs_executed": len(jobs),
            "avg_pipeline_ms": avg_proc_ms,
            "model_usage": [{"model": k, "sessions": v} for k, v in model_usage.items()],
        },
        "performance_trends": trends,
        "recent_sessions": [
            {
                "id": str(s.id),
                "title": s.title,
                "athlete_name": athlete_map[s.athlete_id].full_name if s.athlete_id in athlete_map else "Unknown",
                "activity_name": activities[s.activity_id].name if s.activity_id in activities else "",
                "status": s.status,
                "analysis_quality": s.analysis_quality,
                "has_3d_pose": s.has_3d_pose,
                "is_demo": s.is_demo,
                "demo_label": s.demo_label,
                "recorded_at": s.recorded_at.isoformat(),
            }
            for s in sessions[:8]
        ],
        "recent_athletes": [
            {
                "id": str(a.id),
                "full_name": a.full_name,
                "primary_sport": a.primary_sport,
                "dominant_side": a.dominant_side,
                "is_demo": a.is_demo,
            }
            for a in athletes[:6]
        ],
    }


@router.get("/progress/{athlete_id}")
async def get_athlete_progress(
    athlete_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    ath = await db.scalar(
        select(Athlete).where(
            Athlete.id == athlete_id,
            Athlete.workspace_id == auth.workspace.id,
            Athlete.deleted_at.is_(None),
        )
    )
    if ath is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Athlete not found")
    if auth.role_name == "athlete" and ath.user_id != auth.user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")

    sessions = (
        await db.scalars(
            select(AnalysisSession)
            .where(
                AnalysisSession.athlete_id == ath.id,
                AnalysisSession.status.in_(["completed", "partially_completed"]),
                AnalysisSession.deleted_at.is_(None),
            )
            .order_by(AnalysisSession.recorded_at.asc())
        )
    ).all()
    acts = {a.id: a for a in (await db.scalars(select(Activity))).all()}
    s_ids = [s.id for s in sessions]
    joints = (
        await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id.in_(s_ids or [uuid.uuid4()])))
    ).all()
    metrics = (
        await db.scalars(select(MovementMetric).where(MovementMetric.session_id.in_(s_ids or [uuid.uuid4()])))
    ).all()

    j_by_s: dict[uuid.UUID, dict[str, Any]] = {}
    for j in joints:
        j_by_s.setdefault(j.session_id, {})[j.joint_name] = {"min": j.min_value, "max": j.max_value, "rom": j.rom_value}

    m_by_s: dict[uuid.UUID, dict[str, Any]] = {}
    for m in metrics:
        m_by_s.setdefault(m.session_id, {})[m.metric_key] = m.value

    return {
        "athlete": {"id": str(ath.id), "full_name": ath.full_name, "primary_sport": ath.primary_sport},
        "timeline": [
            {
                "session_id": str(s.id),
                "title": s.title,
                "activity_slug": acts[s.activity_id].slug if s.activity_id in acts else "",
                "recorded_at": s.recorded_at.date().isoformat(),
                "is_demo": s.is_demo,
                "left_knee_rom": j_by_s.get(s.id, {}).get("left_knee_flexion", {}).get("rom"),
                "right_knee_rom": j_by_s.get(s.id, {}).get("right_knee_flexion", {}).get("rom"),
                "min_knee_angle": m_by_s.get(s.id, {}).get("min_squat_knee_angle_deg"),
                "repetitions": m_by_s.get(s.id, {}).get("repetition_count"),
                "symmetry_diff": m_by_s.get(s.id, {}).get("knee_flexion_symmetry_diff_deg"),
                "cadence_est": m_by_s.get(s.id, {}).get("cadence_spm_est"),
            }
            for s in sessions
        ],
    }

