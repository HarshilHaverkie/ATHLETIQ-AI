"""Optional AI explanation endpoints grounded strictly in verified session measurements."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.gemini_service import build_structured_analysis_snapshot, generate_gemini_explanation
from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, require_roles
from app.models import (
    Activity,
    AIExplanation,
    AnalysisSession,
    JointMeasurement,
    ModelRegistry,
    MovementMetric,
    MovementPhase,
    TechniqueObservation,
)
from app.schemas.common import AIExplainRequest

router = APIRouter(prefix="/ai", tags=["AI Explanations"])


@router.post("/explain", status_code=status.HTTP_201_CREATED)
async def explain_session(
    body: AIExplainRequest,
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

    act = await db.scalar(select(Activity).where(Activity.id == s.activity_id))
    m2d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_2d_id)) if s.model_2d_id else None
    m3d = await db.scalar(select(ModelRegistry).where(ModelRegistry.id == s.model_3d_id)) if s.model_3d_id else None

    metrics = [
        {"metric_key": m.metric_key, "label": m.label, "value": m.value, "unit": m.unit, "is_estimate": m.is_estimate, "confidence_level": m.confidence_level}
        for m in (await db.scalars(select(MovementMetric).where(MovementMetric.session_id == s.id))).all()
    ]
    joints = [
        {"joint_name": j.joint_name, "min_value": j.min_value, "max_value": j.max_value, "mean_value": j.mean_value, "rom_value": j.rom_value, "min_frame": j.min_frame, "max_frame": j.max_frame, "valid_frame_pct": j.valid_frame_pct}
        for j in (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s.id))).all()
    ]
    phases = [
        {"repetition_number": p.repetition_number, "phase_name": p.phase_name, "start_frame": p.start_frame, "end_frame": p.end_frame, "duration_ms": p.duration_ms}
        for p in (await db.scalars(select(MovementPhase).where(MovementPhase.session_id == s.id))).all()
    ]
    observations = [
        {"title": o.title, "category": o.category, "severity": o.severity, "description": o.description, "measured_value": o.measured_value, "unit": o.unit, "start_frame": o.start_frame, "end_frame": o.end_frame}
        for o in (await db.scalars(select(TechniqueObservation).where(TechniqueObservation.session_id == s.id))).all()
    ]

    snapshot = build_structured_analysis_snapshot(
        session_title=s.title,
        activity_name=act.name if act else "Movement",
        camera_angle=s.camera_angle,
        analysis_quality=s.analysis_quality,
        model_2d_name=f"{m2d.name} {m2d.variant}" if m2d else "Pose2D",
        model_3d_name=f"{m3d.name} {m3d.variant}" if m3d else None,
        has_3d_pose=s.has_3d_pose,
        metrics=metrics,
        joint_measurements=joints,
        phases=phases,
        observations=observations,
    )
    text, model_used, disclaimers = generate_gemini_explanation(snapshot, body.question)
    expl = AIExplanation(
        workspace_id=auth.workspace.id,
        session_id=s.id,
        prompt_type="coach_qa" if body.question else "session_summary",
        provider="google-genai",
        model_id=model_used,
        input_snapshot_json=snapshot,
        user_question=body.question,
        response_markdown=text,
        disclaimers_included=disclaimers,
        created_by=auth.user.id,
    )
    db.add(expl)
    await db.commit()
    return {
        "id": str(expl.id),
        "prompt_type": expl.prompt_type,
        "model_id": expl.model_id,
        "user_question": expl.user_question,
        "response_markdown": expl.response_markdown,
        "created_at": expl.created_at.isoformat(),
    }


@router.get("/session/{session_id}")
async def list_session_explanations(
    session_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(
            select(AIExplanation)
            .where(AIExplanation.session_id == session_id, AIExplanation.workspace_id == auth.workspace.id)
            .order_by(AIExplanation.created_at.desc())
        )
    ).all()
    return [
        {
            "id": str(e.id),
            "prompt_type": e.prompt_type,
            "model_id": e.model_id,
            "user_question": e.user_question,
            "response_markdown": e.response_markdown,
            "created_at": e.created_at.isoformat(),
        }
        for e in rows
    ]

