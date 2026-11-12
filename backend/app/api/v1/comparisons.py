"""Session comparison, Dynamic Time Warping alignment, and reference movement endpoints."""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, require_roles
from app.cv.comparison.dtw import align_sessions_dtw
from app.models import Activity, AnalysisSession, Athlete, ComparisonSession, JointMeasurement, ReferenceMovement
from app.schemas.common import ComparisonCreateRequest, ReferenceCreateRequest
from app.services.storage import generate_storage_key, get_storage

router = APIRouter(tags=["Comparisons & References"])


@router.get("/references")
async def list_references(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    refs = (
        await db.scalars(
            select(ReferenceMovement).where(
                ReferenceMovement.workspace_id == auth.workspace.id,
                ReferenceMovement.deleted_at.is_(None),
            )
        )
    ).all()
    acts = {a.id: a for a in (await db.scalars(select(Activity))).all()}
    return [
        {
            "id": str(r.id),
            "title": r.title,
            "description": r.description,
            "activity_slug": acts[r.activity_id].slug if r.activity_id in acts else "",
            "activity_name": acts[r.activity_id].name if r.activity_id in acts else "",
            "source_session_id": str(r.source_session_id) if r.source_session_id else None,
            "camera_angle": r.camera_angle,
            "is_system_default": r.is_system_default,
        }
        for r in refs
    ]


@router.post("/references", status_code=status.HTTP_201_CREATED)
async def create_reference(
    body: ReferenceCreateRequest,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    act = await db.scalar(select(Activity).where(Activity.slug == body.activity_slug))
    if act is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Activity not found")
    src = await db.scalar(
        select(AnalysisSession).where(
            AnalysisSession.id == body.source_session_id,
            AnalysisSession.workspace_id == auth.workspace.id,
            AnalysisSession.deleted_at.is_(None),
        )
    )
    if src is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source session not found")

    ref = ReferenceMovement(
        workspace_id=auth.workspace.id,
        activity_id=act.id,
        title=body.title,
        description=body.description,
        source_session_id=src.id,
        camera_angle=body.camera_angle,
        created_by=auth.user.id,
    )
    db.add(ref)
    await db.commit()
    return {"id": str(ref.id), "title": ref.title}


@router.get("/comparisons")
async def list_comparisons(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(
            select(ComparisonSession)
            .where(ComparisonSession.workspace_id == auth.workspace.id)
            .order_by(ComparisonSession.created_at.desc())
        )
    ).all()
    sessions = {
        s.id: s
        for s in (
            await db.scalars(select(AnalysisSession).where(AnalysisSession.workspace_id == auth.workspace.id))
        ).all()
    }
    return [
        {
            "id": str(c.id),
            "primary_session_id": str(c.primary_session_id),
            "primary_title": sessions[c.primary_session_id].title if c.primary_session_id in sessions else "",
            "reference_session_id": str(c.reference_session_id) if c.reference_session_id else None,
            "reference_title": sessions[c.reference_session_id].title if c.reference_session_id in sessions else "",
            "alignment_method": c.alignment_method,
            "similarity_score": c.similarity_score,
            "summary_diffs": c.summary_diffs_json,
            "created_at": c.created_at.isoformat(),
        }
        for c in rows
    ]


@router.post("/comparisons", status_code=status.HTTP_201_CREATED)
async def create_comparison(
    body: ComparisonCreateRequest,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    s_primary = await db.scalar(
        select(AnalysisSession).where(
            AnalysisSession.id == body.primary_session_id,
            AnalysisSession.workspace_id == auth.workspace.id,
            AnalysisSession.deleted_at.is_(None),
        )
    )
    if s_primary is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Primary session not found")

    ref_sess_id = body.reference_session_id
    if not ref_sess_id and body.reference_movement_id:
        ref = await db.scalar(
            select(ReferenceMovement).where(
                ReferenceMovement.id == body.reference_movement_id,
                ReferenceMovement.workspace_id == auth.workspace.id,
            )
        )
        if ref is None or ref.source_session_id is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference movement unavailable")
        ref_sess_id = ref.source_session_id

    if not ref_sess_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide reference_session_id or reference_movement_id")

    s_ref = await db.scalar(
        select(AnalysisSession).where(
            AnalysisSession.id == ref_sess_id,
            AnalysisSession.workspace_id == auth.workspace.id,
            AnalysisSession.deleted_at.is_(None),
        )
    )
    if s_ref is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference session not found")

    j_a = {
        j.joint_name: {"series_deg": j.series_json, "rom_value": j.rom_value}
        for j in (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s_primary.id))).all()
    }
    j_b = {
        j.joint_name: {"series_deg": j.series_json, "rom_value": j.rom_value}
        for j in (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s_ref.id))).all()
    }
    dtw = align_sessions_dtw(
        j_a, j_b, camera_angle_a=s_primary.camera_angle, camera_angle_b=s_ref.camera_angle
    )
    art_key = generate_storage_key("processed", str(auth.workspace.id), "json")
    get_storage().save_bytes(art_key, json.dumps({"warping_path": dtw["warping_path"]}).encode("utf-8"))

    comp = ComparisonSession(
        workspace_id=auth.workspace.id,
        primary_session_id=s_primary.id,
        reference_session_id=s_ref.id,
        reference_movement_id=body.reference_movement_id,
        alignment_method="dtw",
        similarity_score=dtw["similarity_score"],
        similarity_methodology_json=dtw["similarity_methodology"],
        alignment_artifact_storage_key=art_key,
        summary_diffs_json={
            "weighted_mae_deg": dtw["weighted_mae_deg"],
            "per_joint_aligned_mae_deg": dtw["per_joint_aligned_mae_deg"],
            "rom_diffs_deg": dtw["rom_diffs_deg"],
            "warnings": dtw["warnings"],
            "similarity_label": dtw["similarity_label"],
        },
        created_by=auth.user.id,
    )
    db.add(comp)
    await db.commit()
    return await get_comparison_detail(comp.id, auth, db)


@router.get("/comparisons/{comparison_id}")
async def get_comparison_detail(
    comparison_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    comp = await db.scalar(
        select(ComparisonSession).where(
            ComparisonSession.id == comparison_id,
            ComparisonSession.workspace_id == auth.workspace.id,
        )
    )
    if comp is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Comparison not found")

    s_a = await db.scalar(select(AnalysisSession).where(AnalysisSession.id == comp.primary_session_id))
    s_b = await db.scalar(select(AnalysisSession).where(AnalysisSession.id == comp.reference_session_id)) if comp.reference_session_id else None
    ath_a = await db.scalar(select(Athlete).where(Athlete.id == s_a.athlete_id)) if s_a else None
    ath_b = await db.scalar(select(Athlete).where(Athlete.id == s_b.athlete_id)) if s_b else None

    j_a = {
        j.joint_name: {"label": j.label, "rom_value": j.rom_value, "min_value": j.min_value, "max_value": j.max_value, "series": j.series_json}
        for j in (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == comp.primary_session_id))).all()
    }
    j_b = (
        {
            j.joint_name: {"label": j.label, "rom_value": j.rom_value, "min_value": j.min_value, "max_value": j.max_value, "series": j.series_json}
            for j in (await db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == comp.reference_session_id))).all()
        }
        if comp.reference_session_id
        else {}
    )
    warping_path = []
    if comp.alignment_artifact_storage_key:
        try:
            warping_path = json.loads(get_storage().read_bytes(comp.alignment_artifact_storage_key).decode("utf-8")).get("warping_path", [])
        except Exception:
            warping_path = []

    return {
        "id": str(comp.id),
        "alignment_method": comp.alignment_method,
        "similarity_score": comp.similarity_score,
        "similarity_methodology": comp.similarity_methodology_json,
        "summary_diffs": comp.summary_diffs_json,
        "warping_path": warping_path,
        "primary_session": {
            "id": str(s_a.id),
            "title": s_a.title,
            "athlete_name": ath_a.full_name if ath_a else "",
            "uploaded_video_id": str(s_a.uploaded_video_id) if s_a.uploaded_video_id else None,
            "camera_angle": s_a.camera_angle,
            "joints": j_a,
        } if s_a else None,
        "reference_session": {
            "id": str(s_b.id),
            "title": s_b.title,
            "athlete_name": ath_b.full_name if ath_b else "",
            "uploaded_video_id": str(s_b.uploaded_video_id) if s_b.uploaded_video_id else None,
            "camera_angle": s_b.camera_angle,
            "joints": j_b,
        } if s_b else None,
    }

