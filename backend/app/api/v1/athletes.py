"""Workspace-isolated Athlete, Coach, Sport, and Activity endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, record_audit_log, require_roles
from app.models import Activity, Athlete, Coach, Sport
from app.schemas.common import AthleteCreate, AthleteUpdate

router = APIRouter(tags=["Athletes & Sports"])


def _athlete_dict(a: Athlete) -> dict[str, Any]:
    return {
        "id": str(a.id),
        "workspace_id": str(a.workspace_id),
        "user_id": str(a.user_id) if a.user_id else None,
        "primary_coach_id": str(a.primary_coach_id) if a.primary_coach_id else None,
        "full_name": a.full_name,
        "date_of_birth": a.date_of_birth.isoformat() if a.date_of_birth else None,
        "is_minor": a.is_minor,
        "guardian_name": a.guardian_name,
        "guardian_consent_status": a.guardian_consent_status,
        "dominant_side": a.dominant_side,
        "height_cm": float(a.height_cm) if a.height_cm is not None else None,
        "primary_sport": a.primary_sport,
        "notes": a.notes,
        "is_demo": a.is_demo,
        "created_at": a.created_at.isoformat(),
    }


@router.get("/athletes")
async def list_athletes(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    stmt = select(Athlete).where(
        Athlete.workspace_id == auth.workspace.id,
        Athlete.deleted_at.is_(None),
    )
    if auth.role_name == "athlete":
        stmt = stmt.where(Athlete.user_id == auth.user.id)
    rows = (await db.scalars(stmt.order_by(Athlete.created_at.desc()))).all()
    return [_athlete_dict(a) for a in rows]


@router.post("/athletes", status_code=status.HTTP_201_CREATED)
async def create_athlete(
    body: AthleteCreate,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    if body.is_minor and body.guardian_consent_status != "granted":
        # Allow creating minor profile with pending consent, but record clearly
        pass

    athlete = Athlete(
        workspace_id=auth.workspace.id,
        primary_coach_id=body.primary_coach_id,
        full_name=body.full_name,
        date_of_birth=body.date_of_birth,
        is_minor=body.is_minor,
        guardian_name=body.guardian_name,
        guardian_consent_status=body.guardian_consent_status,
        guardian_consent_recorded_at=(
            datetime.now(timezone.utc) if body.guardian_consent_status == "granted" else None
        ),
        dominant_side=body.dominant_side,
        height_cm=body.height_cm,
        primary_sport=body.primary_sport,
        notes=body.notes,
        is_demo=False,
    )
    db.add(athlete)
    await db.flush()
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="athlete.created",
        resource_type="athlete",
        resource_id=str(athlete.id),
        metadata={"full_name": athlete.full_name},
        request=request,
    )
    await db.commit()
    await db.refresh(athlete)
    return _athlete_dict(athlete)


@router.get("/athletes/{athlete_id}")
async def get_athlete(
    athlete_id: uuid.UUID,
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    athlete = await db.scalar(
        select(Athlete).where(
            Athlete.id == athlete_id,
            Athlete.workspace_id == auth.workspace.id,
            Athlete.deleted_at.is_(None),
        )
    )
    if athlete is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Athlete not found")
    if auth.role_name == "athlete" and athlete.user_id != auth.user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
    return _athlete_dict(athlete)


@router.patch("/athletes/{athlete_id}")
async def update_athlete(
    athlete_id: uuid.UUID,
    body: AthleteUpdate,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    athlete = await db.scalar(
        select(Athlete).where(
            Athlete.id == athlete_id,
            Athlete.workspace_id == auth.workspace.id,
            Athlete.deleted_at.is_(None),
        )
    )
    if athlete is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Athlete not found")
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(athlete, k, v)
    if body.guardian_consent_status == "granted":
        athlete.guardian_consent_recorded_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(athlete)
    return _athlete_dict(athlete)


@router.delete("/athletes/{athlete_id}")
async def delete_athlete(
    athlete_id: uuid.UUID,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    athlete = await db.scalar(
        select(Athlete).where(
            Athlete.id == athlete_id,
            Athlete.workspace_id == auth.workspace.id,
            Athlete.deleted_at.is_(None),
        )
    )
    if athlete is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Athlete not found")
    athlete.deleted_at = datetime.now(timezone.utc)
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="athlete.deleted",
        resource_type="athlete",
        resource_id=str(athlete.id),
        request=request,
    )
    await db.commit()
    return {"status": "deleted"}


@router.get("/coaches")
async def list_coaches(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(
            select(Coach).where(Coach.workspace_id == auth.workspace.id, Coach.deleted_at.is_(None))
        )
    ).all()
    return [
        {
            "id": str(c.id),
            "full_name": c.full_name,
            "specialties": c.specialties,
            "credentials": c.credentials,
            "bio": c.bio,
            "is_demo": c.is_demo,
        }
        for c in rows
    ]


@router.get("/sports")
async def list_sports(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (await db.scalars(select(Sport).where(Sport.is_active.is_(True)))).all()
    return [{"id": str(s.id), "slug": s.slug, "name": s.name, "description": s.description} for s in rows]


@router.get("/activities")
async def list_activities(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (await db.scalars(select(Activity).where(Activity.is_active.is_(True)).order_by(Activity.mvp_priority))).all()
    sports = {s.id: s for s in (await db.scalars(select(Sport))).all()}
    return [
        {
            "id": str(a.id),
            "slug": a.slug,
            "name": a.name,
            "sport_slug": sports[a.sport_id].slug if a.sport_id in sports else "",
            "sport_name": sports[a.sport_id].name if a.sport_id in sports else "",
            "mvp_priority": a.mvp_priority,
            "config": a.config_json,
        }
        for a in rows
    ]

