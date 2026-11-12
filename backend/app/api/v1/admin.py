"""Workspace administration, user/role management, settings, knowledge base, and audit logs."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth, record_audit_log, require_roles
from app.core.security import hash_password
from app.models import AuditLog, KnowledgeArticle, Role, User, WorkspaceMember
from app.schemas.common import RoleUpdateRequest, UserCreateAdmin, WorkspaceSettingsUpdate

router = APIRouter(prefix="/admin", tags=["Administration"])


@router.get("/users")
async def list_workspace_users(
    auth: AuthContext = Depends(require_roles("admin")), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    members = (
        await db.scalars(select(WorkspaceMember).where(WorkspaceMember.workspace_id == auth.workspace.id))
    ).all()
    users = {
        u.id: u
        for u in (
            await db.scalars(select(User).where(User.id.in_([m.user_id for m in members] or [uuid.uuid4()])))
        ).all()
    }
    roles = {r.id: r for r in (await db.scalars(select(Role))).all()}
    return [
        {
            "user_id": str(m.user_id),
            "email": users[m.user_id].email if m.user_id in users else "",
            "full_name": users[m.user_id].full_name if m.user_id in users else "",
            "role": roles[m.role_id].name if m.role_id in roles else "viewer",
            "status": m.status,
            "last_login_at": users[m.user_id].last_login_at.isoformat() if (m.user_id in users and users[m.user_id].last_login_at) else None,
        }
        for m in members
    ]


@router.post("/users", status_code=status.HTTP_201_CREATED)
async def create_workspace_user(
    body: UserCreateAdmin,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    role = await db.scalar(select(Role).where(Role.name == body.role_name))
    if role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Role not found")

    existing = await db.scalar(select(User).where(User.email == body.email.lower()))
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=body.email.lower(),
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        is_active=True,
    )
    db.add(user)
    await db.flush()
    db.add(
        WorkspaceMember(
            workspace_id=auth.workspace.id,
            user_id=user.id,
            role_id=role.id,
            invited_by=auth.user.id,
            status="active",
        )
    )
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="user.created",
        resource_type="user",
        resource_id=str(user.id),
        metadata={"email": user.email, "role": role.name},
        request=request,
    )
    await db.commit()
    return {"user_id": str(user.id), "email": user.email, "role": role.name}


@router.patch("/users/{user_id}/role")
async def update_user_role(
    user_id: uuid.UUID,
    body: RoleUpdateRequest,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    member = await db.scalar(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == auth.workspace.id,
            WorkspaceMember.user_id == user_id,
        )
    )
    if member is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace member not found")
    role = await db.scalar(select(Role).where(Role.name == body.role_name))
    if role is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Role not found")
    member.role_id = role.id
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="role.updated",
        resource_type="user",
        resource_id=str(user_id),
        metadata={"new_role": role.name},
        request=request,
    )
    await db.commit()
    return {"status": "updated", "role": role.name}


@router.get("/roles")
async def list_roles(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (await db.scalars(select(Role))).all()
    return [{"id": str(r.id), "name": r.name, "description": r.description, "is_system": r.is_system} for r in rows]


@router.get("/settings")
async def get_settings_endpoint(auth: AuthContext = Depends(get_current_auth)) -> dict[str, Any]:
    return {
        "workspace_id": str(auth.workspace.id),
        "workspace_name": auth.workspace.name,
        "settings": auth.workspace.settings_json,
    }


@router.patch("/settings")
async def update_settings_endpoint(
    body: WorkspaceSettingsUpdate,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    merged = dict(auth.workspace.settings_json or {})
    merged.update(body.model_dump(exclude_none=True))
    auth.workspace.settings_json = merged
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="workspace.settings_updated",
        resource_type="workspace",
        resource_id=str(auth.workspace.id),
        metadata=body.model_dump(exclude_none=True),
        request=request,
    )
    await db.commit()
    return {"workspace_id": str(auth.workspace.id), "settings": merged}


@router.get("/audit-logs")
async def list_audit_logs(
    auth: AuthContext = Depends(require_roles("admin")), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(
            select(AuditLog)
            .where(AuditLog.workspace_id == auth.workspace.id)
            .order_by(AuditLog.created_at.desc())
            .limit(100)
        )
    ).all()
    return [
        {
            "id": str(l.id),
            "actor_user_id": str(l.actor_user_id) if l.actor_user_id else None,
            "action": l.action,
            "resource_type": l.resource_type,
            "resource_id": l.resource_id,
            "ip_address": l.ip_address,
            "metadata": l.metadata_json,
            "created_at": l.created_at.isoformat(),
        }
        for l in rows
    ]


@router.get("/knowledge")
async def list_knowledge_articles(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (
        await db.scalars(select(KnowledgeArticle).where(KnowledgeArticle.is_published.is_(True)))
    ).all()
    return [
        {
            "id": str(k.id),
            "slug": k.slug,
            "title": k.title,
            "category": k.category,
            "content_markdown": k.content_markdown,
            "citations": k.citations_json,
        }
        for k in rows
    ]

