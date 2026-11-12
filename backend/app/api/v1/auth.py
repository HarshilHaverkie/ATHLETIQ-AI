"""Authentication & current-user workspace context endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rate_limit import limit_auth_requests
from app.core.rbac import AuthContext, get_current_auth, record_audit_log
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    verify_password,
)
from app.models import Role, User, Workspace, WorkspaceMember
from app.schemas.common import LoginRequest, RefreshRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/login", response_model=TokenResponse, dependencies=[Depends(limit_auth_requests)])
async def login(
    body: LoginRequest, request: Request, db: AsyncSession = Depends(get_db)
) -> TokenResponse:
    user = await db.scalar(
        select(User).where(User.email == body.email.lower(), User.deleted_at.is_(None))
    )
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    member = await db.scalar(
        select(WorkspaceMember).where(WorkspaceMember.user_id == user.id, WorkspaceMember.status == "active")
    )
    if member is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No active workspace access")

    ws = await db.scalar(select(Workspace).where(Workspace.id == member.workspace_id))
    role = await db.scalar(select(Role).where(Role.id == member.role_id))
    user.last_login_at = datetime.now(timezone.utc)
    await record_audit_log(
        db,
        workspace_id=member.workspace_id,
        actor_user_id=user.id,
        action="auth.login",
        resource_type="user",
        resource_id=str(user.id),
        request=request,
    )
    await db.commit()

    access = create_access_token(
        str(user.id),
        extra_claims={
            "workspace_id": str(member.workspace_id),
            "role": role.name if role else "viewer",
        },
    )
    refresh = create_refresh_token(str(user.id))
    return TokenResponse(
        access_token=access,
        refresh_token=refresh,
        user={
            "id": str(user.id),
            "email": user.email,
            "full_name": user.full_name,
            "role": role.name if role else "viewer",
            "workspace_id": str(member.workspace_id),
            "workspace_name": ws.name if ws else "Default Workspace",
        },
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(body: RefreshRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    try:
        payload = decode_token(body.refresh_token)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token")
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")

    user = await db.scalar(select(User).where(User.id == payload["sub"], User.deleted_at.is_(None)))
    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User unavailable")
    member = await db.scalar(
        select(WorkspaceMember).where(WorkspaceMember.user_id == user.id, WorkspaceMember.status == "active")
    )
    if member is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No workspace membership")
    ws = await db.scalar(select(Workspace).where(Workspace.id == member.workspace_id))
    role = await db.scalar(select(Role).where(Role.id == member.role_id))
    access = create_access_token(
        str(user.id),
        extra_claims={"workspace_id": str(member.workspace_id), "role": role.name if role else "viewer"},
    )
    return TokenResponse(
        access_token=access,
        refresh_token=create_refresh_token(str(user.id)),
        user={
            "id": str(user.id),
            "email": user.email,
            "full_name": user.full_name,
            "role": role.name if role else "viewer",
            "workspace_id": str(member.workspace_id),
            "workspace_name": ws.name if ws else "Default Workspace",
        },
    )


@router.get("/me")
async def get_me(auth: AuthContext = Depends(get_current_auth)) -> dict:
    return {
        "id": str(auth.user.id),
        "email": auth.user.email,
        "full_name": auth.user.full_name,
        "role": auth.role_name,
        "workspace_id": str(auth.workspace.id),
        "workspace_name": auth.workspace.name,
        "workspace_settings": auth.workspace.settings_json,
    }

