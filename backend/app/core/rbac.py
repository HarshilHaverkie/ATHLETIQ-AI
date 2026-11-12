"""Workspace isolation, RBAC enforcement, and audit logging dependencies."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import decode_token
from app.models import AuditLog, Role, User, Workspace, WorkspaceMember

bearer_scheme = HTTPBearer(auto_error=False)

ROLE_HIERARCHY = {
    "admin": {"admin", "coach", "athlete", "viewer"},
    "coach": {"coach", "athlete", "viewer"},
    "athlete": {"athlete", "viewer"},
    "viewer": {"viewer"},
}


@dataclass
class AuthContext:
    user: User
    workspace: Workspace
    role_name: str
    member: WorkspaceMember


async def get_current_auth(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_workspace_id: str | None = Header(default=None),
    token_qs: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> AuthContext:
    raw_token: str | None = credentials.credentials if credentials else token_qs or request.query_params.get("token")
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")

    try:
        payload = decode_token(raw_token)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    if payload.get("type") != "access":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")

    try:
        user_id = uuid.UUID(str(payload["sub"]))
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token subject")

    user = await db.scalar(
        select(User).where(User.id == user_id, User.deleted_at.is_(None), User.is_active.is_(True))
    )
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")

    ws_id_str = x_workspace_id or payload.get("workspace_id")
    member_stmt = select(WorkspaceMember).where(
        WorkspaceMember.user_id == user.id,
        WorkspaceMember.status == "active",
    )
    if ws_id_str:
        try:
            ws_uuid = uuid.UUID(str(ws_id_str))
            member_stmt = member_stmt.where(WorkspaceMember.workspace_id == ws_uuid)
        except Exception:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid workspace ID")

    member = await db.scalar(member_stmt)
    if member is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No active workspace membership")

    workspace = await db.scalar(
        select(Workspace).where(Workspace.id == member.workspace_id, Workspace.deleted_at.is_(None))
    )
    role = await db.scalar(select(Role).where(Role.id == member.role_id))
    if workspace is None or role is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Workspace or role unavailable")

    return AuthContext(user=user, workspace=workspace, role_name=role.name, member=member)


def require_roles(*allowed_roles: str):
    """Enforce role eligibility at FastAPI route boundary."""

    async def _checker(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if auth.role_name not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{auth.role_name}' is not permitted for this action. Required: {list(allowed_roles)}",
            )
        return auth

    return _checker


async def record_audit_log(
    db: AsyncSession,
    *,
    workspace_id: uuid.UUID | None,
    actor_user_id: uuid.UUID | None,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    request: Request | None = None,
) -> None:
    log = AuditLog(
        workspace_id=workspace_id,
        actor_user_id=actor_user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=request.client.host if (request and request.client) else None,
        user_agent=request.headers.get("user-agent", "")[:255] if request else None,
        metadata_json=metadata or {},
    )
    db.add(log)

