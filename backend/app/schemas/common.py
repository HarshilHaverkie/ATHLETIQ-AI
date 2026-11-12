"""Pydantic v2 request and response schemas for AthletiQ AI."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=4)


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: dict[str, Any]


class AthleteCreate(BaseModel):
    full_name: str = Field(min_length=2, max_length=160)
    primary_sport: str = Field(default="General Fitness", max_length=80)
    dominant_side: str = Field(default="unknown", pattern="^(left|right|ambidextrous|unknown)$")
    height_cm: float | None = Field(default=None, ge=80, le=250)
    date_of_birth: date | None = None
    is_minor: bool = False
    guardian_name: str | None = None
    guardian_consent_status: str = Field(
        default="not_required", pattern="^(not_required|pending|granted|revoked)$"
    )
    primary_coach_id: uuid.UUID | None = None
    notes: str = ""


class AthleteUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=160)
    primary_sport: str | None = None
    dominant_side: str | None = None
    height_cm: float | None = None
    guardian_consent_status: str | None = None
    notes: str | None = None


class SessionCreateRequest(BaseModel):
    athlete_id: uuid.UUID
    activity_slug: str
    uploaded_video_id: uuid.UUID
    title: str = Field(min_length=2, max_length=200)
    camera_angle: str = Field(default="side", pattern="^(front|side|rear|diagonal|unknown)$")
    target_person_bbox: list[float] | None = None
    model_2d_key: str | None = None
    model_3d_key: str | None = None
    temporal_filter: str = Field(default="one_euro", pattern="^(one_euro|kalman|savgol|ema|none)$")
    sample_fps: float = Field(default=30.0, ge=5.0, le=120.0)


class ComparisonCreateRequest(BaseModel):
    primary_session_id: uuid.UUID
    reference_session_id: uuid.UUID | None = None
    reference_movement_id: uuid.UUID | None = None


class ReferenceCreateRequest(BaseModel):
    activity_slug: str
    title: str = Field(min_length=2, max_length=200)
    description: str = ""
    source_session_id: uuid.UUID
    camera_angle: str = "side"


class AIExplainRequest(BaseModel):
    session_id: uuid.UUID
    question: str | None = Field(default=None, max_length=1000)


class ReportGenerateRequest(BaseModel):
    session_id: uuid.UUID
    comparison_id: uuid.UUID | None = None
    include_ai_explanation: bool = True


class WorkspaceSettingsUpdate(BaseModel):
    max_video_size_mb: int | None = Field(default=None, ge=10, le=2048)
    max_video_duration_seconds: int | None = Field(default=None, ge=5, le=1200)
    frame_sampling_fps: int | None = Field(default=None, ge=5, le=120)
    processing_quality: str | None = Field(default=None, pattern="^(fast|balanced|high)$")
    demo_mode: bool | None = None


class UserCreateAdmin(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=160)
    password: str = Field(min_length=8, max_length=128)
    role_name: str = Field(pattern="^(admin|coach|athlete|viewer)$")


class RoleUpdateRequest(BaseModel):
    role_name: str = Field(pattern="^(admin|coach|athlete|viewer)$")


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)

