"""Sports, Activities, Videos, Processing Jobs, Models, and Pose Prediction ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base, utc_now


class Sport(Base):
    __tablename__ = "sports"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)


class Activity(Base):
    __tablename__ = "activities"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    sport_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sports.id", ondelete="CASCADE"), index=True, nullable=False)
    slug: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    mvp_priority: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    sport: Mapped["Sport"] = relationship()


class UploadedVideo(Base):
    __tablename__ = "uploaded_videos"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False)
    uploaded_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(24), default="local", nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    original_filename_sanitized: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(120), nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    thumbnail_storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    annotated_storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    retention_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    metadata_record: Mapped["VideoMetadata | None"] = relationship(back_populates="video", uselist=False)


class VideoMetadata(Base):
    __tablename__ = "video_metadata"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    uploaded_video_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("uploaded_videos.id", ondelete="CASCADE"), unique=True, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    is_variable_fps: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    frame_count_estimated: Mapped[int] = mapped_column(Integer, nullable=False)
    codec: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    container_format: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    orientation_degrees: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    quality_warnings: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    probed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    video: Mapped["UploadedVideo"] = relationship(back_populates="metadata_record")


class ModelRegistry(Base):
    __tablename__ = "model_registry"
    __table_args__ = (
        UniqueConstraint("name", "variant", "version", name="uq_model_name_variant_version"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_key: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    variant: Mapped[str] = mapped_column(String(120), nullable=False)
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    source_repo: Mapped[str] = mapped_column(String(512), nullable=False)
    checkpoint_location: Mapped[str] = mapped_column(String(512), nullable=False)
    checkpoint_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    code_license: Mapped[str] = mapped_column(String(120), nullable=False)
    weight_license: Mapped[str] = mapped_column(String(255), nullable=False)
    commercial_status: Mapped[str] = mapped_column(String(40), nullable=False)
    keypoint_schema: Mapped[str] = mapped_column(String(64), nullable=False)
    input_resolution: Mapped[str] = mapped_column(String(64), nullable=False)
    hardware_requirements: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    selection_status: Mapped[str] = mapped_column(String(40), default="candidate", nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class ModelBenchmark(Base):
    __tablename__ = "model_benchmarks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_registry.id", ondelete="CASCADE"), index=True, nullable=False)
    benchmark_suite_name: Mapped[str] = mapped_column(String(120), nullable=False)
    dataset_or_clip_name: Mapped[str] = mapped_column(String(160), nullable=False)
    is_published_reference: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    hardware_profile: Mapped[str] = mapped_column(String(160), nullable=False)
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    visualization_storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class AnalysisSession(Base):
    __tablename__ = "analysis_sessions"
    __table_args__ = (
        Index("ix_sessions_workspace_athlete_created", "workspace_id", "athlete_id", "created_at"),
        Index("ix_sessions_workspace_status", "workspace_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False)
    athlete_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("athletes.id", ondelete="CASCADE"), index=True, nullable=False)
    coach_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("coaches.id", ondelete="SET NULL"), nullable=True)
    activity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("activities.id"), nullable=False)
    uploaded_video_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("uploaded_videos.id", ondelete="SET NULL"), nullable=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    camera_angle: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)
    target_person_bbox: Mapped[list[float] | None] = mapped_column(JSONB, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False)
    analysis_quality: Mapped[str] = mapped_column(String(32), default="moderate", nullable=False)
    quality_notes: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    model_2d_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_registry.id"), nullable=True)
    model_3d_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_registry.id"), nullable=True)
    pipeline_config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    has_2d_pose: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_3d_pose: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    demo_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    celery_task_id: Mapped[str | None] = mapped_column(String(120), index=True, nullable=True)
    stage: Mapped[str] = mapped_column(String(48), default="uploaded", nullable=False)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stage_timings_ms: Mapped[dict[str, float]] = mapped_column(JSONB, default=dict, nullable=False)
    peak_memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    device_used: Mapped[str] = mapped_column(String(64), default="cpu", nullable=False)
    error_stage: Mapped[str | None] = mapped_column(String(48), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class PosePrediction(Base):
    __tablename__ = "pose_predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analysis_sessions.id", ondelete="CASCADE"), index=True, nullable=False)
    model_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("model_registry.id"), nullable=True)
    dimension: Mapped[str] = mapped_column(String(8), nullable=False)  # 2d | 3d
    coordinate_system: Mapped[str] = mapped_column(String(48), nullable=False)
    is_calibrated_world: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    keypoint_schema: Mapped[str] = mapped_column(String(48), nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sampled_fps: Mapped[float] = mapped_column(Float, nullable=False)
    temporal_filter_type: Mapped[str] = mapped_column(String(32), default="one_euro", nullable=False)
    temporal_filter_params: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    artifact_storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    missing_landmark_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class PoseLandmark(Base):
    __tablename__ = "pose_landmarks"
    __table_args__ = (
        Index("ix_pose_landmarks_pred_frame", "pose_prediction_id", "frame_index"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    pose_prediction_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pose_predictions.id", ondelete="CASCADE"), index=True, nullable=False)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_ms: Mapped[float] = mapped_column(Float, nullable=False)
    is_keyframe: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    raw_landmarks_json: Mapped[list[Any]] = mapped_column(JSONB, default=list, nullable=False)
    smoothed_landmarks_json: Mapped[list[Any]] = mapped_column(JSONB, default=list, nullable=False)
    mean_frame_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

