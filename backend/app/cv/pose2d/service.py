"""Production 2D pose estimation service wrapping selected PoseModelAdapter."""

from __future__ import annotations

from app.research.pose_benchmark.adapters.base import PoseModelAdapter
from app.research.pose_benchmark.adapters.mediapipe_adapter import MediaPipePoseAdapter
from app.research.pose_benchmark.adapters.movenet_adapter import MoveNetAdapter
from app.research.pose_benchmark.adapters.rtmpose_adapter import RTMPoseAdapter


def create_pose2d_adapter(model_key: str) -> PoseModelAdapter:
    """Instantiate the configured 2D pose adapter on demand (never loaded at startup)."""
    if model_key in {"rtmpose_s_coco", "rtmpose_m_coco", "rtmpose_l_coco", "rtmw_l_wholebody"}:
        return RTMPoseAdapter(model_key)
    if model_key in {"mediapipe_lite", "mediapipe_full", "mediapipe_heavy"}:
        return MediaPipePoseAdapter(model_key, running_mode="VIDEO")
    if model_key in {"movenet_lightning", "movenet_thunder"}:
        return MoveNetAdapter(model_key)
    raise ValueError(f"Unknown 2D pose model key: {model_key}")

