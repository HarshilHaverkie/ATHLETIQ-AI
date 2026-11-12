"""Production 3D pose estimation service using PoseMamba-L 2D-to-3D lifting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.research.pose_benchmark.adapters.base import (
    KeypointSchema,
    PoseFramePrediction,
    PreprocessContext,
)
from app.research.pose_benchmark.adapters.mediapipe_adapter import MediaPipePoseAdapter
from app.research.pose_benchmark.adapters.posemamba_adapter import PoseMambaLAdapter


@dataclass
class Pose3DSequenceResult:
    available: bool
    model_key: str | None
    coordinate_system: str  # root_relative_m | none
    is_calibrated_world: bool
    schema: KeypointSchema | None
    keypoints_3d: np.ndarray | None  # (T, N, 3)
    scores_3d: np.ndarray | None = None  # (T, N) mapped to 3D schema
    error_message: str | None = None


def estimate_3d_pose_sequence(
    model_key: str | None,
    frames_bgr: list[tuple[int, float, np.ndarray]],
    *,
    keypoints_2d_px: np.ndarray | None = None,
    scores_2d: np.ndarray | None = None,
    frame_width: int = 0,
    frame_height: int = 0,
    source_schema_name: str = "coco_17",
    existing_3d_from_2d: tuple[np.ndarray, KeypointSchema] | None = None,
) -> Pose3DSequenceResult:
    """Run active PoseMamba-L 2D-to-3D lifting (or explicit rollback when selected)."""
    settings = get_settings()
    if not settings.ENABLE_3D_POSE or not model_key or model_key in {"none", "deferred"}:
        return Pose3DSequenceResult(
            available=False,
            model_key=None,
            coordinate_system="none",
            is_calibrated_world=False,
            schema=None,
            keypoints_3d=None,
            error_message="3D estimation disabled or deferred for configuration/license compliance.",
        )

    # Active Primary Pipeline: PoseMamba-L 2D-to-3D Spatio-Temporal SSM Lifter
    if model_key in {"posemamba_l", "posemamba"}:
        if keypoints_2d_px is None or scores_2d is None or frame_width <= 0 or frame_height <= 0:
            return Pose3DSequenceResult(
                available=False,
                model_key=model_key,
                coordinate_system="none",
                is_calibrated_world=False,
                schema=None,
                keypoints_3d=None,
                error_message="PoseMamba-L requires valid 2D keypoints and frame dimensions.",
            )

        ckpt_dir = Path(settings.MODEL_CHECKPOINT_DIR) / "pose3d"
        adapter = PoseMambaLAdapter(
            checkpoint_dir=ckpt_dir,
            use_flip_tta=settings.POSEMAMBA_FLIP_TTA,
        )
        try:
            adapter.load_model(device=settings.POSE3D_DEVICE)
            schema = adapter.get_keypoint_schema()
            coords_3d, h36m_scores, _ = adapter.predict_sequence(
                keypoints_2d_px=keypoints_2d_px,
                scores_2d=scores_2d,
                width=frame_width,
                height=frame_height,
                source_schema=source_schema_name,
            )
            if coords_3d.shape[0] == 0 or not np.all(np.isfinite(coords_3d)):
                return Pose3DSequenceResult(
                    available=False,
                    model_key="posemamba_l",
                    coordinate_system="none",
                    is_calibrated_world=False,
                    schema=None,
                    keypoints_3d=None,
                    error_message="PoseMamba-L produced empty or non-finite 3D coordinates.",
                )
            return Pose3DSequenceResult(
                available=True,
                model_key="posemamba_l",
                coordinate_system="root_relative_m",
                is_calibrated_world=False,
                schema=schema,
                keypoints_3d=coords_3d,
                scores_3d=h36m_scores,
            )
        except Exception as exc:
            return Pose3DSequenceResult(
                available=False,
                model_key="posemamba_l",
                coordinate_system="none",
                is_calibrated_world=False,
                schema=None,
                keypoints_3d=None,
                error_message=f"PoseMamba-L 3D lifting failed gracefully: {exc}",
            )
        finally:
            adapter.release_resources()

    # Rollback-only MediaPipe 3D world pose path (only used when explicitly selected)
    if existing_3d_from_2d is not None and model_key in {"mediapipe_lite", "mediapipe_full", "mediapipe_heavy"}:
        arr3d, schema = existing_3d_from_2d
        return Pose3DSequenceResult(
            available=True,
            model_key=model_key,
            coordinate_system="root_relative_m",
            is_calibrated_world=False,
            schema=schema,
            keypoints_3d=arr3d,
            scores_3d=scores_2d,
        )

    if model_key in {"mediapipe_lite", "mediapipe_full", "mediapipe_heavy"}:
        adapter_mp = MediaPipePoseAdapter(model_key, running_mode="VIDEO")
        try:
            adapter_mp.load_model(device=settings.PROCESSING_DEVICE)
            schema = adapter_mp.get_keypoint_schema()
            seq_3d: list[np.ndarray] = []
            valid_frames = 0
            for idx, ts_ms, frame_bgr in frames_bgr:
                inp, fmeta = adapter_mp.preprocess(
                    frame_bgr, PreprocessContext(frame_index=idx, timestamp_ms=ts_ms)
                )
                raw = adapter_mp.predict(inp)
                pred: PoseFramePrediction = adapter_mp.postprocess(raw, fmeta)
                if pred.keypoints_3d is not None:
                    seq_3d.append(pred.keypoints_3d)
                    valid_frames += 1
                else:
                    seq_3d.append(np.zeros((schema.num_keypoints, 3), dtype=np.float32))
            if valid_frames == 0:
                return Pose3DSequenceResult(
                    available=False,
                    model_key=model_key,
                    coordinate_system="none",
                    is_calibrated_world=False,
                    schema=None,
                    keypoints_3d=None,
                    error_message="Rollback MediaPipe 3D detected no valid world poses.",
                )
            return Pose3DSequenceResult(
                available=True,
                model_key=model_key,
                coordinate_system="root_relative_m",
                is_calibrated_world=False,
                schema=schema,
                keypoints_3d=np.stack(seq_3d, axis=0),
                scores_3d=scores_2d,
            )
        except Exception as exc:
            return Pose3DSequenceResult(
                available=False,
                model_key=model_key,
                coordinate_system="none",
                is_calibrated_world=False,
                schema=None,
                keypoints_3d=None,
                error_message=f"Rollback MediaPipe 3D estimation failed gracefully: {exc}",
            )
        finally:
            adapter_mp.release_resources()

    if settings.REMOTE_INFERENCE_URL:
        return Pose3DSequenceResult(
            available=False,
            model_key=model_key,
            coordinate_system="none",
            is_calibrated_world=False,
            schema=None,
            keypoints_3d=None,
            error_message=f"Remote 3D GPU inference endpoint configured ({settings.REMOTE_INFERENCE_URL}) for '{model_key}'.",
        )

    return Pose3DSequenceResult(
        available=False,
        model_key=model_key,
        coordinate_system="none",
        is_calibrated_world=False,
        schema=None,
        keypoints_3d=None,
        error_message=f"3D model '{model_key}' is deferred or unsupported in local active pipeline.",
    )
