"""Benchmark metric computations for 2D & 3D pose sequences."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.research.pose_benchmark.adapters.base import KeypointSchema, PoseFramePrediction


@dataclass
class BenchmarkMetrics:
    """Measured quantitative benchmark metrics collected from a real video run."""

    model_id: str
    clip_name: str
    frames_processed: int
    detection_success_rate: float
    cold_load_ms: float
    mean_inference_ms: float
    p50_inference_ms: float
    p95_inference_ms: float
    effective_fps: float
    peak_rss_mb: float
    mean_keypoint_confidence: float
    p10_keypoint_confidence: float
    missing_landmark_pct: float
    core_joint_missing_pct: float
    normalized_rms_jitter_2d: float
    supports_3d: bool
    bone_length_cv_3d: float | None = None
    jitter_3d: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CORE_BIOMECH_NAMES_17 = {
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
}


def compute_sequence_metrics(
    model_id: str,
    clip_name: str,
    predictions: list[PoseFramePrediction],
    schema: KeypointSchema,
    cold_load_ms: float,
    peak_rss_mb: float,
    confidence_threshold: float = 0.30,
) -> BenchmarkMetrics:
    """Compute latency, confidence, missing-joint rate, jitter, and 3D plausibility."""
    if not predictions:
        return BenchmarkMetrics(
            model_id=model_id,
            clip_name=clip_name,
            frames_processed=0,
            detection_success_rate=0.0,
            cold_load_ms=cold_load_ms,
            mean_inference_ms=0.0,
            p50_inference_ms=0.0,
            p95_inference_ms=0.0,
            effective_fps=0.0,
            peak_rss_mb=peak_rss_mb,
            mean_keypoint_confidence=0.0,
            p10_keypoint_confidence=0.0,
            missing_landmark_pct=100.0,
            core_joint_missing_pct=100.0,
            normalized_rms_jitter_2d=0.0,
            supports_3d=schema.supports_3d,
            error="No frames processed",
        )

    inf_times = np.array([p.inference_ms for p in predictions], dtype=np.float64)
    mean_ms = float(np.mean(inf_times))
    p50_ms = float(np.percentile(inf_times, 50))
    p95_ms = float(np.percentile(inf_times, 95))
    fps = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0

    detected_preds = [p for p in predictions if p.detection_found]
    det_rate = float(len(detected_preds) / len(predictions))

    if not detected_preds:
        return BenchmarkMetrics(
            model_id=model_id,
            clip_name=clip_name,
            frames_processed=len(predictions),
            detection_success_rate=0.0,
            cold_load_ms=cold_load_ms,
            mean_inference_ms=mean_ms,
            p50_inference_ms=p50_ms,
            p95_inference_ms=p95_ms,
            effective_fps=fps,
            peak_rss_mb=peak_rss_mb,
            mean_keypoint_confidence=0.0,
            p10_keypoint_confidence=0.0,
            missing_landmark_pct=100.0,
            core_joint_missing_pct=100.0,
            normalized_rms_jitter_2d=0.0,
            supports_3d=schema.supports_3d,
            error="No person detected in any frame",
        )

    scores = np.stack([p.scores_2d for p in detected_preds], axis=0)  # (T, N)
    coords_norm = np.stack([p.keypoints_2d_norm for p in detected_preds], axis=0)  # (T, N, 2)

    mean_conf = float(np.mean(scores))
    p10_conf = float(np.percentile(scores, 10))
    missing_pct = float(np.mean(scores < confidence_threshold) * 100.0)

    core_indices = [
        idx for idx, name in enumerate(schema.names) if name in CORE_BIOMECH_NAMES_17
    ]
    if core_indices:
        core_scores = scores[:, core_indices]
        core_missing_pct = float(np.mean(core_scores < confidence_threshold) * 100.0)
        eval_coords = coords_norm[:, core_indices, :]
        eval_scores = core_scores
    else:
        core_missing_pct = missing_pct
        eval_coords = coords_norm
        eval_scores = scores

    # Normalized RMS second-order finite difference (acceleration jitter) across confident frames
    if eval_coords.shape[0] >= 3:
        accel = eval_coords[2:] - 2.0 * eval_coords[1:-1] + eval_coords[:-2]
        valid_mask = (
            (eval_scores[2:] >= confidence_threshold)
            & (eval_scores[1:-1] >= confidence_threshold)
            & (eval_scores[:-2] >= confidence_threshold)
        )
        accel_mag = np.linalg.norm(accel, axis=-1)
        valid_accels = accel_mag[valid_mask]
        jitter_2d = float(np.sqrt(np.mean(valid_accels**2))) if valid_accels.size > 0 else 0.0
    else:
        jitter_2d = 0.0

    bone_cv_3d: float | None = None
    jitter_3d: float | None = None
    coords_3d_list = [p.keypoints_3d for p in detected_preds if p.keypoints_3d is not None]
    if schema.supports_3d and len(coords_3d_list) >= 3:
        coords_3d = np.stack(coords_3d_list, axis=0)  # (T, N, 3)
        # Measure bone length consistency across rigid limbs
        edge_cvs: list[float] = []
        for a, b in schema.skeleton_edges:
            if a < coords_3d.shape[1] and b < coords_3d.shape[1]:
                lengths = np.linalg.norm(coords_3d[:, a, :] - coords_3d[:, b, :], axis=-1)
                mean_len = float(np.mean(lengths))
                if mean_len > 1e-4:
                    edge_cvs.append(float(np.std(lengths) / mean_len))
        bone_cv_3d = float(np.mean(edge_cvs)) if edge_cvs else None
        accel3 = coords_3d[2:] - 2.0 * coords_3d[1:-1] + coords_3d[:-2]
        jitter_3d = float(np.sqrt(np.mean(np.sum(accel3**2, axis=-1))))

    return BenchmarkMetrics(
        model_id=model_id,
        clip_name=clip_name,
        frames_processed=len(predictions),
        detection_success_rate=round(det_rate, 4),
        cold_load_ms=round(cold_load_ms, 2),
        mean_inference_ms=round(mean_ms, 2),
        p50_inference_ms=round(p50_ms, 2),
        p95_inference_ms=round(p95_ms, 2),
        effective_fps=round(fps, 2),
        peak_rss_mb=round(peak_rss_mb, 2),
        mean_keypoint_confidence=round(mean_conf, 4),
        p10_keypoint_confidence=round(p10_conf, 4),
        missing_landmark_pct=round(missing_pct, 2),
        core_joint_missing_pct=round(core_missing_pct, 2),
        normalized_rms_jitter_2d=round(jitter_2d, 6),
        supports_3d=schema.supports_3d,
        bone_length_cv_3d=round(bone_cv_3d, 4) if bone_cv_3d is not None else None,
        jitter_3d=round(jitter_3d, 6) if jitter_3d is not None else None,
    )

