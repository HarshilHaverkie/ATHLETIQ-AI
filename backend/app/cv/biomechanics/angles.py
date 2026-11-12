"""Deterministic vector geometry joint-angle & angular-velocity calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.research.pose_benchmark.adapters.base import KeypointSchema

DEFAULT_MIN_LANDMARK_CONFIDENCE = 0.35
DEFAULT_MIN_VALID_FRAME_PCT = 50.0


@dataclass(frozen=True)
class AngleDefinition:
    """Named biomechanical angle specified by three joints (A-B-C) or trunk inclination."""

    key: str
    label: str
    side: str  # left | right | center
    kind: str  # joint_3pt | segment_vertical
    joints: tuple[str, ...]  # (A, B, C) for joint_3pt; (base_l, base_r, top_l, top_r) for trunk
    unit: str = "degrees"


SQUAT_ANGLES: tuple[AngleDefinition, ...] = (
    AngleDefinition("left_knee_flexion", "Left Knee Angle", "left", "joint_3pt", ("left_hip", "left_knee", "left_ankle")),
    AngleDefinition("right_knee_flexion", "Right Knee Angle", "right", "joint_3pt", ("right_hip", "right_knee", "right_ankle")),
    AngleDefinition("left_hip_flexion", "Left Hip Angle", "left", "joint_3pt", ("left_shoulder", "left_hip", "left_knee")),
    AngleDefinition("right_hip_flexion", "Right Hip Angle", "right", "joint_3pt", ("right_shoulder", "right_hip", "right_knee")),
    AngleDefinition("left_elbow_angle", "Left Elbow Angle", "left", "joint_3pt", ("left_shoulder", "left_elbow", "left_wrist")),
    AngleDefinition("right_elbow_angle", "Right Elbow Angle", "right", "joint_3pt", ("right_shoulder", "right_elbow", "right_wrist")),
    AngleDefinition("trunk_inclination", "Trunk Inclination (vs Vertical)", "center", "segment_vertical", ("left_hip", "right_hip", "left_shoulder", "right_shoulder")),
)

RUNNING_ANGLES: tuple[AngleDefinition, ...] = (
    AngleDefinition("left_knee_flexion", "Left Knee Angle", "left", "joint_3pt", ("left_hip", "left_knee", "left_ankle")),
    AngleDefinition("right_knee_flexion", "Right Knee Angle", "right", "joint_3pt", ("right_hip", "right_knee", "right_ankle")),
    AngleDefinition("left_hip_flexion", "Left Hip Angle", "left", "joint_3pt", ("left_shoulder", "left_hip", "left_knee")),
    AngleDefinition("right_hip_flexion", "Right Hip Angle", "right", "joint_3pt", ("right_shoulder", "right_hip", "right_knee")),
    AngleDefinition("left_elbow_angle", "Left Arm Swing Elbow", "left", "joint_3pt", ("left_shoulder", "left_elbow", "left_wrist")),
    AngleDefinition("right_elbow_angle", "Right Arm Swing Elbow", "right", "joint_3pt", ("right_shoulder", "right_elbow", "right_wrist")),
    AngleDefinition("left_shoulder_angle", "Left Shoulder Angle", "left", "joint_3pt", ("left_hip", "left_shoulder", "left_elbow")),
    AngleDefinition("right_shoulder_angle", "Right Shoulder Angle", "right", "joint_3pt", ("right_hip", "right_shoulder", "right_elbow")),
    AngleDefinition("trunk_inclination", "Trunk Lean (vs Vertical)", "center", "segment_vertical", ("left_hip", "right_hip", "left_shoulder", "right_shoulder")),
)

CRICKET_ANGLES: tuple[AngleDefinition, ...] = (
    AngleDefinition("left_elbow_angle", "Left Elbow Angle", "left", "joint_3pt", ("left_shoulder", "left_elbow", "left_wrist")),
    AngleDefinition("right_elbow_angle", "Right Elbow Angle", "right", "joint_3pt", ("right_shoulder", "right_elbow", "right_wrist")),
    AngleDefinition("left_shoulder_angle", "Left Shoulder Angle", "left", "joint_3pt", ("left_hip", "left_shoulder", "left_elbow")),
    AngleDefinition("right_shoulder_angle", "Right Shoulder Angle", "right", "joint_3pt", ("right_hip", "right_shoulder", "right_elbow")),
    AngleDefinition("left_knee_flexion", "Left Knee Angle", "left", "joint_3pt", ("left_hip", "left_knee", "left_ankle")),
    AngleDefinition("right_knee_flexion", "Right Knee Angle", "right", "joint_3pt", ("right_hip", "right_knee", "right_ankle")),
    AngleDefinition("trunk_inclination", "Trunk Inclination", "center", "segment_vertical", ("left_hip", "right_hip", "left_shoulder", "right_shoulder")),
)

BADMINTON_ANGLES: tuple[AngleDefinition, ...] = CRICKET_ANGLES
JUMP_ANGLES: tuple[AngleDefinition, ...] = SQUAT_ANGLES


def get_activity_angle_defs(activity_slug: str) -> tuple[AngleDefinition, ...]:
    mapping = {
        "squat": SQUAT_ANGLES,
        "running": RUNNING_ANGLES,
        "cricket_batting": CRICKET_ANGLES,
        "badminton_overhead": BADMINTON_ANGLES,
        "jump_landing": JUMP_ANGLES,
    }
    return mapping.get(activity_slug, SQUAT_ANGLES)


def _angle_3pt(a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-4) -> float | None:
    u = a - b
    v = c - b
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < eps or nv < eps:
        return None
    cos_val = float(np.dot(u, v) / (nu * nv))
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(np.degrees(np.arccos(cos_val)))


def _trunk_vertical_angle(
    hip_mid: np.ndarray, shoulder_mid: np.ndarray, eps: float = 1e-4
) -> float | None:
    vec = shoulder_mid - hip_mid
    nrm = float(np.linalg.norm(vec))
    if nrm < eps:
        return None
    # In image coords y grows downward, so upward vertical unit vector is (0, -1) (or (0, -1, 0) in MP world)
    up = np.zeros_like(vec)
    up[1] = -1.0
    cos_val = float(np.dot(vec, up) / nrm)
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(np.degrees(np.arccos(cos_val)))


def compute_joint_angles(
    coords: np.ndarray,  # (T, N, D) normalized or pixel coords
    scores: np.ndarray,  # (T, N)
    timestamps_ms: np.ndarray,  # (T,)
    schema: KeypointSchema,
    angle_defs: tuple[AngleDefinition, ...],
    min_confidence: float = DEFAULT_MIN_LANDMARK_CONFIDENCE,
    coordinate_basis: str = "2d_image_plane",
) -> dict[str, dict[str, Any]]:
    """Compute confidence-gated joint-angle time series, summaries, and angular velocities."""
    name_to_idx = {name: idx for idx, name in enumerate(schema.names)}
    t_steps = coords.shape[0]
    ts_s = timestamps_ms.astype(np.float64) / 1000.0
    results: dict[str, dict[str, Any]] = {}

    # Optional ankle-heel-toe dorsiflexion angle if schema includes foot landmarks (e.g., BlazePose-33)
    all_defs = list(angle_defs)
    if "left_foot_index" in name_to_idx and "left_ankle" in name_to_idx:
        all_defs.extend(
            [
                AngleDefinition("left_ankle_angle", "Left Ankle Angle", "left", "joint_3pt", ("left_knee", "left_ankle", "left_foot_index")),
                AngleDefinition("right_ankle_angle", "Right Ankle Angle", "right", "joint_3pt", ("right_knee", "right_ankle", "right_foot_index")),
            ]
        )

    for adef in all_defs:
        if any(j not in name_to_idx for j in adef.joints):
            continue
        idxs = [name_to_idx[j] for j in adef.joints]
        series = np.full((t_steps,), np.nan, dtype=np.float32)

        for t in range(t_steps):
            if any(scores[t, i] < min_confidence for i in idxs):
                continue
            if adef.kind == "joint_3pt":
                val = _angle_3pt(coords[t, idxs[0]], coords[t, idxs[1]], coords[t, idxs[2]])
            else:
                hip_mid = 0.5 * (coords[t, idxs[0]] + coords[t, idxs[1]])
                sh_mid = 0.5 * (coords[t, idxs[2]] + coords[t, idxs[3]])
                val = _trunk_vertical_angle(hip_mid, sh_mid)
            if val is not None and np.isfinite(val):
                series[t] = val

        valid_mask = np.isfinite(series)
        valid_count = int(np.sum(valid_mask))
        valid_pct = round(100.0 * valid_count / max(t_steps, 1), 2)

        # Compute angular velocity only across consecutive valid timestamps
        vel = np.full((t_steps,), np.nan, dtype=np.float32)
        for t in range(1, t_steps - 1):
            if valid_mask[t - 1] and valid_mask[t + 1]:
                dt = float(ts_s[t + 1] - ts_s[t - 1])
                if dt > 1e-4:
                    vel[t] = float((series[t + 1] - series[t - 1]) / dt)

        if valid_count > 0:
            valid_vals = series[valid_mask]
            min_v = float(np.min(valid_vals))
            max_v = float(np.max(valid_vals))
            mean_v = float(np.mean(valid_vals))
            rom_v = float(max_v - min_v)
            # Indices of min/max among valid frames
            safe_for_min = np.where(valid_mask, series, np.inf)
            safe_for_max = np.where(valid_mask, series, -np.inf)
            min_frame = int(np.argmin(safe_for_min))
            max_frame = int(np.argmax(safe_for_max))
            peak_vel = (
                float(np.nanmax(np.abs(vel)))
                if np.any(np.isfinite(vel))
                else 0.0
            )
        else:
            min_v = max_v = mean_v = rom_v = peak_vel = 0.0
            min_frame = max_frame = 0

        results[adef.key] = {
            "joint_name": adef.key,
            "label": adef.label,
            "side": adef.side,
            "unit": adef.unit,
            "coordinate_basis": coordinate_basis,
            "source_joints": list(adef.joints),
            "min_value": round(min_v, 2),
            "max_value": round(max_v, 2),
            "mean_value": round(mean_v, 2),
            "rom_value": round(rom_v, 2),
            "min_frame": min_frame,
            "max_frame": max_frame,
            "peak_angular_velocity_deg_s": round(peak_vel, 2),
            "valid_frame_pct": valid_pct,
            "series_deg": [None if not np.isfinite(v) else round(float(v), 2) for v in series],
            "velocity_deg_s": [None if not np.isfinite(v) else round(float(v), 2) for v in vel],
        }

    return results

