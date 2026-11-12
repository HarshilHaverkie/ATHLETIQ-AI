"""Bilateral left-right symmetry and inter-repetition consistency metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

SYMMETRY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("knee_flexion", "left_knee_flexion", "right_knee_flexion"),
    ("hip_flexion", "left_hip_flexion", "right_hip_flexion"),
    ("elbow_angle", "left_elbow_angle", "right_elbow_angle"),
    ("shoulder_angle", "left_shoulder_angle", "right_shoulder_angle"),
    ("ankle_angle", "left_ankle_angle", "right_ankle_angle"),
)


def compute_symmetry_metrics(angle_results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Measure observable bilateral differences without making medical diagnoses."""
    observations: list[dict[str, Any]] = []
    for base_key, left_key, right_key in SYMMETRY_PAIRS:
        if left_key not in angle_results or right_key not in angle_results:
            continue
        left = angle_results[left_key]
        right = angle_results[right_key]
        if left["valid_frame_pct"] < 30.0 or right["valid_frame_pct"] < 30.0:
            continue

        l_series = np.array(
            [np.nan if v is None else float(v) for v in left["series_deg"]], dtype=np.float32
        )
        r_series = np.array(
            [np.nan if v is None else float(v) for v in right["series_deg"]], dtype=np.float32
        )
        both_valid = np.isfinite(l_series) & np.isfinite(r_series)
        if not np.any(both_valid):
            continue

        diffs = np.abs(l_series[both_valid] - r_series[both_valid])
        mean_abs_diff = float(np.mean(diffs))
        max_abs_diff = float(np.max(diffs))
        rom_diff = abs(float(left["rom_value"]) - float(right["rom_value"]))
        min_angle_diff = abs(float(left["min_value"]) - float(right["min_value"]))

        # Find frame of maximum instantaneous difference
        diff_full = np.where(both_valid, np.abs(l_series - r_series), -1.0)
        peak_diff_frame = int(np.argmax(diff_full))

        observations.append(
            {
                "joint_group": base_key,
                "left_key": left_key,
                "right_key": right_key,
                "left_rom_deg": left["rom_value"],
                "right_rom_deg": right["rom_value"],
                "rom_diff_deg": round(rom_diff, 2),
                "left_min_deg": left["min_value"],
                "right_min_deg": right["min_value"],
                "min_angle_diff_deg": round(min_angle_diff, 2),
                "mean_instant_diff_deg": round(mean_abs_diff, 2),
                "max_instant_diff_deg": round(max_abs_diff, 2),
                "peak_diff_frame": peak_diff_frame,
                "paired_valid_pct": round(100.0 * float(np.mean(both_valid)), 2),
            }
        )
    return observations


def compute_repetition_consistency(repetitions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute inter-repetition consistency across detected movement cycles."""
    if len(repetitions) < 2:
        return {
            "rep_count": len(repetitions),
            "consistency_computable": False,
            "duration_cv_pct": None,
            "depth_sd_deg": None,
        }
    durations = np.array([r["duration_ms"] for r in repetitions], dtype=np.float64)
    min_angles = np.array(
        [r["min_primary_angle_deg"] for r in repetitions if r.get("min_primary_angle_deg") is not None],
        dtype=np.float64,
    )
    dur_mean = float(np.mean(durations))
    dur_cv = float(np.std(durations) / dur_mean * 100.0) if dur_mean > 1e-6 else 0.0
    depth_sd = float(np.std(min_angles)) if min_angles.size >= 2 else None
    return {
        "rep_count": len(repetitions),
        "consistency_computable": True,
        "mean_duration_ms": round(dur_mean, 1),
        "duration_cv_pct": round(dur_cv, 2),
        "depth_sd_deg": round(depth_sd, 2) if depth_sd is not None else None,
    }

