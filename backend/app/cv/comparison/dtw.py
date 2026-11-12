"""Dynamic Time Warping (DTW) temporal alignment and session comparison engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

FEATURE_WEIGHTS: dict[str, float] = {
    "left_knee_flexion": 0.25,
    "right_knee_flexion": 0.25,
    "left_hip_flexion": 0.175,
    "right_hip_flexion": 0.175,
    "trunk_inclination": 0.15,
}


def _series_to_array(values: list[float | None]) -> np.ndarray:
    arr = np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr)
    idx = np.arange(len(arr))
    return np.interp(idx, idx[valid], arr[valid])


def align_sessions_dtw(
    angles_a: dict[str, dict[str, Any]],
    angles_b: dict[str, dict[str, Any]],
    camera_angle_a: str = "unknown",
    camera_angle_b: str = "unknown",
    band_ratio: float = 0.25,
) -> dict[str, Any]:
    """Align two sessions using multi-joint DTW and compute transparent difference metrics."""
    shared_keys = [k for k in FEATURE_WEIGHTS if k in angles_a and k in angles_b]
    if not shared_keys:
        shared_keys = [k for k in angles_a if k in angles_b]
    if not shared_keys:
        raise ValueError("Sessions share no comparable joint-angle channels.")

    weights = np.array([FEATURE_WEIGHTS.get(k, 1.0 / len(shared_keys)) for k in shared_keys], dtype=np.float64)
    weights /= np.sum(weights)

    mat_a = np.stack([_series_to_array(angles_a[k]["series_deg"]) for k in shared_keys], axis=1)  # (Ta, F)
    mat_b = np.stack([_series_to_array(angles_b[k]["series_deg"]) for k in shared_keys], axis=1)  # (Tb, F)

    n, m = mat_a.shape[0], mat_b.shape[0]
    band = max(abs(n - m) + 4, int(max(n, m) * band_ratio))

    # Weighted L1 angular cost matrix inside Sakoe-Chiba band
    inf = 1e12
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        j_lo = max(1, int(round(i * m / max(n, 1))) - band)
        j_hi = min(m, int(round(i * m / max(n, 1))) + band)
        for j in range(j_lo, j_hi + 1):
            cost = float(np.sum(weights * np.abs(mat_a[i - 1] - mat_b[j - 1])))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    # Backtrack warping path
    i, j = n, m
    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        choices = [
            (dp[i - 1, j - 1], i - 1, j - 1),
            (dp[i - 1, j], i - 1, j),
            (dp[i, j - 1], i, j - 1),
        ]
        _, ni, nj = min(choices, key=lambda x: x[0])
        i, j = ni, nj
    path.reverse()

    if not path:
        path = [(0, 0)]

    aligned_a = np.array([mat_a[a] for a, _ in path])
    aligned_b = np.array([mat_b[b] for _, b in path])
    per_joint_mae = {
        k: round(float(np.mean(np.abs(aligned_a[:, idx] - aligned_b[:, idx]))), 2)
        for idx, k in enumerate(shared_keys)
    }
    weighted_mae = float(np.mean(np.sum(weights * np.abs(aligned_a - aligned_b), axis=1)))
    # Monotonic exponential mapping from degrees MAE -> 0..100 Movement Similarity Score
    similarity_score = round(100.0 * math.exp(-weighted_mae / 25.0), 1)

    warnings: list[str] = []
    if camera_angle_a != camera_angle_b and "unknown" not in {camera_angle_a, camera_angle_b}:
        warnings.append(
            f"Camera angle mismatch ({camera_angle_a} vs {camera_angle_b}) may bias 2D joint angle comparison."
        )

    rom_diffs = {
        k: round(float(angles_a[k]["rom_value"]) - float(angles_b[k]["rom_value"]), 2)
        for k in shared_keys
    }

    return {
        "alignment_method": "dtw",
        "similarity_score": similarity_score,
        "similarity_label": "Movement Similarity Score (Experimental DTW Metric — not a measure of athletic ability)",
        "weighted_mae_deg": round(weighted_mae, 2),
        "per_joint_aligned_mae_deg": per_joint_mae,
        "rom_diffs_deg": rom_diffs,
        "warping_path": [[int(a), int(b)] for a, b in path],
        "warnings": warnings,
        "similarity_methodology": {
            "features_used": shared_keys,
            "weights": {k: round(float(w), 4) for k, w in zip(shared_keys, weights)},
            "normalization": "Degrees (weighted L1 angular discrepancy under Sakoe-Chiba DTW band)",
            "missing_data_handling": "Linear interpolation across isolated invalid frames prior to DTW alignment",
            "limitations": [
                "Sensitive to camera perspective differences between sessions.",
                "Measures kinematic curve similarity only, not athletic ability or injury risk.",
            ],
        },
    }

