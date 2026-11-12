"""Sport-specific deterministic movement phase segmentation and repetition detection."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks

from app.research.pose_benchmark.adapters.base import KeypointSchema


def _extract_angle_series(angle_results: dict[str, dict[str, Any]], key: str) -> np.ndarray | None:
    if key not in angle_results:
        return None
    return np.array(
        [np.nan if v is None else float(v) for v in angle_results[key]["series_deg"]],
        dtype=np.float32,
    )


def _mean_bilateral_angle(
    angle_results: dict[str, dict[str, Any]], left_key: str, right_key: str
) -> np.ndarray | None:
    l_arr = _extract_angle_series(angle_results, left_key)
    r_arr = _extract_angle_series(angle_results, right_key)
    if l_arr is None and r_arr is None:
        return None
    if l_arr is None:
        return r_arr
    if r_arr is None:
        return l_arr
    stacked = np.stack([l_arr, r_arr], axis=0)
    with np.errstate(all="ignore"):
        return np.nanmean(stacked, axis=0)


def segment_squat_movements(
    angle_results: dict[str, dict[str, Any]],
    timestamps_ms: np.ndarray,
    standing_threshold_deg: float = 158.0,
    min_flexion_depth_deg: float = 135.0,
    min_rep_duration_ms: float = 650.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect complete squat cycles (standing -> descent -> bottom -> ascent -> standing)."""
    knee_avg = _mean_bilateral_angle(angle_results, "left_knee_flexion", "right_knee_flexion")
    if knee_avg is None or len(knee_avg) < 10:
        return [], []

    valid = np.isfinite(knee_avg)
    if int(np.sum(valid)) < 10:
        return [], []

    # Interpolate brief gaps solely for smooth cycle detection (raw gaps remain in angle_results)
    idx_all = np.arange(len(knee_avg))
    interp_knee = np.interp(idx_all, idx_all[valid], knee_avg[valid])

    # Find local minima in knee angle (bottom positions of squats)
    min_dist_frames = max(5, int(round(min_rep_duration_ms / max(float(np.median(np.diff(timestamps_ms))), 16.0))))
    valleys, _ = find_peaks(-interp_knee, prominence=18.0, distance=min_dist_frames)

    phases: list[dict[str, Any]] = []
    repetitions: list[dict[str, Any]] = []
    rep_num = 0
    prev_end_idx = 0

    for valley_idx in valleys:
        bottom_angle = float(interp_knee[valley_idx])
        if bottom_angle > min_flexion_depth_deg:
            # Shallow knee bend; reject as noise / non-repetition
            continue

        # Walk backward to find descent start (last frame >= standing_threshold or local max)
        start_idx = valley_idx
        while start_idx > prev_end_idx and interp_knee[start_idx] < standing_threshold_deg:
            start_idx -= 1
        # Refine start to local peak just before descent
        search_lo = max(prev_end_idx, start_idx - 10)
        if start_idx > search_lo:
            start_idx = int(search_lo + np.argmax(interp_knee[search_lo : start_idx + 1]))

        # Walk forward to find ascent completion
        end_idx = valley_idx
        n_frames = len(interp_knee)
        while end_idx < n_frames - 1 and interp_knee[end_idx] < standing_threshold_deg:
            end_idx += 1
        search_hi = min(n_frames - 1, end_idx + 10)
        if search_hi > end_idx:
            end_idx = int(end_idx + np.argmax(interp_knee[end_idx : search_hi + 1]))

        total_dur_ms = float(timestamps_ms[end_idx] - timestamps_ms[start_idx])
        # Verify complete cycle: must drop meaningfully and recover toward standing
        start_ang = float(interp_knee[start_idx])
        end_ang = float(interp_knee[end_idx])
        if total_dur_ms < min_rep_duration_ms:
            continue
        if (start_ang - bottom_angle) < 22.0 or (end_ang - bottom_angle) < 18.0:
            continue

        rep_num += 1
        # Define bottom window (+/- 8 deg of bottom angle or +/- 2 frames)
        bottom_lo = valley_idx
        while bottom_lo > start_idx and interp_knee[bottom_lo - 1] <= bottom_angle + 5.0:
            bottom_lo -= 1
        bottom_hi = valley_idx
        while bottom_hi < end_idx and interp_knee[bottom_hi + 1] <= bottom_angle + 5.0:
            bottom_hi += 1

        if start_idx > prev_end_idx:
            phases.append(
                _make_phase(None, "standing", prev_end_idx, start_idx, timestamps_ms, 0.85)
            )
        phases.append(_make_phase(rep_num, "descent", start_idx, bottom_lo, timestamps_ms, 0.90))
        phases.append(_make_phase(rep_num, "bottom", bottom_lo, bottom_hi, timestamps_ms, 0.92))
        phases.append(_make_phase(rep_num, "ascent", bottom_hi, end_idx, timestamps_ms, 0.90))

        descent_ms = float(timestamps_ms[valley_idx] - timestamps_ms[start_idx])
        ascent_ms = float(timestamps_ms[end_idx] - timestamps_ms[valley_idx])
        repetitions.append(
            {
                "repetition_number": rep_num,
                "start_frame": int(start_idx),
                "bottom_frame": int(valley_idx),
                "end_frame": int(end_idx),
                "start_ms": round(float(timestamps_ms[start_idx]), 1),
                "end_ms": round(float(timestamps_ms[end_idx]), 1),
                "duration_ms": round(total_dur_ms, 1),
                "descent_ms": round(descent_ms, 1),
                "ascent_ms": round(ascent_ms, 1),
                "tempo_ratio_descent_to_ascent": round(descent_ms / max(ascent_ms, 1.0), 2),
                "min_primary_angle_deg": round(bottom_angle, 2),
            }
        )
        prev_end_idx = end_idx

    if prev_end_idx < len(interp_knee) - 1:
        phases.append(
            _make_phase(None, "return_to_standing", prev_end_idx, len(interp_knee) - 1, timestamps_ms, 0.85)
        )

    return phases, repetitions


def segment_running_cycles(
    coords: np.ndarray,
    scores: np.ndarray,
    timestamps_ms: np.ndarray,
    schema: KeypointSchema,
    angle_results: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Segment running stride phases via ankle trajectory & knee flexion peaks."""
    name_to_idx = {n: i for i, n in enumerate(schema.names)}
    if "left_ankle" not in name_to_idx or "right_ankle" not in name_to_idx:
        return [], {"cadence_spm_est": None, "step_count": 0}

    la, ra = name_to_idx["left_ankle"], name_to_idx["right_ankle"]
    # Relative horizontal separation between ankles oscillates at step frequency
    valid = (scores[:, la] >= 0.3) & (scores[:, ra] >= 0.3)
    if int(np.sum(valid)) < 8:
        return [], {"cadence_spm_est": None, "step_count": 0}

    ankle_sep = np.abs(coords[:, la, 0] - coords[:, ra, 0])
    idx_all = np.arange(len(ankle_sep))
    sep_smooth = np.interp(idx_all, idx_all[valid], ankle_sep[valid])
    dt_med = max(float(np.median(np.diff(timestamps_ms))), 10.0)
    min_step_frames = max(3, int(round(180.0 / dt_med)))
    peaks, _ = find_peaks(sep_smooth, prominence=0.02, distance=min_step_frames)

    phases: list[dict[str, Any]] = []
    cycle_names = ("foot_strike", "stance", "push_off", "swing")
    for k in range(len(peaks) - 1):
        s, e = int(peaks[k]), int(peaks[k + 1])
        span = max(e - s, 4)
        q1 = s + max(1, span // 6)
        q2 = s + max(2, span // 2)
        q3 = s + max(3, (3 * span) // 4)
        phases.append(_make_phase(k + 1, cycle_names[0], s, q1, timestamps_ms, 0.75))
        phases.append(_make_phase(k + 1, cycle_names[1], q1, q2, timestamps_ms, 0.75))
        phases.append(_make_phase(k + 1, cycle_names[2], q2, q3, timestamps_ms, 0.72))
        phases.append(_make_phase(k + 1, cycle_names[3], q3, e, timestamps_ms, 0.78))

    total_s = max(float(timestamps_ms[-1] - timestamps_ms[0]) / 1000.0, 0.1)
    fps_est = float(len(timestamps_ms) / total_s)
    step_count = int(len(peaks))
    cadence_est: float | None = None
    if step_count >= 4 and fps_est >= 20.0:
        span_s = float(timestamps_ms[peaks[-1]] - timestamps_ms[peaks[0]]) / 1000.0
        if span_s > 0.3:
            cadence_est = round((step_count - 1) / span_s * 60.0, 1)

    return phases, {
        "step_count": step_count,
        "cadence_spm_est": cadence_est,
        "fps_estimated": round(fps_est, 1),
    }


def segment_cricket_batting(
    coords: np.ndarray,
    scores: np.ndarray,
    timestamps_ms: np.ndarray,
    schema: KeypointSchema,
) -> list[dict[str, Any]]:
    """Identify cricket batting phases from wrist elevation and velocity profile."""
    name_to_idx = {n: i for i, n in enumerate(schema.names)}
    needed = ("left_wrist", "right_wrist", "left_shoulder", "right_shoulder")
    if any(k not in name_to_idx for k in needed) or len(timestamps_ms) < 10:
        return []

    lw, rw = name_to_idx["left_wrist"], name_to_idx["right_wrist"]
    valid = (scores[:, lw] >= 0.25) | (scores[:, rw] >= 0.25)
    if int(np.sum(valid)) < 6:
        return []

    wrist_y = 0.5 * (coords[:, lw, 1] + coords[:, rw, 1])
    wrist_x = 0.5 * (coords[:, lw, 0] + coords[:, rw, 0])
    # Speed in normalized image space
    vel = np.zeros_like(wrist_y)
    vel[1:] = np.hypot(np.diff(wrist_x), np.diff(wrist_y))

    n = len(timestamps_ms)
    # Peak wrist speed corresponds to bat downswing / contact zone
    contact_idx = int(np.argmax(vel))
    contact_idx = max(3, min(n - 3, contact_idx))
    # Highest wrist elevation (smallest y) prior to contact marks backlift apex
    pre = wrist_y[: max(contact_idx, 2)]
    backlift_idx = int(np.argmin(pre))
    backlift_idx = max(2, min(contact_idx - 1, backlift_idx))

    stance_end = max(1, backlift_idx // 2)
    trigger_end = max(stance_end + 1, int(0.75 * backlift_idx))
    move_end = max(backlift_idx + 1, int(0.5 * (backlift_idx + contact_idx)))
    contact_hi = min(n - 2, contact_idx + max(1, n // 20))

    return [
        _make_phase(1, "initial_stance", 0, stance_end, timestamps_ms, 0.78),
        _make_phase(1, "trigger_movement", stance_end, trigger_end, timestamps_ms, 0.72),
        _make_phase(1, "backlift", trigger_end, backlift_idx, timestamps_ms, 0.80),
        _make_phase(1, "forward_backward_movement", backlift_idx, move_end, timestamps_ms, 0.74),
        _make_phase(1, "bat_downswing", move_end, contact_idx, timestamps_ms, 0.80),
        _make_phase(1, "contact", contact_idx, contact_hi, timestamps_ms, 0.76),
        _make_phase(1, "follow_through", contact_hi, n - 1, timestamps_ms, 0.78),
    ]


def segment_badminton_stroke(
    coords: np.ndarray,
    scores: np.ndarray,
    timestamps_ms: np.ndarray,
    schema: KeypointSchema,
) -> list[dict[str, Any]]:
    """Segment overhead badminton stroke using dominant wrist height peak."""
    name_to_idx = {n: i for i, n in enumerate(schema.names)}
    if "right_wrist" not in name_to_idx or len(timestamps_ms) < 8:
        return []
    rw = name_to_idx["right_wrist"]
    lw = name_to_idx["left_wrist"]
    wrist_y = np.minimum(coords[:, rw, 1], coords[:, lw, 1])
    apex_idx = int(np.argmin(wrist_y))
    n = len(timestamps_ms)
    apex_idx = max(2, min(n - 3, apex_idx))
    p1 = max(1, apex_idx // 3)
    p2 = max(p1 + 1, (2 * apex_idx) // 3)
    p4 = min(n - 2, apex_idx + max(1, (n - apex_idx) // 2))
    return [
        _make_phase(1, "ready_position", 0, p1, timestamps_ms, 0.75),
        _make_phase(1, "preparation_rotation", p1, p2, timestamps_ms, 0.75),
        _make_phase(1, "overhead_extension", p2, apex_idx, timestamps_ms, 0.80),
        _make_phase(1, "follow_through", apex_idx, p4, timestamps_ms, 0.78),
        _make_phase(1, "recovery", p4, n - 1, timestamps_ms, 0.75),
    ]


def segment_jump_landing(
    coords: np.ndarray,
    scores: np.ndarray,
    timestamps_ms: np.ndarray,
    schema: KeypointSchema,
) -> list[dict[str, Any]]:
    """Segment jump & landing via pelvis height trajectory."""
    name_to_idx = {n: i for i, n in enumerate(schema.names)}
    if "left_hip" not in name_to_idx or "right_hip" not in name_to_idx or len(timestamps_ms) < 10:
        return []
    lh, rh = name_to_idx["left_hip"], name_to_idx["right_hip"]
    hip_y = 0.5 * (coords[:, lh, 1] + coords[:, rh, 1])
    n = len(timestamps_ms)
    flight_apex = int(np.argmin(hip_y))  # Highest jump height (min image y)
    flight_apex = max(3, min(n - 4, flight_apex))
    takeoff_idx = max(1, int(np.argmax(hip_y[:flight_apex])))
    landing_idx = min(n - 2, flight_apex + int(np.argmin(-hip_y[flight_apex:])))
    if landing_idx <= flight_apex:
        landing_idx = min(n - 2, flight_apex + max(2, (n - flight_apex) // 2))
    prep_end = max(1, takeoff_idx // 2)
    return [
        _make_phase(1, "preparation", 0, prep_end, timestamps_ms, 0.80),
        _make_phase(1, "take_off", prep_end, takeoff_idx, timestamps_ms, 0.82),
        _make_phase(1, "flight", takeoff_idx, landing_idx, timestamps_ms, 0.85),
        _make_phase(1, "landing", landing_idx, min(n - 1, landing_idx + max(2, n // 8)), timestamps_ms, 0.82),
        _make_phase(1, "recovery", min(n - 1, landing_idx + max(2, n // 8)), n - 1, timestamps_ms, 0.78),
    ]


def _make_phase(
    rep_num: int | None,
    phase_name: str,
    start_idx: int,
    end_idx: int,
    timestamps_ms: np.ndarray,
    confidence: float,
) -> dict[str, Any]:
    s = max(0, min(int(start_idx), len(timestamps_ms) - 1))
    e = max(s, min(int(end_idx), len(timestamps_ms) - 1))
    s_ms = float(timestamps_ms[s])
    e_ms = float(timestamps_ms[e])
    return {
        "repetition_number": rep_num,
        "phase_name": phase_name,
        "start_frame": s,
        "end_frame": e,
        "start_ms": round(s_ms, 1),
        "end_ms": round(e_ms, 1),
        "duration_ms": round(max(0.0, e_ms - s_ms), 1),
        "detection_confidence": round(confidence, 2),
    }

