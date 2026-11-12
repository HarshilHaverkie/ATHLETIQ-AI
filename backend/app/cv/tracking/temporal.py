"""Temporal filtering and tracking utilities for raw pose landmark sequences."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import savgol_filter

FilterType = Literal["one_euro", "kalman", "savgol", "ema", "none"]


@dataclass
class TemporalFilterConfig:
    filter_type: FilterType = "one_euro"
    # One Euro parameters
    min_cutoff: float = 1.2
    beta: float = 0.02
    d_cutoff: float = 1.0
    # Savitzky-Golay parameters
    savgol_window: int = 7
    savgol_polyorder: int = 2
    # EMA parameter
    ema_alpha: float = 0.45
    # Kalman noise parameters
    process_noise: float = 1e-2
    measurement_noise: float = 5e-2
    # Confidence below which points are not fed into filter updates
    min_confidence: float = 0.20


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-5))
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


def apply_one_euro_1d(
    values: np.ndarray,
    timestamps_s: np.ndarray,
    valid_mask: np.ndarray,
    min_cutoff: float = 1.2,
    beta: float = 0.02,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Apply One Euro Filter to a 1D coordinate stream preserving high-speed motion."""
    out = values.copy().astype(np.float32)
    n = len(values)
    if n < 2:
        return out

    initialized = False
    x_prev = 0.0
    dx_prev = 0.0
    t_prev = float(timestamps_s[0])

    for i in range(n):
        if not valid_mask[i] or not np.isfinite(values[i]):
            continue
        x = float(values[i])
        t = float(timestamps_s[i])
        if not initialized:
            x_prev = x
            dx_prev = 0.0
            t_prev = t
            out[i] = x
            initialized = True
            continue

        dt = max(t - t_prev, 1e-3)
        dx = (x - x_prev) / dt
        a_d = _alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * x_prev

        out[i] = x_hat
        x_prev = x_hat
        dx_prev = dx_hat
        t_prev = t

    return out


def apply_kalman_1d(
    values: np.ndarray,
    timestamps_s: np.ndarray,
    valid_mask: np.ndarray,
    q: float = 1e-2,
    r: float = 5e-2,
) -> np.ndarray:
    """Constant-velocity 1D Kalman filter that bridges brief occlusions smoothly."""
    out = values.copy().astype(np.float32)
    n = len(values)
    if n < 2:
        return out

    initialized = False
    state = np.zeros(2, dtype=np.float64)  # [pos, vel]
    p_cov = np.eye(2, dtype=np.float64)
    h_mat = np.array([[1.0, 0.0]], dtype=np.float64)
    t_prev = float(timestamps_s[0])

    for i in range(n):
        t = float(timestamps_s[i])
        if not initialized:
            if valid_mask[i] and np.isfinite(values[i]):
                state[:] = [float(values[i]), 0.0]
                t_prev = t
                out[i] = state[0]
                initialized = True
            continue

        dt = max(t - t_prev, 1e-3)
        f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        q_mat = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]], dtype=np.float64)
        state = f_mat @ state
        p_cov = f_mat @ p_cov @ f_mat.T + q_mat

        if valid_mask[i] and np.isfinite(values[i]):
            z = float(values[i])
            y = z - (h_mat @ state)[0]
            s_val = (h_mat @ p_cov @ h_mat.T)[0, 0] + r
            k_gain = (p_cov @ h_mat.T)[:, 0] / max(s_val, 1e-9)
            state = state + k_gain * y
            p_cov = (np.eye(2) - np.outer(k_gain, h_mat)) @ p_cov
            out[i] = float(state[0])
        else:
            # Hold predicted estimate during short occlusion without overwriting raw
            out[i] = float(state[0])
        t_prev = t

    return out


def apply_ema_1d(values: np.ndarray, valid_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = values.copy().astype(np.float32)
    initialized = False
    prev = 0.0
    for i in range(len(values)):
        if not valid_mask[i] or not np.isfinite(values[i]):
            continue
        x = float(values[i])
        if not initialized:
            prev = x
            initialized = True
        else:
            prev = alpha * x + (1.0 - alpha) * prev
        out[i] = prev
    return out


def smooth_pose_sequence(
    coords: np.ndarray,
    scores: np.ndarray,
    timestamps_ms: np.ndarray,
    config: TemporalFilterConfig | None = None,
) -> np.ndarray:
    """Filter (T, N, D) pose landmark array along time while preserving raw input unchanged."""
    cfg = config or TemporalFilterConfig()
    if cfg.filter_type == "none" or coords.shape[0] < 3:
        return coords.copy().astype(np.float32)

    t_steps, n_joints, dims = coords.shape
    ts_s = timestamps_ms.astype(np.float64) / 1000.0
    smoothed = coords.copy().astype(np.float32)

    for j in range(n_joints):
        valid = scores[:, j] >= cfg.min_confidence
        if int(np.sum(valid)) < 3:
            continue
        for d in range(dims):
            series = coords[:, j, d]
            if cfg.filter_type == "one_euro":
                smoothed[:, j, d] = apply_one_euro_1d(
                    series, ts_s, valid, cfg.min_cutoff, cfg.beta, cfg.d_cutoff
                )
            elif cfg.filter_type == "kalman":
                smoothed[:, j, d] = apply_kalman_1d(
                    series, ts_s, valid, cfg.process_noise, cfg.measurement_noise
                )
            elif cfg.filter_type == "ema":
                smoothed[:, j, d] = apply_ema_1d(series, valid, cfg.ema_alpha)
            elif cfg.filter_type == "savgol":
                idx_valid = np.where(valid)[0]
                interp = np.interp(np.arange(t_steps), idx_valid, series[idx_valid])
                win = min(cfg.savgol_window, t_steps if t_steps % 2 == 1 else t_steps - 1)
                if win >= 3 and win > cfg.savgol_polyorder:
                    smoothed[:, j, d] = savgol_filter(
                        interp, window_length=win, polyorder=cfg.savgol_polyorder
                    ).astype(np.float32)

    return smoothed

