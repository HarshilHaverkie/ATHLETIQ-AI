"""Unified deterministic biomechanics analysis engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.cv.biomechanics.angles import compute_joint_angles, get_activity_angle_defs
from app.cv.biomechanics.rules import evaluate_technique_rules
from app.cv.biomechanics.symmetry import compute_repetition_consistency, compute_symmetry_metrics
from app.cv.equipment.bat_tracker import analyze_cricket_bat_optional
from app.cv.segmentation.phases import (
    segment_badminton_stroke,
    segment_cricket_batting,
    segment_jump_landing,
    segment_running_cycles,
    segment_squat_movements,
)
from app.cv.tracking.temporal import TemporalFilterConfig, smooth_pose_sequence
from app.research.pose_benchmark.adapters.base import KeypointSchema


def run_biomechanics_analysis(
    activity_slug: str,
    camera_angle: str,
    raw_coords_2d_norm: np.ndarray,  # (T, N, 2)
    scores_2d: np.ndarray,  # (T, N)
    timestamps_ms: np.ndarray,  # (T,)
    schema: KeypointSchema,
    filter_config: TemporalFilterConfig | None = None,
    coords_3d: np.ndarray | None = None,
    coordinate_system_3d: str = "none",
    scores_3d: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run temporal smoothing, angles, segmentation, symmetry, consistency, and rules."""
    cfg = filter_config or TemporalFilterConfig()
    smoothed_2d = smooth_pose_sequence(raw_coords_2d_norm, scores_2d, timestamps_ms, cfg)

    smoothed_3d: np.ndarray | None = None
    if coords_3d is not None and coords_3d.shape[0] == raw_coords_2d_norm.shape[0]:
        eff_scores_3d = (
            scores_3d
            if (scores_3d is not None and scores_3d.shape[:2] == coords_3d.shape[:2])
            else (scores_2d if scores_2d.shape[:2] == coords_3d.shape[:2] else np.ones(coords_3d.shape[:2], dtype=np.float32))
        )
        smoothed_3d = smooth_pose_sequence(coords_3d, eff_scores_3d, timestamps_ms, cfg)

    angle_defs = get_activity_angle_defs(activity_slug)
    angle_results = compute_joint_angles(
        coords=smoothed_2d,
        scores=scores_2d,
        timestamps_ms=timestamps_ms,
        schema=schema,
        angle_defs=angle_defs,
        coordinate_basis="2d_image_plane",
    )

    repetitions: list[dict[str, Any]] = []
    phases: list[dict[str, Any]] = []
    extra_metrics: dict[str, Any] = {}

    if activity_slug == "squat":
        phases, repetitions = segment_squat_movements(angle_results, timestamps_ms)
    elif activity_slug == "running":
        phases, run_meta = segment_running_cycles(
            smoothed_2d, scores_2d, timestamps_ms, schema, angle_results
        )
        extra_metrics.update(run_meta)
    elif activity_slug == "cricket_batting":
        phases = segment_cricket_batting(smoothed_2d, scores_2d, timestamps_ms, schema)
        bat_res = analyze_cricket_bat_optional(len(timestamps_ms), enabled=False)
        extra_metrics["bat_detected"] = bat_res.bat_detected
        extra_metrics["bat_note"] = bat_res.note
    elif activity_slug == "badminton_overhead":
        phases = segment_badminton_stroke(smoothed_2d, scores_2d, timestamps_ms, schema)
    elif activity_slug == "jump_landing":
        phases = segment_jump_landing(smoothed_2d, scores_2d, timestamps_ms, schema)

    symmetry = compute_symmetry_metrics(angle_results)
    consistency = compute_repetition_consistency(repetitions)

    mean_conf = float(np.mean(scores_2d)) if scores_2d.size > 0 else 0.0
    missing_pct = float(np.mean(scores_2d < 0.35) * 100.0) if scores_2d.size > 0 else 100.0

    observations = evaluate_technique_rules(
        activity_slug=activity_slug,
        camera_angle=camera_angle,
        angle_results=angle_results,
        symmetry_metrics=symmetry,
        repetitions=repetitions,
        consistency=consistency,
        mean_confidence=mean_conf,
        missing_landmark_pct=missing_pct,
        extra_metrics=extra_metrics,
    )

    # Assemble scalar movement metrics
    duration_ms = (
        float(timestamps_ms[-1] - timestamps_ms[0]) if len(timestamps_ms) >= 2 else 0.0
    )
    metrics: list[dict[str, Any]] = [
        {
            "metric_key": "movement_duration_s",
            "label": "Movement Duration",
            "value": round(duration_ms / 1000.0, 2),
            "unit": "s",
            "is_estimate": False,
            "confidence_level": "high",
            "trace_metadata_json": {"frames": len(timestamps_ms)},
        },
        {
            "metric_key": "mean_landmark_confidence",
            "label": "Mean Landmark Confidence",
            "value": round(mean_conf * 100.0, 1),
            "unit": "%",
            "is_estimate": False,
            "confidence_level": "high" if mean_conf >= 0.65 else "moderate",
            "trace_metadata_json": {"missing_pct": round(missing_pct, 2)},
        },
    ]

    if activity_slug == "squat":
        metrics.append(
            {
                "metric_key": "repetition_count",
                "label": "Completed Repetitions",
                "value": float(len(repetitions)),
                "unit": "reps",
                "is_estimate": False,
                "confidence_level": "high" if len(repetitions) > 0 else "moderate",
                "trace_metadata_json": {"repetitions": repetitions},
            }
        )
        if repetitions:
            avg_tempo = float(np.mean([r["tempo_ratio_descent_to_ascent"] for r in repetitions]))
            min_knee = float(np.min([r["min_primary_angle_deg"] for r in repetitions]))
            metrics.extend(
                [
                    {
                        "metric_key": "min_squat_knee_angle_deg",
                        "label": "Deepest Knee Angle",
                        "value": round(min_knee, 1),
                        "unit": "degrees",
                        "is_estimate": False,
                        "confidence_level": "high",
                        "trace_metadata_json": {"coordinate_basis": "2d_image_plane"},
                    },
                    {
                        "metric_key": "mean_tempo_ratio",
                        "label": "Mean Descent/Ascent Tempo",
                        "value": round(avg_tempo, 2),
                        "unit": "ratio",
                        "is_estimate": False,
                        "confidence_level": "high",
                        "trace_metadata_json": {"rep_count": len(repetitions)},
                    },
                ]
            )
    elif activity_slug == "running":
        metrics.append(
            {
                "metric_key": "detected_steps",
                "label": "Detected Stride Peaks",
                "value": float(extra_metrics.get("step_count", 0)),
                "unit": "steps",
                "is_estimate": True,
                "confidence_level": "moderate",
                "trace_metadata_json": extra_metrics,
            }
        )
        if extra_metrics.get("cadence_spm_est") is not None:
            metrics.append(
                {
                    "metric_key": "cadence_spm_est",
                    "label": "Estimated Cadence",
                    "value": float(extra_metrics["cadence_spm_est"]),
                    "unit": "steps/min",
                    "is_estimate": True,
                    "confidence_level": "moderate",
                    "trace_metadata_json": {
                        "limitation": "Estimated from ankle horizontal peak oscillation; not foot-pod ground truth."
                    },
                }
            )

    for sym in symmetry:
        if sym["joint_group"] in {"knee_flexion", "hip_flexion", "elbow_angle"}:
            metrics.append(
                {
                    "metric_key": f"{sym['joint_group']}_symmetry_diff_deg",
                    "label": f"L/R {sym['joint_group'].replace('_', ' ').title()} ROM Diff",
                    "value": sym["rom_diff_deg"],
                    "unit": "degrees",
                    "is_estimate": False,
                    "confidence_level": "high" if sym["paired_valid_pct"] >= 70 else "moderate",
                    "trace_metadata_json": sym,
                }
            )

    if consistency.get("consistency_computable") and consistency.get("duration_cv_pct") is not None:
        metrics.append(
            {
                "metric_key": "repetition_duration_cv_pct",
                "label": "Repetition Tempo Variability (CV)",
                "value": float(consistency["duration_cv_pct"]),
                "unit": "%",
                "is_estimate": False,
                "confidence_level": "high",
                "trace_metadata_json": consistency,
            }
        )

    quality = "high" if (mean_conf >= 0.65 and missing_pct < 10.0) else ("moderate" if missing_pct < 30.0 else "low")

    return {
        "smoothed_2d_norm": smoothed_2d,
        "smoothed_3d": smoothed_3d,
        "coordinate_system_3d": coordinate_system_3d,
        "angle_results": angle_results,
        "phases": phases,
        "repetitions": repetitions,
        "symmetry": symmetry,
        "consistency": consistency,
        "metrics": metrics,
        "observations": observations,
        "analysis_quality": quality,
        "mean_confidence": round(mean_conf, 4),
        "missing_landmark_pct": round(missing_pct, 2),
        "extra_metrics": extra_metrics,
    }

