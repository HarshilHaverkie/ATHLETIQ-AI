"""Configurable deterministic technique rule engine with full measurement traceability."""

from __future__ import annotations

from typing import Any


def evaluate_technique_rules(
    activity_slug: str,
    camera_angle: str,
    angle_results: dict[str, dict[str, Any]],
    symmetry_metrics: list[dict[str, Any]],
    repetitions: list[dict[str, Any]],
    consistency: dict[str, Any],
    mean_confidence: float,
    missing_landmark_pct: float,
    extra_metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate coach-reviewable observations directly traceable to measured angles/frames."""
    observations: list[dict[str, Any]] = []
    extra = extra_metrics or {}

    # 1. Data quality & viewpoint transparency rules (all activities)
    if missing_landmark_pct > 15.0 or mean_confidence < 0.50:
        observations.append(
            {
                "rule_id": "dq_low_confidence",
                "category": "data_quality",
                "severity": "review",
                "title": "Elevated low-confidence landmark rate",
                "description": (
                    f"{missing_landmark_pct:.1f}% of landmark observations fell below the confidence gate "
                    f"(mean landmark confidence {mean_confidence:.2f}). Interpret peak angles cautiously."
                ),
                "measured_value": round(missing_landmark_pct, 2),
                "reference_threshold": 15.0,
                "unit": "%",
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"mean_confidence": mean_confidence, "missing_pct": missing_landmark_pct},
            }
        )

    if camera_angle in {"unknown", "rear"}:
        observations.append(
            {
                "rule_id": "dq_camera_angle_limit",
                "category": "data_quality",
                "severity": "info",
                "title": f"Camera angle '{camera_angle}' limits planar flexion accuracy",
                "description": (
                    f"Video was tagged as '{camera_angle}'. 2D joint angles are sensitive to out-of-plane "
                    "foreshortening unless recorded nearly orthogonal to the movement plane."
                ),
                "measured_value": None,
                "reference_threshold": None,
                "unit": None,
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"camera_angle": camera_angle},
            }
        )

    # 2. Bilateral symmetry observations (strictly observational, never medical diagnosis)
    for sym in symmetry_metrics:
        if sym["rom_diff_deg"] >= 8.0 or sym["min_angle_diff_deg"] >= 8.0:
            observations.append(
                {
                    "rule_id": f"sym_{sym['joint_group']}_diff",
                    "category": "symmetry",
                    "severity": "review",
                    "title": f"Left-right {sym['joint_group'].replace('_', ' ')} difference observed",
                    "description": (
                        f"Left ROM measured {sym['left_rom_deg']:.1f}° vs right ROM {sym['right_rom_deg']:.1f}° "
                        f"(ROM difference {sym['rom_diff_deg']:.1f}°, min-angle difference {sym['min_angle_diff_deg']:.1f}°). "
                        f"Peak instantaneous difference occurred near frame {sym['peak_diff_frame']}. "
                        "Review camera alignment and athlete movement; 2D viewpoint angle can amplify apparent asymmetry."
                    ),
                    "measured_value": sym["rom_diff_deg"],
                    "reference_threshold": 8.0,
                    "unit": "degrees",
                    "start_frame": max(0, sym["peak_diff_frame"] - 3),
                    "end_frame": sym["peak_diff_frame"] + 3,
                    "start_ms": None,
                    "end_ms": None,
                    "evidence_json": sym,
                }
            )

    # 3. Activity-specific rules
    if activity_slug == "squat":
        _apply_squat_rules(observations, angle_results, repetitions, consistency)
    elif activity_slug == "running":
        _apply_running_rules(observations, angle_results, extra)
    elif activity_slug == "cricket_batting":
        _apply_cricket_rules(observations, angle_results, extra)
    elif activity_slug == "jump_landing":
        _apply_jump_rules(observations, angle_results)
    elif activity_slug == "badminton_overhead":
        _apply_badminton_rules(observations, angle_results)

    return observations


def _apply_squat_rules(
    observations: list[dict[str, Any]],
    angle_results: dict[str, dict[str, Any]],
    repetitions: list[dict[str, Any]],
    consistency: dict[str, Any],
) -> None:
    if not repetitions:
        observations.append(
            {
                "rule_id": "squat_no_full_cycles",
                "category": "depth",
                "severity": "info",
                "title": "No complete squat repetitions detected",
                "description": "No full standing -> descent -> bottom -> ascent cycles crossed the configured flexion threshold.",
                "measured_value": 0.0,
                "reference_threshold": 1.0,
                "unit": "reps",
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {},
            }
        )
    else:
        for rep in repetitions:
            min_ang = rep["min_primary_angle_deg"]
            if min_ang <= 105.0:
                observations.append(
                    {
                        "rule_id": "squat_depth_achieved",
                        "category": "depth",
                        "severity": "info",
                        "title": f"Repetition {rep['repetition_number']}: Deep knee flexion achieved",
                        "description": (
                            f"Repetition {rep['repetition_number']} reached a minimum mean knee angle of {min_ang:.1f}° "
                            f"at frame {rep['bottom_frame']} (reference threshold <= 105.0°)."
                        ),
                        "measured_value": min_ang,
                        "reference_threshold": 105.0,
                        "unit": "degrees",
                        "start_frame": rep["start_frame"],
                        "end_frame": rep["end_frame"],
                        "start_ms": rep["start_ms"],
                        "end_ms": rep["end_ms"],
                        "evidence_json": rep,
                    }
                )
            else:
                observations.append(
                    {
                        "rule_id": "squat_shallow_depth",
                        "category": "depth",
                        "severity": "review",
                        "title": f"Repetition {rep['repetition_number']}: Above-parallel squat depth",
                        "description": (
                            f"Repetition {rep['repetition_number']} reached a minimum mean knee angle of {min_ang:.1f}° "
                            f"at frame {rep['bottom_frame']}, above the 105.0° reference depth threshold."
                        ),
                        "measured_value": min_ang,
                        "reference_threshold": 105.0,
                        "unit": "degrees",
                        "start_frame": rep["start_frame"],
                        "end_frame": rep["end_frame"],
                        "start_ms": rep["start_ms"],
                        "end_ms": rep["end_ms"],
                        "evidence_json": rep,
                    }
                )

    trunk = angle_results.get("trunk_inclination")
    if trunk and trunk["valid_frame_pct"] >= 40.0 and trunk["max_value"] > 42.0:
        observations.append(
            {
                "rule_id": "squat_trunk_lean",
                "category": "alignment",
                "severity": "review",
                "title": "Forward trunk inclination exceeded 42° reference",
                "description": (
                    f"Peak trunk inclination from vertical measured {trunk['max_value']:.1f}° "
                    f"at frame {trunk['max_frame']} (ROM {trunk['rom_value']:.1f}°)."
                ),
                "measured_value": trunk["max_value"],
                "reference_threshold": 42.0,
                "unit": "degrees",
                "start_frame": max(0, trunk["max_frame"] - 5),
                "end_frame": trunk["max_frame"] + 5,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"joint": "trunk_inclination", "max_frame": trunk["max_frame"]},
            }
        )

    if consistency.get("consistency_computable") and (consistency.get("duration_cv_pct") or 0) > 18.0:
        observations.append(
            {
                "rule_id": "squat_tempo_variability",
                "category": "tempo",
                "severity": "review",
                "title": "Repetition duration variability above 18% CV",
                "description": (
                    f"Cycle duration coefficient of variation across {consistency['rep_count']} reps was "
                    f"{consistency['duration_cv_pct']:.1f}% (mean {consistency['mean_duration_ms']:.0f} ms)."
                ),
                "measured_value": consistency["duration_cv_pct"],
                "reference_threshold": 18.0,
                "unit": "%",
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": consistency,
            }
        )


def _apply_running_rules(
    observations: list[dict[str, Any]],
    angle_results: dict[str, dict[str, Any]],
    extra: dict[str, Any],
) -> None:
    fps_est = extra.get("fps_estimated", 30.0)
    if fps_est < 50.0:
        observations.append(
            {
                "rule_id": "running_fps_limitation",
                "category": "data_quality",
                "severity": "info",
                "title": "Standard frame rate limits ground-contact precision",
                "description": (
                    f"Video was sampled at ~{fps_est:.1f} FPS. Cadence and stride phase boundaries are estimates; "
                    "millisecond ground-contact time is intentionally omitted below 60 FPS."
                ),
                "measured_value": fps_est,
                "reference_threshold": 60.0,
                "unit": "FPS",
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": extra,
            }
        )
    trunk = angle_results.get("trunk_inclination")
    if trunk and trunk["valid_frame_pct"] >= 40.0:
        observations.append(
            {
                "rule_id": "running_trunk_lean_summary",
                "category": "alignment",
                "severity": "info",
                "title": "Mean running trunk lean measured",
                "description": (
                    f"Mean trunk inclination was {trunk['mean_value']:.1f}° "
                    f"(range {trunk['min_value']:.1f}° to {trunk['max_value']:.1f}°)."
                ),
                "measured_value": trunk["mean_value"],
                "reference_threshold": 12.0,
                "unit": "degrees",
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"joint": "trunk_inclination"},
            }
        )


def _apply_cricket_rules(
    observations: list[dict[str, Any]],
    angle_results: dict[str, dict[str, Any]],
    extra: dict[str, Any],
) -> None:
    if not extra.get("bat_detected", False):
        observations.append(
            {
                "rule_id": "cricket_bat_unavailable",
                "category": "data_quality",
                "severity": "info",
                "title": "Bat trajectory omitted (isolated detector did not lock bat reliably)",
                "description": (
                    "Body pose analysis completed without fabricating bat trajectory from wrist keypoints."
                ),
                "measured_value": None,
                "reference_threshold": None,
                "unit": None,
                "start_frame": None,
                "end_frame": None,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {},
            }
        )
    le = angle_results.get("left_elbow_angle")
    if le and le["valid_frame_pct"] >= 40.0:
        observations.append(
            {
                "rule_id": "cricket_lead_elbow_rom",
                "category": "alignment",
                "severity": "info",
                "title": "Lead elbow extension profile measured",
                "description": (
                    f"Left elbow spanned {le['min_value']:.1f}° to {le['max_value']:.1f}° "
                    f"(ROM {le['rom_value']:.1f}°, peak extension at frame {le['max_frame']})."
                ),
                "measured_value": le["max_value"],
                "reference_threshold": None,
                "unit": "degrees",
                "start_frame": max(0, le["max_frame"] - 4),
                "end_frame": le["max_frame"] + 4,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"joint": "left_elbow_angle"},
            }
        )


def _apply_jump_rules(
    observations: list[dict[str, Any]], angle_results: dict[str, dict[str, Any]]
) -> None:
    lk = angle_results.get("left_knee_flexion")
    if lk and lk["valid_frame_pct"] >= 40.0:
        observations.append(
            {
                "rule_id": "jump_landing_knee_flexion",
                "category": "depth",
                "severity": "info",
                "title": "Landing knee flexion range measured (non-diagnostic)",
                "description": (
                    f"Minimum knee angle during landing/countermovement measured {lk['min_value']:.1f}° "
                    f"at frame {lk['min_frame']}. Presented as a kinematic measurement only, not an injury prediction."
                ),
                "measured_value": lk["min_value"],
                "reference_threshold": None,
                "unit": "degrees",
                "start_frame": max(0, lk["min_frame"] - 3),
                "end_frame": lk["min_frame"] + 3,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"joint": "left_knee_flexion"},
            }
        )


def _apply_badminton_rules(
    observations: list[dict[str, Any]], angle_results: dict[str, dict[str, Any]]
) -> None:
    re = angle_results.get("right_elbow_angle")
    if re and re["valid_frame_pct"] >= 40.0:
        observations.append(
            {
                "rule_id": "badminton_overhead_extension",
                "category": "alignment",
                "severity": "info",
                "title": "Overhead stroke elbow extension measured",
                "description": (
                    f"Right elbow reached {re['max_value']:.1f}° at frame {re['max_frame']} "
                    f"(ROM {re['rom_value']:.1f}°)."
                ),
                "measured_value": re["max_value"],
                "reference_threshold": None,
                "unit": "degrees",
                "start_frame": max(0, re["max_frame"] - 3),
                "end_frame": re["max_frame"] + 3,
                "start_ms": None,
                "end_ms": None,
                "evidence_json": {"joint": "right_elbow_angle"},
            }
        )

