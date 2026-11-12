"""Optional Google Gen AI (Gemini) explanation service operating strictly over frozen measurements."""

from __future__ import annotations

import json
from typing import Any

from app.core.config import get_settings


def build_structured_analysis_snapshot(
    *,
    session_title: str,
    activity_name: str,
    camera_angle: str,
    analysis_quality: str,
    model_2d_name: str,
    model_3d_name: str | None,
    has_3d_pose: bool,
    metrics: list[dict[str, Any]],
    joint_measurements: list[dict[str, Any]],
    phases: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble an immutable factual measurement payload for Gemini (zero raw video trust)."""
    return {
        "session_title": session_title,
        "activity": activity_name,
        "camera_angle": camera_angle,
        "analysis_quality": analysis_quality,
        "models_used": {
            "pose_2d": model_2d_name,
            "pose_3d": model_3d_name if has_3d_pose else None,
            "3d_coordinate_disclaimer": (
                "Root-relative uncalibrated monocular 3D estimate; not physical ground-truth distance."
                if has_3d_pose
                else "3D pose unavailable; all measurements derived from 2D image coordinates."
            ),
        },
        "scalar_metrics": [
            {
                "key": m["metric_key"],
                "label": m["label"],
                "value": m["value"],
                "unit": m["unit"],
                "is_estimate": m["is_estimate"],
                "confidence": m["confidence_level"],
            }
            for m in metrics
        ],
        "joint_summaries": [
            {
                "joint": j["joint_name"],
                "min_deg": j["min_value"],
                "max_deg": j["max_value"],
                "mean_deg": j["mean_value"],
                "rom_deg": j["rom_value"],
                "min_frame": j["min_frame"],
                "max_frame": j["max_frame"],
                "valid_frame_pct": j["valid_frame_pct"],
            }
            for j in joint_measurements
        ],
        "phases_count": len(phases),
        "phase_sample": [
            {
                "rep": p.get("repetition_number"),
                "phase": p["phase_name"],
                "start_frame": p["start_frame"],
                "end_frame": p["end_frame"],
                "duration_ms": p["duration_ms"],
            }
            for p in phases[:20]
        ],
        "rule_observations": [
            {
                "title": o["title"],
                "category": o["category"],
                "severity": o["severity"],
                "description": o["description"],
                "measured_value": o.get("measured_value"),
                "unit": o.get("unit"),
                "frames": [o.get("start_frame"), o.get("end_frame")],
            }
            for o in observations
        ],
    }


def generate_deterministic_fallback_explanation(
    snapshot: dict[str, Any], user_question: str | None = None
) -> str:
    """Transparent evidence summary used when GEMINI_API_KEY is unconfigured or unavailable."""
    lines = [
        f"### Automated Movement Summary — {snapshot['activity']} ({snapshot['camera_angle']} view)",
        "",
        f"*Note: Gemini AI narrative layer is disabled or unconfigured; this structured summary is derived directly from Python biomechanics measurements (Analysis Quality: **{snapshot['analysis_quality']}**).*",
        "",
        "#### Measured Highlights",
    ]
    for m in snapshot.get("scalar_metrics", []):
        est_tag = " *(estimate)*" if m["is_estimate"] else ""
        lines.append(f"- **{m['label']}:** {m['value']} {m['unit']}{est_tag} (confidence: {m['confidence']})")

    if snapshot.get("joint_summaries"):
        lines.extend(["", "#### Joint Angle Ranges"])
        for j in snapshot["joint_summaries"]:
            lines.append(
                f"- **{j['joint']}:** min {j['min_deg']}° (frame {j['min_frame']}), "
                f"max {j['max_deg']}° (frame {j['max_frame']}), ROM {j['rom_deg']}° "
                f"(valid frames: {j['valid_frame_pct']}%)"
            )

    if snapshot.get("rule_observations"):
        lines.extend(["", "#### Technique Observations for Coach Review"])
        for o in snapshot["rule_observations"]:
            lines.append(f"- **[{o['severity'].upper()}] {o['title']}:** {o['description']}")

    if user_question:
        lines.extend(
            [
                "",
                "#### Question Response",
                f"Received question: *\"{user_question}\"*. Configure `GEMINI_API_KEY` in `.env` to enable conversational Q&A grounded in the measurements above.",
            ]
        )

    lines.extend(
        [
            "",
            "#### Limitations",
            "- Measurements reflect 2D planar joint angles unless an externally calibrated setup is configured.",
            "- Observations identify kinematic patterns for coach review and do **not** constitute medical diagnosis or injury prediction.",
        ]
    )
    return "\n".join(lines)


def generate_gemini_explanation(
    snapshot: dict[str, Any], user_question: str | None = None
) -> tuple[str, str, bool]:
    """Generate coach explanation via google-genai when configured; falls back cleanly otherwise."""
    settings = get_settings()
    if not settings.GEMINI_API_KEY or not settings.ENABLE_AI_EXPLANATIONS:
        return (
            generate_deterministic_fallback_explanation(snapshot, user_question),
            "deterministic-template",
            True,
        )

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        system_rules = (
            "You are a sports biomechanics assistant for AthletiQ AI (Haverkie AI). "
            "Follow these strict integrity rules:\n"
            "1. Reference ONLY exact numbers, frames, and observations present in the provided JSON snapshot.\n"
            "2. NEVER invent measurements, units, or angles not present in the snapshot.\n"
            "3. Mention low-confidence joints, missing landmarks, or camera-angle limitations explicitly.\n"
            "4. Clearly separate objective measured values from coaching review suggestions.\n"
            "5. NEVER make medical diagnoses, prescribe treatment, or claim injury prediction or guaranteed performance gains."
        )
        prompt = (
            f"{system_rules}\n\n"
            f"STRUCTURED_MEASUREMENTS_JSON:\n{json.dumps(snapshot, indent=2)}\n\n"
            + (f"COACH_QUESTION: {user_question}" if user_question else "Task: Generate a concise, professional coach-facing movement analysis summary with frames to review and explicit measurement limitations.")
        )
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL_ID,
            contents=prompt,
        )
        text = getattr(response, "text", None) or generate_deterministic_fallback_explanation(snapshot, user_question)
        return text, settings.GEMINI_MODEL_ID, True
    except Exception as exc:
        fallback = generate_deterministic_fallback_explanation(snapshot, user_question)
        fallback += f"\n\n*(Gemini fallback active: {type(exc).__name__})*"
        return fallback, "deterministic-fallback", True

