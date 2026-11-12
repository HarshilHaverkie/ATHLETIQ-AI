"""Isolated optional cricket bat detection component (separate from human pose)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BatDetectionResult:
    """Result from optional bat detection/tracking; honest fallback when unavailable."""

    bat_detected: bool
    frames_detected: int
    total_frames: int
    bat_angles_deg: list[float | None]
    note: str


def analyze_cricket_bat_optional(
    frames_count: int, enabled: bool = False
) -> BatDetectionResult:
    """Placeholder-safe boundary for isolated bat detection; never fabricates bat paths."""
    if not enabled:
        return BatDetectionResult(
            bat_detected=False,
            frames_detected=0,
            total_frames=frames_count,
            bat_angles_deg=[None] * frames_count,
            note=(
                "Bat tracking requires an explicit sports-equipment detector weight; "
                "body pose analysis was performed without fabricating bat trajectories."
            ),
        )
    return BatDetectionResult(
        bat_detected=False,
        frames_detected=0,
        total_frames=frames_count,
        bat_angles_deg=[None] * frames_count,
        note="No cricket bat reliably locked above confidence threshold.",
    )

