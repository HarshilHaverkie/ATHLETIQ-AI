"""Visualization utilities for generating annotated comparison frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.research.pose_benchmark.adapters.base import KeypointSchema, PoseFramePrediction

# Brand colors in BGR for OpenCV
NAVY_BGR = (84, 37, 23)        # #172554
ELECTRIC_BLUE_BGR = (246, 130, 59)  # #3B82F6
WHITE_BGR = (255, 255, 255)
SLATE_BGR = (180, 163, 148)


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    prediction: PoseFramePrediction,
    schema: KeypointSchema,
    label: str,
    conf_threshold: float = 0.30,
) -> np.ndarray:
    """Draw skeleton edges, joints, and telemetry header on a video frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if prediction.detection_found:
        pts = prediction.keypoints_2d_px
        scores = prediction.scores_2d
        left_set = set(schema.left_indices)
        right_set = set(schema.right_indices)

        for i, j in schema.skeleton_edges:
            if i < len(pts) and j < len(pts):
                if scores[i] >= conf_threshold and scores[j] >= conf_threshold:
                    if i in right_set or j in right_set:
                        color = ELECTRIC_BLUE_BGR
                    elif i in left_set or j in left_set:
                        color = WHITE_BGR
                    else:
                        color = SLATE_BGR
                    p1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
                    p2 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
                    cv2.line(canvas, p1, p2, color, 2, lineType=cv2.LINE_AA)

        for idx, (pt, sc) in enumerate(zip(pts, scores)):
            if idx >= 23 and schema.name == "coco_wholebody_133":
                # Keep whole-body visualization readable by plotting 17 body + 6 foot points prominently
                continue
            if sc >= conf_threshold:
                color = ELECTRIC_BLUE_BGR if idx in right_set else WHITE_BGR
                center = (int(round(pt[0])), int(round(pt[1])))
                cv2.circle(canvas, center, 4, NAVY_BGR, -1, lineType=cv2.LINE_AA)
                cv2.circle(canvas, center, 3, color, -1, lineType=cv2.LINE_AA)

    # Top-left clean Navy banner
    cv2.rectangle(canvas, (0, 0), (w, 34), NAVY_BGR, -1)
    mean_c = float(np.mean(prediction.scores_2d)) if prediction.detection_found else 0.0
    banner = f"{label} | frame={prediction.frame_index} | inf={prediction.inference_ms:.1f}ms | conf={mean_c:.2f}"
    cv2.putText(canvas, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE_BGR, 1, cv2.LINE_AA)
    return canvas


def save_comparison_grid(
    panels: list[np.ndarray],
    output_path: Path,
    cols: int = 2,
) -> Path:
    """Arrange annotated frames into a crisp grid image for visual model inspection."""
    if not panels:
        raise ValueError("No panels to render")
    target_h, target_w = 360, 480
    resized = [cv2.resize(p, (target_w, target_h)) for p in panels]
    rows = (len(resized) + cols - 1) // cols
    blank = np.full((target_h, target_w, 3), NAVY_BGR, dtype=np.uint8)
    while len(resized) < rows * cols:
        resized.append(blank.copy())

    row_imgs = [np.hstack(resized[r * cols : (r + 1) * cols]) for r in range(rows)]
    grid = np.vstack(row_imgs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid)
    return output_path

