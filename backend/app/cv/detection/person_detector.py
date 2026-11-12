"""Person detection preview and target-athlete locking across video frames."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np

from app.cv.decoding.ffmpeg_decoder import extract_first_frame_rgb_preview


def detect_people_in_preview(video_path: Path) -> dict[str, Any]:
    """Run person detector on an early preview frame so coaches can confirm target athlete."""
    from rtmlib import YOLOX

    frame, w, h = extract_first_frame_rgb_preview(video_path)
    det_url = (
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
        "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip"
    )
    detector = YOLOX(det_url, model_input_size=(416, 416), backend="onnxruntime", device="cpu")
    try:
        bboxes = detector(frame)
    finally:
        detector = None
        gc.collect()

    candidates: list[dict[str, Any]] = []
    if bboxes is not None and len(bboxes) > 0:
        for idx, b in enumerate(bboxes):
            x1, y1, x2, y2 = [float(v) for v in b[:4]]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            candidates.append(
                {
                    "person_index": idx,
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "bbox_norm": [
                        round(x1 / max(w, 1), 4),
                        round(y1 / max(h, 1), 4),
                        round(x2 / max(w, 1), 4),
                        round(y2 / max(h, 1), 4),
                    ],
                    "area_ratio": round(area / max(float(w * h), 1.0), 4),
                }
            )
        candidates.sort(key=lambda c: c["area_ratio"], reverse=True)

    return {
        "frame_width": w,
        "frame_height": h,
        "people_detected": len(candidates),
        "requires_selection": len(candidates) > 1,
        "candidates": candidates,
    }

