"""RTMPose and RTMW 2D pose model adapters built on ONNX Runtime / rtmlib."""

from __future__ import annotations

import gc
import time
from typing import Any

import cv2
import numpy as np

from app.research.pose_benchmark.adapters.base import (
    FrameMeta,
    KeypointSchema,
    ModelMetadata,
    PoseFramePrediction,
    PoseModelAdapter,
    PreprocessContext,
)
from app.research.pose_benchmark.models.registry import (
    COCO_17_SCHEMA,
    COCO_WHOLEBODY_133_SCHEMA,
    build_candidate_registry,
)

# Official OpenMMLab ONNX SDK / rtmlib mirror URLs (shared YOLOX-tiny detector for apples-to-apples pose speed comparison)
RTM_DETECTOR_TINY_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "yolox_tiny_8xb8-300e_humanart-6f3252f9.zip"
)

RTM_POSE_CONFIGS: dict[str, dict[str, Any]] = {
    "rtmpose_s_coco": {
        "pose_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "det_url": RTM_DETECTOR_TINY_URL,
        "det_input_size": (416, 416),
        "input_size": (192, 256),  # (width, height)
        "schema": COCO_17_SCHEMA,
    },
    "rtmpose_m_coco": {
        "pose_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "det_url": RTM_DETECTOR_TINY_URL,
        "det_input_size": (416, 416),
        "input_size": (192, 256),
        "schema": COCO_17_SCHEMA,
    },
    "rtmpose_l_coco": {
        "pose_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18dd_20230504.zip",
        "det_url": RTM_DETECTOR_TINY_URL,
        "det_input_size": (416, 416),
        "input_size": (192, 256),
        "schema": COCO_17_SCHEMA,
    },
    "rtmw_l_wholebody": {
        "pose_url": "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip",
        "det_url": RTM_DETECTOR_TINY_URL,
        "det_input_size": (416, 416),
        "input_size": (192, 256),
        "schema": COCO_WHOLEBODY_133_SCHEMA,
    },
}


class RTMPoseAdapter(PoseModelAdapter):
    """Top-down RTMPose / RTMW adapter via rtmlib + ONNX Runtime (no mmcv needed)."""

    def __init__(self, variant_id: str = "rtmpose_m_coco") -> None:
        if variant_id not in RTM_POSE_CONFIGS:
            raise ValueError(f"Unsupported RTMPose variant: {variant_id}")
        self.variant_id = variant_id
        self.cfg = RTM_POSE_CONFIGS[variant_id]
        registry = build_candidate_registry()
        self._metadata = registry[variant_id].metadata
        self._detector: Any = None
        self._pose_model: Any = None
        self._mode_name: str = "rtmlib"

    def load_model(self, device: str = "cpu", **kwargs: Any) -> None:
        from rtmlib import Body, Wholebody

        backend = kwargs.get("backend", "onnxruntime")
        det_onnx = kwargs.get("det_onnx") or self.cfg["det_url"]
        pose_onnx = kwargs.get("pose_onnx") or self.cfg["pose_url"]
        det_size = kwargs.get("det_input_size") or self.cfg["det_input_size"]

        if self.variant_id == "rtmw_l_wholebody":
            self._pose_model = Wholebody(
                det=det_onnx,
                det_input_size=det_size,
                pose=pose_onnx,
                pose_input_size=self.cfg["input_size"],
                backend=backend,
                device=device,
            )
        else:
            self._pose_model = Body(
                det=det_onnx,
                det_input_size=det_size,
                pose=pose_onnx,
                pose_input_size=self.cfg["input_size"],
                backend=backend,
                device=device,
            )

    def preprocess(
        self, frame_bgr: np.ndarray, context: PreprocessContext | None = None
    ) -> tuple[Any, FrameMeta]:
        h, w = frame_bgr.shape[:2]
        ctx = context or PreprocessContext()
        meta = FrameMeta(
            frame_index=ctx.frame_index,
            timestamp_ms=ctx.timestamp_ms,
            orig_width=w,
            orig_height=h,
            bbox_xyxy=ctx.target_bbox_xyxy,
            track_id=ctx.track_id,
        )
        return (frame_bgr, ctx.target_bbox_xyxy), meta

    def predict(self, model_input: Any) -> Any:
        if self._pose_model is None:
            raise RuntimeError("Model not loaded; call load_model() first.")
        frame_bgr, target_bbox = model_input
        t0 = time.perf_counter()
        if target_bbox is not None and hasattr(self._pose_model, "pose_model"):
            bboxes = np.array([list(target_bbox)], dtype=np.float32)
            keypoints, scores = self._pose_model.pose_model(frame_bgr, bboxes=bboxes)
        else:
            # Run detector + pose; select person closest to target bbox or largest person box
            bboxes = (
                self._pose_model.det_model(frame_bgr)
                if hasattr(self._pose_model, "det_model")
                else None
            )
            if bboxes is not None and len(bboxes) > 0:
                chosen_idx = self._select_target_box_index(bboxes, target_bbox)
                chosen_box = bboxes[chosen_idx : chosen_idx + 1]
                keypoints, scores = self._pose_model.pose_model(frame_bgr, bboxes=chosen_box)
                bboxes = chosen_box
            else:
                keypoints, scores = self._pose_model(frame_bgr)
                bboxes = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"keypoints": keypoints, "scores": scores, "bboxes": bboxes, "inference_ms": elapsed_ms}

    @staticmethod
    def _select_target_box_index(
        bboxes: np.ndarray, target_bbox: tuple[float, float, float, float] | None
    ) -> int:
        if target_bbox is not None:
            tx1, ty1, tx2, ty2 = target_bbox
            tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
            centers_x = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
            centers_y = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
            dists = (centers_x - tcx) ** 2 + (centers_y - tcy) ** 2
            return int(np.argmin(dists))
        areas = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])
        return int(np.argmax(areas))

    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        schema = self.get_keypoint_schema()
        n_kp = schema.num_keypoints
        kps = raw_output.get("keypoints")
        scs = raw_output.get("scores")
        bboxes = raw_output.get("bboxes")
        inf_ms = float(raw_output.get("inference_ms", 0.0))

        if kps is None or len(kps) == 0:
            return PoseFramePrediction(
                frame_index=meta.frame_index,
                timestamp_ms=meta.timestamp_ms,
                keypoints_2d_px=np.zeros((n_kp, 2), dtype=np.float32),
                keypoints_2d_norm=np.zeros((n_kp, 2), dtype=np.float32),
                scores_2d=np.zeros((n_kp,), dtype=np.float32),
                inference_ms=inf_ms,
                detection_found=False,
            )

        pts = np.asarray(kps[0], dtype=np.float32)[:n_kp]
        conf = np.asarray(scs[0], dtype=np.float32)[:n_kp]
        norm = pts.copy()
        norm[:, 0] /= max(float(meta.orig_width), 1.0)
        norm[:, 1] /= max(float(meta.orig_height), 1.0)

        bbox_tuple = meta.bbox_xyxy
        if bboxes is not None and len(bboxes) > 0:
            b = bboxes[0]
            bbox_tuple = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

        return PoseFramePrediction(
            frame_index=meta.frame_index,
            timestamp_ms=meta.timestamp_ms,
            keypoints_2d_px=pts,
            keypoints_2d_norm=norm,
            scores_2d=np.clip(conf, 0.0, 1.0),
            bbox_xyxy=bbox_tuple,
            track_id=meta.track_id,
            inference_ms=inf_ms,
            detection_found=True,
        )

    def get_keypoint_schema(self) -> KeypointSchema:
        return self.cfg["schema"]

    def get_model_metadata(self) -> ModelMetadata:
        return self._metadata

    def release_resources(self) -> None:
        self._pose_model = None
        self._detector = None
        gc.collect()
