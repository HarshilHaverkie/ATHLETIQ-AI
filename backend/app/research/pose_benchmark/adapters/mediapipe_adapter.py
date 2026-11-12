"""Google MediaPipe Pose Landmarker (Lite / Full / Heavy) adapter."""

from __future__ import annotations

import gc
import hashlib
import time
import urllib.request
from pathlib import Path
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
from app.research.pose_benchmark.models.registry import BLAZEPOSE_33_SCHEMA, build_candidate_registry

MEDIAPIPE_MODEL_URLS: dict[str, tuple[str, str]] = {
    "mediapipe_lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "pose_landmarker_lite.task",
    ),
    "mediapipe_full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "pose_landmarker_full.task",
    ),
    "mediapipe_heavy": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "pose_landmarker_heavy.task",
    ),
}


def ensure_mediapipe_task_file(variant_id: str, cache_dir: Path) -> tuple[Path, str]:
    """Download the official Google Cloud Storage .task bundle on demand and compute SHA-256."""
    url, filename = MEDIAPIPE_MODEL_URLS[variant_id]
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return target, digest


class MediaPipePoseAdapter(PoseModelAdapter):
    """Adapter for MediaPipe Pose Landmarker (Lite / Full / Heavy) emitting 2D + 3D world poses."""

    def __init__(
        self,
        variant_id: str = "mediapipe_heavy",
        cache_dir: Path | None = None,
        running_mode: str = "VIDEO",
    ) -> None:
        if variant_id not in MEDIAPIPE_MODEL_URLS:
            raise ValueError(f"Unsupported MediaPipe variant: {variant_id}")
        self.variant_id = variant_id
        self.cache_dir = cache_dir or Path("models/checkpoints/pose2d")
        self.running_mode = running_mode
        registry = build_candidate_registry()
        self._metadata = registry[variant_id].metadata
        self._landmarker: Any = None
        self._last_ts_ms: int = -1
        self._checkpoint_sha256: str | None = None

    def load_model(self, device: str = "cpu", **kwargs: Any) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        cache_override = kwargs.get("cache_dir")
        if cache_override:
            self.cache_dir = Path(cache_override)

        task_path, sha256 = ensure_mediapipe_task_file(self.variant_id, self.cache_dir)
        self._checkpoint_sha256 = sha256
        mode = (
            vision.RunningMode.VIDEO
            if self.running_mode == "VIDEO"
            else vision.RunningMode.IMAGE
        )
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mode,
            num_poses=1,
            min_pose_detection_confidence=float(kwargs.get("min_det_conf", 0.4)),
            min_pose_presence_confidence=float(kwargs.get("min_presence_conf", 0.4)),
            min_tracking_confidence=float(kwargs.get("min_track_conf", 0.4)),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._mp = mp
        self._last_ts_ms = -1

    def preprocess(
        self, frame_bgr: np.ndarray, context: PreprocessContext | None = None
    ) -> tuple[Any, FrameMeta]:
        h, w = frame_bgr.shape[:2]
        ctx = context or PreprocessContext()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        meta = FrameMeta(
            frame_index=ctx.frame_index,
            timestamp_ms=ctx.timestamp_ms,
            orig_width=w,
            orig_height=h,
            bbox_xyxy=ctx.target_bbox_xyxy,
            track_id=ctx.track_id,
        )
        return (mp_image, int(round(ctx.timestamp_ms))), meta

    def predict(self, model_input: Any) -> Any:
        if self._landmarker is None:
            raise RuntimeError("Model not loaded; call load_model() first.")
        mp_image, ts_ms = model_input
        t0 = time.perf_counter()
        if self.running_mode == "VIDEO":
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        else:
            result = self._landmarker.detect(mp_image)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"result": result, "inference_ms": elapsed_ms}

    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        result = raw_output["result"]
        inf_ms = float(raw_output["inference_ms"])
        n_kp = BLAZEPOSE_33_SCHEMA.num_keypoints

        if not result.pose_landmarks:
            return PoseFramePrediction(
                frame_index=meta.frame_index,
                timestamp_ms=meta.timestamp_ms,
                keypoints_2d_px=np.zeros((n_kp, 2), dtype=np.float32),
                keypoints_2d_norm=np.zeros((n_kp, 2), dtype=np.float32),
                scores_2d=np.zeros((n_kp,), dtype=np.float32),
                visibility=np.zeros((n_kp,), dtype=np.float32),
                keypoints_3d=None,
                coordinate_system_3d="root_relative_m",
                inference_ms=inf_ms,
                detection_found=False,
            )

        lms_2d = result.pose_landmarks[0]
        norm = np.array([[lm.x, lm.y] for lm in lms_2d], dtype=np.float32)
        px = norm.copy()
        px[:, 0] *= float(meta.orig_width)
        px[:, 1] *= float(meta.orig_height)
        vis = np.array([getattr(lm, "visibility", 1.0) or 0.0 for lm in lms_2d], dtype=np.float32)
        pres = np.array([getattr(lm, "presence", 1.0) or 0.0 for lm in lms_2d], dtype=np.float32)
        scores = np.clip(np.minimum(vis, pres), 0.0, 1.0)

        kp_3d: np.ndarray | None = None
        if result.pose_world_landmarks:
            lms_3d = result.pose_world_landmarks[0]
            kp_3d = np.array([[lm.x, lm.y, lm.z] for lm in lms_3d], dtype=np.float32)

        # Derive tight bbox from confident landmarks
        valid = scores > 0.25
        bbox = None
        if np.any(valid):
            xs = px[valid, 0]
            ys = px[valid, 1]
            bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

        return PoseFramePrediction(
            frame_index=meta.frame_index,
            timestamp_ms=meta.timestamp_ms,
            keypoints_2d_px=px,
            keypoints_2d_norm=norm,
            scores_2d=scores,
            visibility=vis,
            keypoints_3d=kp_3d,
            coordinate_system_3d="root_relative_m",
            bbox_xyxy=bbox,
            track_id=meta.track_id,
            inference_ms=inf_ms,
            detection_found=True,
        )

    def get_keypoint_schema(self) -> KeypointSchema:
        return BLAZEPOSE_33_SCHEMA

    def get_model_metadata(self) -> ModelMetadata:
        meta = self._metadata
        if self._checkpoint_sha256:
            return ModelMetadata(
                **{**meta.__dict__, "checkpoint_sha256": self._checkpoint_sha256}
            )
        return meta

    def release_resources(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        gc.collect()

