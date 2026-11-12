"""MoveNet (Lightning & Thunder) adapter supporting TFLite/ONNX inference."""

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
from app.research.pose_benchmark.models.registry import COCO_17_SCHEMA, build_candidate_registry

# Verified official Google/Kaggle-TFHub TFLite float16 endpoints (Apache 2.0)
MOVENET_URLS: dict[str, dict[str, Any]] = {
    "movenet_lightning": {
        "url": "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4?lite-format=tflite",
        "filename": "movenet_singlepose_lightning_fp16.tflite",
        "input_size": 192,
    },
    "movenet_thunder": {
        "url": "https://tfhub.dev/google/lite-model/movenet/singlepose/thunder/tflite/float16/4?lite-format=tflite",
        "filename": "movenet_singlepose_thunder_fp16.tflite",
        "input_size": 256,
    },
}


class MoveNetAdapter(PoseModelAdapter):
    """Lightweight MoveNet baseline adapter (requires TFLite Interpreter / ai-edge-litert)."""

    def __init__(
        self, variant_id: str = "movenet_thunder", cache_dir: Path | None = None
    ) -> None:
        if variant_id not in MOVENET_URLS:
            raise ValueError(f"Unsupported MoveNet variant: {variant_id}")
        self.variant_id = variant_id
        self.cfg = MOVENET_URLS[variant_id]
        self.cache_dir = cache_dir or Path("models/checkpoints/pose2d")
        registry = build_candidate_registry()
        self._metadata = registry[variant_id].metadata
        self._interpreter: Any = None
        self._input_details: Any = None
        self._output_details: Any = None
        self._sha256: str | None = None

    @staticmethod
    def _import_interpreter() -> Any:
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

            return Interpreter
        except ImportError:
            pass
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore

            return Interpreter
        except ImportError:
            pass
        try:
            import tensorflow as tf  # type: ignore

            return tf.lite.Interpreter
        except ImportError as exc:
            raise RuntimeError(
                "No TFLite runtime available (install ai-edge-litert, tflite-runtime, or tensorflow)."
            ) from exc

    def load_model(self, device: str = "cpu", **kwargs: Any) -> None:
        interpreter_cls = self._import_interpreter()
        cache_override = kwargs.get("cache_dir")
        if cache_override:
            self.cache_dir = Path(cache_override)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.cache_dir / self.cfg["filename"]
        if not model_path.exists():
            req = urllib.request.Request(
                self.cfg["url"], headers={"User-Agent": "AthletiQ-AI/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            model_path.write_bytes(data)
        self._sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self._interpreter = interpreter_cls(model_path=str(model_path), num_threads=4)
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

    def preprocess(
        self, frame_bgr: np.ndarray, context: PreprocessContext | None = None
    ) -> tuple[Any, FrameMeta]:
        h, w = frame_bgr.shape[:2]
        ctx = context or PreprocessContext()
        size = self.cfg["input_size"]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Letterbox pad to square preserving aspect ratio
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(rgb, (nw, nh))
        padded = np.zeros((size, size, 3), dtype=np.uint8)
        pad_y = (size - nh) // 2
        pad_x = (size - nw) // 2
        padded[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        dtype = self._input_details[0]["dtype"]
        inp = np.expand_dims(padded, axis=0).astype(dtype)
        meta = FrameMeta(
            frame_index=ctx.frame_index,
            timestamp_ms=ctx.timestamp_ms,
            orig_width=w,
            orig_height=h,
            scale=scale,
            pad_x=float(pad_x),
            pad_y=float(pad_y),
            extra={"input_size": size, "nw": nw, "nh": nh},
        )
        return inp, meta

    def predict(self, model_input: Any) -> Any:
        if self._interpreter is None:
            raise RuntimeError("MoveNet model not loaded; call load_model() first.")
        t0 = time.perf_counter()
        self._interpreter.set_tensor(self._input_details[0]["index"], model_input)
        self._interpreter.invoke()
        out = self._interpreter.get_tensor(self._output_details[0]["index"]).copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"output": out, "inference_ms": elapsed_ms}

    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        out = raw_output["output"][0, 0]  # (17, 3): [y, x, score]
        inf_ms = float(raw_output["inference_ms"])
        size = float(meta.extra["input_size"])
        nh = float(meta.extra["nh"])
        nw = float(meta.extra["nw"])

        ys_pad = out[:, 0] * size
        xs_pad = out[:, 1] * size
        scores = np.clip(out[:, 2], 0.0, 1.0).astype(np.float32)

        xs_norm = np.clip((xs_pad - meta.pad_x) / max(nw, 1.0), 0.0, 1.0)
        ys_norm = np.clip((ys_pad - meta.pad_y) / max(nh, 1.0), 0.0, 1.0)
        norm = np.stack([xs_norm, ys_norm], axis=-1).astype(np.float32)
        px = norm.copy()
        px[:, 0] *= float(meta.orig_width)
        px[:, 1] *= float(meta.orig_height)

        found = bool(np.mean(scores) > 0.15)
        return PoseFramePrediction(
            frame_index=meta.frame_index,
            timestamp_ms=meta.timestamp_ms,
            keypoints_2d_px=px,
            keypoints_2d_norm=norm,
            scores_2d=scores,
            inference_ms=inf_ms,
            detection_found=found,
        )

    def get_keypoint_schema(self) -> KeypointSchema:
        return COCO_17_SCHEMA

    def get_model_metadata(self) -> ModelMetadata:
        if self._sha256:
            return ModelMetadata(**{**self._metadata.__dict__, "checkpoint_sha256": self._sha256})
        return self._metadata

    def release_resources(self) -> None:
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        gc.collect()

