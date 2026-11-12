"""PoseMamba-L 2D-to-3D pose estimation adapter (AAAI 2025, https://github.com/nankingjing/PoseMamba)."""

from __future__ import annotations

import gc
import hashlib
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.research.pose_benchmark.adapters.base import (
    FrameMeta,
    KeypointSchema,
    ModelMetadata,
    PoseFramePrediction,
    PoseModelAdapter,
    PreprocessContext,
)
from app.research.pose_benchmark.adapters.posemamba_model import PoseMambaNet
from app.research.pose_benchmark.models.registry import H36M_17_SCHEMA, build_candidate_registry

POSEMAMBA_L_REPO = "nankingjings/PoseMamba-weights"
POSEMAMBA_L_FILENAME = "PoseMamba_L.bin"
POSEMAMBA_L_SHA256 = "031a033dbb4266f093d048e55758e55025c663f65db8d84291b6116794124501"
CLIP_LEN = 243

# H36M-17 anatomical left/right pairs matching utils_data.flip_data
H36M_LEFT_JOINTS = (4, 5, 6, 11, 12, 13)
H36M_RIGHT_JOINTS = (1, 2, 3, 14, 15, 16)

# BlazePose-33 indices corresponding to COCO-17 topology
BLAZEPOSE33_TO_COCO17 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def ensure_posemamba_l_checkpoint(cache_dir: Path) -> Path:
    """Resolve PoseMamba_L.bin locally or download from Hugging Face with integrity check."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / POSEMAMBA_L_FILENAME
    if not target.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=POSEMAMBA_L_REPO,
            filename=POSEMAMBA_L_FILENAME,
            local_dir=str(cache_dir),
        )
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != POSEMAMBA_L_SHA256:
        raise RuntimeError(
            f"PoseMamba_L.bin checksum mismatch: expected {POSEMAMBA_L_SHA256}, got {digest}"
        )
    return target


def resolve_posemamba_device(requested: str = "auto") -> str:
    req = (requested or "auto").lower()
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    if req == "mps" and torch.backends.mps.is_available():
        return "mps"
    if req == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def blazepose33_to_coco17(coords: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(BLAZEPOSE33_TO_COCO17, dtype=np.int64)
    return coords[:, idx, :2].copy(), scores[:, idx].copy()


def coco17_to_h36m17_coords(coco_px: np.ndarray, scores_coco: np.ndarray | None = None) -> np.ndarray:
    """Map (T, 17, 2) COCO-17 points to H36M-17 ordering expected by PoseMamba-L."""
    t = coco_px.shape[0]
    out = np.zeros((t, 17, 2), dtype=np.float32)
    out[:, 0] = 0.5 * (coco_px[:, 11] + coco_px[:, 12])  # pelvis
    out[:, 1] = coco_px[:, 12]   # right_hip
    out[:, 2] = coco_px[:, 14]   # right_knee
    out[:, 3] = coco_px[:, 16]   # right_ankle
    out[:, 4] = coco_px[:, 11]   # left_hip
    out[:, 5] = coco_px[:, 13]   # left_knee
    out[:, 6] = coco_px[:, 15]   # left_ankle
    out[:, 8] = 0.5 * (coco_px[:, 5] + coco_px[:, 6])     # thorax
    out[:, 7] = 0.5 * (out[:, 0] + out[:, 8])             # spine
    out[:, 9] = coco_px[:, 0]                             # neck/nose

    # Head center uses mid-eyes when visible, gracefully falling back to nose on side profiles
    if scores_coco is not None:
        eyes_ok = (scores_coco[:, 1] >= 0.2) & (scores_coco[:, 2] >= 0.2)
        mid_eyes = 0.5 * (coco_px[:, 1] + coco_px[:, 2])
        out[:, 10] = np.where(eyes_ok[:, None], mid_eyes, coco_px[:, 0])
    else:
        out[:, 10] = 0.5 * (coco_px[:, 1] + coco_px[:, 2])

    out[:, 11] = coco_px[:, 5]   # left_shoulder
    out[:, 12] = coco_px[:, 7]   # left_elbow
    out[:, 13] = coco_px[:, 9]   # left_wrist
    out[:, 14] = coco_px[:, 6]   # right_shoulder
    out[:, 15] = coco_px[:, 8]   # right_elbow
    out[:, 16] = coco_px[:, 10]  # right_wrist
    return out


def coco17_scores_to_h36m17(scores_coco: np.ndarray) -> np.ndarray:
    """Map (T, 17) COCO-17 confidences to H36M-17 ordering for clean 3D smoothing."""
    t = scores_coco.shape[0]
    out = np.zeros((t, 17), dtype=np.float32)
    out[:, 0] = np.minimum(scores_coco[:, 11], scores_coco[:, 12])  # pelvis
    out[:, 1] = scores_coco[:, 12]
    out[:, 2] = scores_coco[:, 14]
    out[:, 3] = scores_coco[:, 16]
    out[:, 4] = scores_coco[:, 11]
    out[:, 5] = scores_coco[:, 13]
    out[:, 6] = scores_coco[:, 15]
    out[:, 8] = np.minimum(scores_coco[:, 5], scores_coco[:, 6])    # thorax
    out[:, 7] = np.minimum(out[:, 0], out[:, 8])                    # spine
    out[:, 9] = scores_coco[:, 0]                                   # neck
    out[:, 10] = np.maximum(scores_coco[:, 0], np.minimum(scores_coco[:, 1], scores_coco[:, 2]))
    out[:, 11] = scores_coco[:, 5]
    out[:, 12] = scores_coco[:, 7]
    out[:, 13] = scores_coco[:, 9]
    out[:, 14] = scores_coco[:, 6]
    out[:, 15] = scores_coco[:, 8]
    out[:, 16] = scores_coco[:, 10]
    return out


def _interpolate_low_conf_joints(coords: np.ndarray, scores: np.ndarray, min_conf: float = 0.2) -> np.ndarray:
    """Fill transient occluded joints along time so PoseMamba never lifts zeroed origin spikes."""
    out = coords.copy()
    t, n_j, d = out.shape
    if t < 2:
        return out
    idx_all = np.arange(t)
    for j in range(n_j):
        valid = (scores[:, j] >= min_conf) & np.all(np.isfinite(out[:, j]), axis=-1)
        if np.any(valid) and not np.all(valid):
            for c in range(d):
                out[:, j, c] = np.interp(idx_all, idx_all[valid], out[valid, j, c])
    return out


def normalize_posemamba_screen(h36m_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aspect-preserving [-1, 1] normalization matching PoseMamba DataReaderH36M / vis.py."""
    w = max(float(width), 1.0)
    h = max(float(height), 1.0)
    out = h36m_px.astype(np.float32).copy()
    out[..., 0] = out[..., 0] / w * 2.0 - 1.0
    out[..., 1] = out[..., 1] / w * 2.0 - (h / w)
    return out


def _flip_h36m_batch(data: torch.Tensor) -> torch.Tensor:
    flipped = data.clone()
    flipped[..., 0] = -flipped[..., 0]
    l_idx = list(H36M_LEFT_JOINTS)
    r_idx = list(H36M_RIGHT_JOINTS)
    flipped[..., l_idx + r_idx, :] = flipped[..., r_idx + l_idx, :]
    return flipped


class PoseMambaLAdapter(PoseModelAdapter):
    """2D-to-3D lifting adapter wrapping official PoseMamba-L weights (`PoseMamba_L.bin`)."""

    def __init__(
        self,
        checkpoint_dir: Path | None = None,
        use_flip_tta: bool = True,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir or Path("models/checkpoints/pose3d")
        self.use_flip_tta = use_flip_tta
        registry = build_candidate_registry()
        self._metadata = registry["posemamba_l"].metadata
        self._model: PoseMambaNet | None = None
        self._device: str = "cpu"

    def load_model(self, device: str = "auto", **kwargs: Any) -> None:
        dir_override = kwargs.get("cache_dir") or kwargs.get("checkpoint_dir")
        if dir_override:
            self.checkpoint_dir = Path(dir_override)

        ckpt_path = ensure_posemamba_l_checkpoint(self.checkpoint_dir)
        self._device = resolve_posemamba_device(device)

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_sd = ckpt["model_pos"] if isinstance(ckpt, dict) and "model_pos" in ckpt else ckpt
        clean_sd = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in raw_sd.items()
        )

        model = PoseMambaNet(
            num_frame=CLIP_LEN,
            num_joints=17,
            in_chans=2,
            embed_dim_ratio=128,
            depth=20,
            mlp_ratio=2.0,
        )
        model.load_state_dict(clean_sd, strict=True)
        model.eval()
        self._model = model.to(self._device)

    @property
    def active_device(self) -> str:
        return self._device

    def preprocess(
        self, frame_or_kps: Any, context: PreprocessContext | None = None
    ) -> tuple[Any, FrameMeta]:
        """Accept either a (T, 17, 2) or (17, 2) 2D keypoint array (pixel or normalized)."""
        ctx = context or PreprocessContext()
        arr = np.asarray(frame_or_kps, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :2]
        else:
            arr = arr[:, :, :2]
        orig_w = int(arr[..., 0].max() * 1.1) if arr.max() > 2.0 else 1000
        orig_h = int(arr[..., 1].max() * 1.1) if arr.max() > 2.0 else 1000
        meta = FrameMeta(
            frame_index=ctx.frame_index,
            timestamp_ms=ctx.timestamp_ms,
            orig_width=max(orig_w, 1),
            orig_height=max(orig_h, 1),
            bbox_xyxy=ctx.target_bbox_xyxy,
            track_id=ctx.track_id,
            extra={"src_t": arr.shape[0]},
        )
        if arr.max() > 2.0 or arr.min() < 0.0:
            norm = normalize_posemamba_screen(coco17_to_h36m17_coords(arr), meta.orig_width, meta.orig_height)
        else:
            norm = coco17_to_h36m17_coords(arr) * 2.0 - 1.0
        return norm, meta

    def predict(self, model_input: Any) -> Any:
        if self._model is None:
            raise RuntimeError("PoseMamba-L model not loaded; call load_model() first.")
        norm_seq = np.asarray(model_input, dtype=np.float32)
        t0 = time.perf_counter()
        coords_3d = self._infer_clip_sequence(norm_seq, use_flip_tta=self.use_flip_tta)
        return {"coords_3d": coords_3d, "inference_ms": (time.perf_counter() - t0) * 1000.0}

    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        coords_3d = np.asarray(raw_output["coords_3d"], dtype=np.float32)
        center_idx = min(meta.frame_index, coords_3d.shape[0] - 1)
        return PoseFramePrediction(
            frame_index=meta.frame_index,
            timestamp_ms=meta.timestamp_ms,
            keypoints_2d_px=np.zeros((17, 2), dtype=np.float32),
            keypoints_2d_norm=np.zeros((17, 2), dtype=np.float32),
            scores_2d=np.ones((17,), dtype=np.float32),
            keypoints_3d=coords_3d[center_idx],
            coordinate_system_3d="root_relative_m",
            bbox_xyxy=meta.bbox_xyxy,
            track_id=meta.track_id,
            inference_ms=float(raw_output.get("inference_ms", 0.0)),
            detection_found=True,
        )

    def _infer_window(self, window_243: np.ndarray, use_flip_tta: bool) -> np.ndarray:
        assert self._model is not None
        x_t = torch.from_numpy(window_243[None, ...]).to(self._device)
        with torch.no_grad():
            pred = self._model(x_t)
            if use_flip_tta:
                pred_f = _flip_h36m_batch(self._model(_flip_h36m_batch(x_t)))
                pred = 0.5 * (pred + pred_f)
        out = pred[0].detach().cpu().numpy().astype(np.float32)
        # Enforce exact pelvis-centered root-relative frame
        out = out - out[:, 0:1, :]
        return out

    def _infer_clip_sequence(self, norm_seq: np.ndarray, use_flip_tta: bool) -> np.ndarray:
        """Lift arbitrary length (T, 17, 2) H36M screen-normalized sequence using 243-frame clips."""
        n_frames = norm_seq.shape[0]
        if n_frames == 0:
            return np.zeros((0, 17, 3), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, n_frames, CLIP_LEN):
            chunk = norm_seq[start : min(start + CLIP_LEN, n_frames)]
            c_len = chunk.shape[0]
            if c_len == CLIP_LEN:
                outputs.append(self._infer_window(chunk, use_flip_tta=use_flip_tta))
            else:
                res_idx = np.floor(np.linspace(0, c_len, num=CLIP_LEN, endpoint=False)).astype(np.int64)
                res_idx = np.clip(res_idx, 0, c_len - 1)
                pred_243 = self._infer_window(chunk[res_idx], use_flip_tta=use_flip_tta)
                # Map each unique source frame to the median/first resampled prediction slot
                back_indices = np.unique(res_idx, return_index=True)[1]
                outputs.append(pred_243[back_indices])

        return np.concatenate(outputs, axis=0)[:n_frames]

    def predict_sequence(
        self,
        keypoints_2d_px: np.ndarray,  # (T, K, 2)
        scores_2d: np.ndarray,        # (T, K)
        width: int,
        height: int,
        source_schema: str = "coco_17",
        use_flip_tta: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Convert 2D pose sequence (RTMPose-M COCO-17 or BlazePose-33) -> (T, 17, 3) H36M 3D."""
        if self._model is None:
            raise RuntimeError("PoseMamba-L model not loaded; call load_model() first.")

        if source_schema == "blazepose_33":
            coco_px, coco_scores = blazepose33_to_coco17(keypoints_2d_px, scores_2d)
        elif source_schema == "h36m_17":
            h36m_px = keypoints_2d_px[:, :, :2].astype(np.float32)
            h36m_scores = scores_2d.astype(np.float32)
            h36m_clean = _interpolate_low_conf_joints(h36m_px, h36m_scores)
            norm = normalize_posemamba_screen(h36m_clean, width, height)
            t0 = time.perf_counter()
            out_3d = self._infer_clip_sequence(
                norm, use_flip_tta=self.use_flip_tta if use_flip_tta is None else use_flip_tta
            )
            return out_3d, h36m_scores, (time.perf_counter() - t0) * 1000.0
        else:
            coco_px = keypoints_2d_px[:, :17, :2].astype(np.float32)
            coco_scores = scores_2d[:, :17].astype(np.float32)

        coco_clean = _interpolate_low_conf_joints(coco_px, coco_scores)
        h36m_px = coco17_to_h36m17_coords(coco_clean, coco_scores)
        h36m_scores = coco17_scores_to_h36m17(coco_scores)
        norm = normalize_posemamba_screen(h36m_px, width, height)

        t0 = time.perf_counter()
        out_3d = self._infer_clip_sequence(
            norm, use_flip_tta=self.use_flip_tta if use_flip_tta is None else use_flip_tta
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_3d, h36m_scores, elapsed_ms

    def get_keypoint_schema(self) -> KeypointSchema:
        return H36M_17_SCHEMA

    def get_model_metadata(self) -> ModelMetadata:
        return self._metadata

    def release_resources(self) -> None:
        self._model = None
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()
