"""Common model adapter contract and canonical pose output schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class KeypointSchema:
    """Canonical definition of a pose model's landmarks and bone topology."""

    name: str
    num_keypoints: int
    names: tuple[str, ...]
    skeleton_edges: tuple[tuple[int, int], ...]
    left_indices: tuple[int, ...]
    right_indices: tuple[int, ...]
    left_right_pairs: tuple[tuple[int, int], ...]
    supports_3d: bool = False
    coordinate_system_3d: str = "none"  # none | root_relative_m | camera_relative_estimate


@dataclass(frozen=True)
class ModelMetadata:
    """Model identity, provenance, licensing, and hardware metadata."""

    model_id: str
    name: str
    variant: str
    task_type: str  # pose_2d | pose_3d | person_detection
    version: str
    source_repo: str
    checkpoint_location: str
    checkpoint_sha256: str | None
    code_license: str
    weight_license: str
    training_datasets: tuple[str, ...]
    commercial_status: str  # cleared | research_only | prohibited
    keypoint_format: str
    input_resolution: str
    hardware_requirements: str
    selection_status: str = "candidate"
    notes: str = ""


@dataclass
class PreprocessContext:
    """Optional contextual hints (e.g., detected athlete bounding box or track ID)."""

    target_bbox_xyxy: tuple[float, float, float, float] | None = None
    track_id: int | None = None
    frame_index: int = 0
    timestamp_ms: float = 0.0


@dataclass
class FrameMeta:
    """Metadata needed to map model coordinates back to source video dimensions."""

    frame_index: int
    timestamp_ms: float
    orig_width: int
    orig_height: int
    scale: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0
    bbox_xyxy: tuple[float, float, float, float] | None = None
    track_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PoseFramePrediction:
    """Unified output emitted by all 2D and 3D pose model adapters."""

    frame_index: int
    timestamp_ms: float
    keypoints_2d_px: np.ndarray  # (N, 2) float32 in original frame pixels
    keypoints_2d_norm: np.ndarray  # (N, 2) float32 normalized to [0, 1]
    scores_2d: np.ndarray  # (N,) float32 confidence in [0, 1]
    visibility: np.ndarray | None = None  # (N,) float32 if provided by model
    keypoints_3d: np.ndarray | None = None  # (N, 3) float32 if 3D supported
    coordinate_system_3d: str = "none"
    bbox_xyxy: tuple[float, float, float, float] | None = None
    track_id: int | None = None
    inference_ms: float = 0.0
    detection_found: bool = True


class PoseModelAdapter(ABC):
    """Abstract adapter contract shared by all 2D and 3D pose candidates."""

    @abstractmethod
    def load_model(self, device: str = "cpu", **kwargs: Any) -> None:
        """Load model weights/runtime into memory on demand."""

    @abstractmethod
    def preprocess(
        self, frame_bgr: np.ndarray, context: PreprocessContext | None = None
    ) -> tuple[Any, FrameMeta]:
        """Prepare model input tensor/image and capture inverse-transform metadata."""

    @abstractmethod
    def predict(self, model_input: Any) -> Any:
        """Run raw forward inference on preprocessed input."""

    @abstractmethod
    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        """Decode model output into original video frame coordinates and confidences."""

    @abstractmethod
    def get_keypoint_schema(self) -> KeypointSchema:
        """Return landmark definitions, bone topology, and left/right symmetry pairs."""

    @abstractmethod
    def get_model_metadata(self) -> ModelMetadata:
        """Return model provenance, licensing, and hardware profile."""

    @abstractmethod
    def release_resources(self) -> None:
        """Unload weights/sessions and trigger memory reclamation."""

