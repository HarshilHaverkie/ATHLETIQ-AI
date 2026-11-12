"""Model research, registry, measured benchmarks, and dataset licensing endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rbac import AuthContext, get_current_auth
from app.models import ModelBenchmark, ModelRegistry
from app.research.pose_benchmark.adapters.pose3d_adapters import assess_3d_candidates_on_host

router = APIRouter(prefix="/research", tags=["Model Research & Registry"])

DATASETS_AUDIT = [
    {"name": "COCO Keypoints (2017)", "type": "2D In-the-wild (17 kp)", "license": "CC BY 4.0 (annotations)", "commercial_use": True, "notes": "Permissive annotations; avoid redistributing raw Flickr images."},
    {"name": "MPII Human Pose", "type": "2D Activity (16 kp)", "license": "BSD (annotations) / YouTube media", "commercial_use": False, "notes": "Non-commercial only."},
    {"name": "AI Challenger", "type": "2D Human Pose (14 kp)", "license": "Custom Non-Commercial", "commercial_use": False, "notes": "Prohibited in commercial products."},
    {"name": "Human3.6M", "type": "3D Indoor MoCap (17/32 joints)", "license": "Academic-Only Agreement", "commercial_use": False, "notes": "Blocks out-of-the-box commercial use of H36M-trained 3D weights."},
    {"name": "3DPW", "type": "3D Outdoor + SMPL", "license": "Max Planck Non-Commercial", "commercial_use": False, "notes": "Scientific research only."},
    {"name": "Fit3D", "type": "3D Repetitive Fitness MoCap", "license": "Non-Commercial Research", "commercial_use": False, "notes": "Highly relevant domain; requires commercial agreement for product training."},
    {"name": "FineGym", "type": "Hierarchical Gymnastics Action / 2D", "license": "CC BY 4.0 (annotations)", "commercial_use": True, "notes": "Annotations cleared; source YouTube videos not redistributed."},
    {"name": "GymPose", "type": "2D Gymnastics Phases", "license": "Community / Research", "commercial_use": False, "notes": "Verify upstream broadcast rights before commercial training."},
    {"name": "SportsPose", "type": "3D Multi-view Sports (176k+ poses)", "license": "Custom Academic-Only", "commercial_use": False, "notes": "Academic email request only."},
]


@router.get("/models")
async def list_registered_models(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    rows = (await db.scalars(select(ModelRegistry).order_by(ModelRegistry.task_type, ModelRegistry.name))).all()
    return [
        {
            "id": str(m.id),
            "model_key": m.model_key,
            "name": m.name,
            "variant": m.variant,
            "task_type": m.task_type,
            "version": m.version,
            "source_repo": m.source_repo,
            "checkpoint_location": m.checkpoint_location,
            "code_license": m.code_license,
            "weight_license": m.weight_license,
            "commercial_status": m.commercial_status,
            "keypoint_schema": m.keypoint_schema,
            "input_resolution": m.input_resolution,
            "hardware_requirements": m.hardware_requirements,
            "selection_status": m.selection_status,
            "notes": m.notes,
        }
        for m in rows
    ]


@router.get("/benchmarks")
async def get_benchmark_results(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> dict[str, Any]:
    summary_path = (
        Path(__file__).resolve().parents[2]
        / "research"
        / "pose_benchmark"
        / "reports"
        / "phase2"
        / "phase2_summary.json"
    )
    local_runs: dict[str, Any] = {}
    if summary_path.exists():
        local_runs = json.loads(summary_path.read_text(encoding="utf-8"))

    db_benchmarks = (await db.scalars(select(ModelBenchmark))).all()
    return {
        "local_benchmark_clips": local_runs,
        "assessments_3d": [a.to_dict() for a in assess_3d_candidates_on_host(allow_non_commercial=False)],
        "db_benchmark_count": len(db_benchmarks),
    }


@router.get("/datasets")
async def get_dataset_info(auth: AuthContext = Depends(get_current_auth)) -> list[dict[str, Any]]:
    return DATASETS_AUDIT

