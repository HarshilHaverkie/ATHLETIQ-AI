"""CLI runner to execute Phase 2 benchmarks across all standardized test clips."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running from repo root with `PYTHONPATH=backend`
from app.research.pose_benchmark.benchmark_runner import run_benchmark_suite


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    clips_dir = repo_root / "datasets" / "benchmark_clips"
    out_dir = repo_root / "backend" / "app" / "research" / "pose_benchmark" / "reports" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = [
        ("squat_mathworks", clips_dir / "squat_mathworks.mp4"),
        ("squat_wikimedia", clips_dir / "squat_wikimedia.webm"),
        ("sprint_plos", clips_dir / "sprint_plos.ogv"),
    ]

    summary: dict[str, object] = {}
    for clip_name, clip_path in clips:
        if not clip_path.exists():
            print(f"[SKIP] Missing clip: {clip_path}", file=sys.stderr)
            continue
        print(f"=== Benchmarking clip: {clip_name} ({clip_path.name}) ===")
        report = run_benchmark_suite(
            video_path=clip_path,
            clip_name=clip_name,
            output_dir=out_dir,
            max_frames=60,
            target_fps=20.0,
            include_research_models=True,
        )
        summary[clip_name] = {
            "video_meta": report["video_meta"],
            "results": report["results"],
            "comparison_grid_path": report["comparison_grid_path"],
        }
        for row in report["results"]:
            print(
                f"  - {row['model_id']:18s} | det={row['detection_success_rate']:.2f} "
                f"| fps={row['effective_fps']:6.2f} | ms={row['mean_inference_ms']:6.2f} "
                f"| rss={row['peak_rss_mb']:6.1f}MB | conf={row['mean_keypoint_confidence']:.3f} "
                f"| miss={row['core_joint_missing_pct']:5.1f}% | jitter={row['normalized_rms_jitter_2d']:.5f} "
                f"| err={row['error']}"
            )

    (out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved combined summary to:", out_dir / "phase2_summary.json")


if __name__ == "__main__":
    main()
