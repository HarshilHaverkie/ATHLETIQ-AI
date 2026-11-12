# AthletiQ AI — Final Model Selection Report (Updated: RTMPose-M + PoseMamba-L Architecture)

**Product:** AthletiQ AI (*Haverkie AI*)  
**Decision Date:** 2026-11-11  
**Baseline Hardware:** Apple M2 (ARM64, 8 cores, **8 GB Unified RAM**, ONNX CPU for 2D detection/pose + PyTorch MPS/CPU for temporal 3D lifting)

---

## 1. Methodology & Decision Criteria

Candidates were evaluated for biomechanical fidelity, temporal 3D consistency, memory envelope on 8 GB unified RAM, and transparent **code vs. checkpoint/dataset licensing governance**:

- **Pipeline Architecture:** Decoupled sequential two-stage pipeline (`RTMPose-M` 2D extraction -> explicit resource release -> `PoseMamba-L` temporal 2D-to-3D lifting), preserving the modular `PoseModelAdapter` contract and retaining `MediaPipe Heavy/Full` strictly as an optional rollback/benchmarking baseline.
- **Commercial License Transparency:** Source code, Hugging Face model card tags, and checkpoint training dataset configs (`PoseMamba_train_h36m_L.yaml`) are audited separately (`commercial_status = "requires_dataset_review"` vs `"commercially_clear"` vs `"prohibited"`).
- **Hard Hardware Gate:** Must load and process videos sequentially inside **8 GB Unified RAM** without requiring an NVIDIA CUDA GPU.

---

## 2. Production & Rollback Model Matrix

| Role | Selected Model | Schema | Key Metrics (Real Online Clips) | License & Dataset Provenance | Status |
|---|---|---|---|---|---|
| **Primary 2D Detector** | **RTMPose-M (`rtmpose_m_coco`)** + `YOLOX-tiny` | `coco_17` (17 kp) | `12.83–17.76 FPS` (`56.31–77.93 ms`), `0.8748–0.8934` conf on clear squats, `0.003079–0.004962` 2D jitter | **Apache-2.0** code (`rtmlib`/MMPose); pure COCO **CC BY 4.0** recommended export for commercial redistribution | **Selected Primary (2D)** |
| **Primary 3D Lifter** | **PoseMamba-L (`posemamba_l`)** | `h36m_17` (17 kp, `root_relative_m`) | `bone_length_cv_3d`: **`0.0278–0.0362`** (stationary clips); raw `jitter_3d`: **`0.004505–0.004858`** (`0.002498–0.003186` smoothed); **2.94–5.90 FPS** amortized (`~20.3s` per `243`-frame window on M2 MPS); peak RSS `723.7–1004.1 MB` | Code & HF model card: **Apache-2.0**. Training dataset (`PoseMamba_train_h36m_L.yaml`): **Human3.6M (`H36M-SH`)** (`requires_dataset_review` before SaaS redistribution) | **Selected Primary (3D)** |
| **Rollback Baseline** | **MediaPipe Pose Landmarker Heavy / Full** | `blazepose_33` (33 kp) | Heavy: `8.99–15.39 FPS`, `bone_length_cv_3d = 0.0809–0.0863`, raw `jitter_3d = 0.028869–0.048729`, peak RSS `1076.8–2021.3 MB` at 4K | **Apache-2.0** code + `.task` weights (zero H36M dependency) | **Rollback / Benchmark Only** |
| **Multi-Person Fast Alt.** | `RTMPose-S` / `MoveNet Thunder` | `coco_17` | `RTMPose-S` good fallback; `MoveNet` rejected due to `27.08%` barbell missing joints | Apache-2.0 | **Candidate / Rejected** |
| **Retained / Deferred 3D** | `FMPose3D`, `RTMW3D-L`, `MotionAGFormer`, `MotionBERT` | `h36m_17` / 133-kp | Higher compute or NC-tagged weights (`FMPose3D` `NC`, `RTMW3D` Cocktail14/H3WB, `VideoPose3D` `CC BY-NC`) | Restricted / NC / CUDA-heavy | **Deferred / Prohibited** |

---

## 3. Why `RTMPose-M` + `PoseMamba-L` Was Selected

### 3.1 Primary 2D Production Model: **RTMPose-M (`rtmpose_m_coco`)**
1. **Top-Down Athlete Isolation:** Paired with `YOLOX-tiny` person detection (`GET /videos/{id}/detect-people`), avoiding single-person ROI drift in multi-person gyms or coaching facilities.
2. **Clean H36M-17 Compatibility:** Emits standard 17 COCO keypoints (`coco_17`) that map cleanly via `coco17_to_h36m17_coords` + aspect-preserving screen normalization directly into `PoseMamba-L` without BlazePose landmark approximations.
3. **Production Stability on CPU:** Uses ONNX `CPUExecutionProvider` (bypassing macOS ORT `CoreMLExecutionProvider` rank mismatch on YOLOX-tiny), delivering `56.31–77.93 ms/frame` (`12.83–17.76 FPS`) with `0%` core joint drops on clear squat footage.

### 3.2 Primary 3D Lifting Model: **PoseMamba-L (`nankingjing/PoseMamba`, AAAI 2025)**
1. **3× Tighter 3D Skeleton Rigidity & ~10× Lower 3D Jitter vs MediaPipe Heavy:**
   - Across fixed-camera squat clips (`squat_outdoor_front.mp4`, `squat_wikimedia.webm`), `PoseMamba-L` achieved **`bone_length_cv_3d = 0.0278–0.0362`** compared to **`0.0809–0.0863`** for `MediaPipe Heavy`.
   - Temporal acceleration jitter (`jitter_3d`) dropped by **8.7×–10.5×** raw (**`0.004505–0.004858`** vs **`0.028869–0.048729`**), and **`0.002498–0.003186`** after velocity-adaptive 3D temporal smoothing using H36M confidence mapping (`coco17_scores_to_h36m17`).
   - Recovers true sagittal knee/hip flexion from straight-on front views where 2D image projection under-estimates flexion (`92.21°–139.31°` 3D knee angle vs `159.54°–180.0°` 2D on `squat_outdoor_front.mp4`).
2. **Runs Natively on Apple M2 (`mps` & `cpu`) Without CUDA Extensions:**
   - Upstream `selective_scan_cuda_core` was mathematically audited from `selective_scan_fwd_kernel.cuh` and implemented in `posemamba_model.py` (`selective_scan_torch`) using a numerically stable chunked parallel associative scan (`max abs diff = 4.77e-07` vs sequential reference), with automatic `_ssc_cuda` acceleration on Linux CUDA hosts.
   - `1×243×17×2` single-clip inference measured **`9.31 s` (`85.6 MB` delta RSS)** on Apple M2 `mps` vs `17.61 s` (`250.6 MB` RSS) on CPU (`~20.3 s` with flip TTA enabled across real video sequences; sequential peak RSS `723.7–1004.1 MB` after releasing RTMPose-M).
3. **Checkpoint Provenance & Licensing Governance:**
   - **Code (`nankingjing/PoseMamba`):** `Apache-2.0`.
   - **Checkpoint (`nankingjings/PoseMamba-weights/PoseMamba_L.bin`):** `114,344,438` bytes (`9,450,499` parameters), verified SHA-256 `031a033dbb4266f093d048e55758e55025c663f65db8d84291b6116794124501`.
   - **Audit Finding (`requires_dataset_review`):** Although both the repository and Hugging Face model card tag **Apache-2.0**, `PoseMamba_train_h36m_L.yaml` (`subset_list: [H36M-SH]`) and HF dataset tags (`human3.6m`) show `PoseMamba_L.bin` was trained on **Human3.6M**. AthletiQ AI flags `posemamba_l` transparently as `requires_dataset_review` and **retains `MediaPipe Heavy` (`Apache-2.0`) as a documented one-flag rollback option (`model_3d_key="mediapipe_heavy"`)**.
4. **Enforced Product Guardrail:** Still outputs **hip-centered root-relative 3D coordinates (`root_relative_m`, `is_calibrated_world = false`)**, labeled *"Uncalibrated Monocular Root-Relative 3D Estimate"*. Notice on `squat_mathworks.mp4` where the subject walks forward (`bbox_h: 287 px -> 555 px`), uncalibrated scale tracks apparent screen scale (`bone_cv = 0.1434`), confirming 2D/3D scale remains relative rather than metric.

---

## 4. Models Deprecated / Rejected from Active Inference

1. **MediaPipe Heavy (`mediapipe_heavy`):** Removed from default active inference pipeline; **retained** in `PoseModelRegistry` (`rollback_baseline`), `estimate_3d_pose_sequence`, and `NewAnalysisPage` strictly for benchmarking comparisons or immediate commercial-dataset-free rollback.
2. **FMPose3D (CVPR 2026):** `MLAdaptiveIntelligence/FMPose3D` carries explicit **Non-Commercial (`NC`)** checkpoint tags and targets multi-hypothesis CUDA GPUs (`N=40` sampling).
3. **VideoPose3D:** Archived repository + **CC BY-NC** non-commercial license (`prohibited`).
4. **Ultralytics YOLO (`v5/v8/v11`):** **AGPL-3.0** copyleft obligations (`prohibited`).
5. **RTMW-L / RTMW3D / MoveNet Lightning:** Non-commercial Cocktail14/H3WB dataset lineage or excessive occluded joint miss rates (`27.08%`).
6. **CoreML Execution Provider on macOS ORT `1.31`:** Fails on `YOLOX-tiny` static/inferred tensor rank mismatch; ONNX 2D inference stays pinned to `CPUExecutionProvider`.

