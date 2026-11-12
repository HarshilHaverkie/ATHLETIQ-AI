# AthletiQ AI — Phase 2 Measured Benchmark Results

**Hardware Environment:** Apple M2 (`arm64`, 8 CPU cores, **8 GB unified RAM**, no NVIDIA CUDA GPU), macOS `Darwin 27.2.0`, Python `3.12.6`, `onnxruntime 1.31.1`, `rtmlib 0.0.16`, `torch 2.15.0` (`mps` enabled for PyTorch 3D lifting), `mediapipe 1.2.2`, `ai-edge-litert 2.3.0`.  
**Standardized Online Test Clips:**
1. **`squat_mathworks.mp4`** (`720×1280`, `59.97 FPS` source, 60 sampled frames @ `20.0 FPS` max; athlete walks forward from `bbox_h = 287 px -> 555 px`)
2. **`squat_wikimedia.webm`** (`1280×720`, `30.0 FPS` source, 60 sampled frames @ `20.0 FPS` max; CC BY 3.0 barbell back squat rear-diagonal view)
3. **`sprint_plos.ogv`** (`640×360`, `29.97 FPS` source, 60 sampled frames @ `20.0 FPS` max; CC BY 4.0 4-panel split-screen montage edge case)
4. **`squat_outdoor_front.mp4`** (`3840×2160`, `29.97 FPS` source, 120 sampled frames @ `15.0 FPS` max; straight-on outdoor bodyweight squats)

> All metrics below are **real local measurements** emitted directly by `backend/app/research/pose_benchmark/run_phase2_benchmark.py` and `backend/app/research/pose_benchmark/run_posemamba_benchmark.py`, and persisted in `backend/app/research/pose_benchmark/reports/phase2/phase2_summary.json` and `posemamba_3d_benchmark.json`.

---

## 1. Clip 1 — `squat_mathworks.mp4` (Single-Person Bodyweight Squat)

| Model | Det Rate | Cold Load (ms) | Mean Latency (ms) | Effective FPS | Peak RSS (MB) | Mean Conf | Missing % | 2D RMS Jitter | 3D Bone CV | Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mediapipe_full` | 1.00 | 4700.17 | 21.43 | **46.65** | 338.91 | 0.9691 | 0.0% | **0.002792** | 0.0561 | None |
| `mediapipe_heavy` | 1.00 | 9226.13 | 104.75 | 9.55 | **258.36** | **0.9818** | 0.0% | 0.002796 | 0.0809 | None |
| `mediapipe_lite` | 1.00 | 11606.21 | 16.79 | 59.55 | 309.95 | 0.9690 | 0.0% | 0.003369 | **0.0518** | None |
| `rtmpose_s_coco` | 1.00 | 370.61 | 149.42 | 6.69 | 292.84 | 0.8846 | 0.0% | 0.003729 | — | None |
| `rtmpose_m_coco` | 1.00 | 188.88 | 250.03 | 4.00 | 274.17 | 0.8748 | 0.0% | 0.003079 | — | None |
| `rtmpose_l_coco` | 0.00 | — | — | — | 203.17 | — | 100% | — | — | `HTTPError 404` on upstream zip |
| `movenet_lightning` | 1.00 | 6735.71 | 3.77 | **265.04** | 288.06 | 0.4878 | 1.37% | 0.012917 | — | None |
| `movenet_thunder` | 1.00 | 6329.12 | 22.67 | 44.11 | 293.64 | 0.5488 | 1.27% | 0.008793 | — | None |
| `rtmw_l_wholebody` | 1.00 | 88822.28 | 576.32 | 1.74 | 352.47 | 0.9388 | 0.0% | 0.002930 | — | None |

---

## 2. Clip 2 — `squat_wikimedia.webm` (Rear-Diagonal Barbell Back Squat)

| Model | Det Rate | Mean Latency (ms) | Effective FPS | Peak RSS (MB) | Mean Conf | Core Missing % | 2D RMS Jitter | 3D Bone CV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mediapipe_heavy` | 1.00 | 111.25 | 8.99 | 374.41 | **0.8758** | 2.36% | **0.016208** | **0.0863** |
| `mediapipe_full` | 1.00 | 25.37 | 39.42 | 354.02 | 0.8597 | **0.0%** | 0.016737 | 0.0935 |
| `mediapipe_lite` | 1.00 | 15.84 | 63.12 | 357.98 | 0.8358 | **0.0%** | 0.018126 | 0.1018 |
| `rtmpose_m_coco` | 1.00 | 223.75 | 4.47 | 336.11 | 0.6942 | 0.14% | 0.018229 | — |
| `rtmpose_s_coco` | 1.00 | 197.39 | 5.07 | 421.67 | 0.7267 | **0.0%** | 0.018311 | — |
| `movenet_thunder` | 1.00 | 25.99 | 38.47 | 418.05 | 0.5477 | 7.78% | 0.020191 | — |
| `movenet_lightning` | 1.00 | 4.77 | 209.51 | 377.00 | 0.4033 | 27.08% | 0.035795 | — |
| `rtmw_l_wholebody` | 1.00 | 521.54 | 1.92 | 632.03 | 0.7388 | 0.0% | 0.018180 | — |

---

## 3. Clip 3 — `sprint_plos.ogv` (4-Panel Composite Edge-Case Stress Test)

Visual inspection of `comparison_grid_sprint_plos.png` confirmed `sprint_plos.ogv` is a 4-quadrant split-screen scientific montage (`Superior view`, `Left view`, overhead, front leg close-up). Single-person full-frame models exhibited expected drops in detection (`mediapipe_full`: `0.0167`, `movenet_thunder`: `0.05`, `mediapipe_heavy`: `0.60`, `mediapipe_lite`: `0.7167`), while top-down `YOLOX-tiny` detector models returned `1.0` box detection rate on low-confidence partial limbs (`rtmpose_s` conf `0.207`, `rtmpose_m` conf `0.175`). This reinforces our production recording guidelines requiring single-camera un-tiled footage.

---

## 4. CoreML Execution Provider Check on Apple M2 (`rtmpose_m_coco`)

- `CPUExecutionProvider`: `3.67 FPS` (`272.33 ms/frame`, `conf=0.8835`) on 30 frames of `squat_mathworks.mp4`.
- `CoreMLExecutionProvider` (`device="mps"`): **Failed at runtime** on `YOLOX-tiny` ONNX graph due to static vs inferred rank mismatch (`{1,1,1,3549,3549}` vs `{1,3549}`) in `onnxruntime 1.31.1`.
- **Action Taken:** Production ONNX inference on macOS ARM64 defaults explicitly to `CPUExecutionProvider`.

---

## 5. Additional Heavy-Variant Observation

An initial run using `rtmlib` `Body(mode="performance")` (`yolox_x` 378 MB + `rtmpose-x_384x288` 189 MB) required >7 minutes on CPU for a single 90-frame video clip (~2–3 seconds per frame), confirming heavyweight X-scale top-down stacks are unsuitable for CPU-first environments without dedicated GPU hardware.

Visual comparison grids are preserved under `backend/app/research/pose_benchmark/reports/phase2/comparison_grid_*.png`.

---

## 6. Integrated `RTMPose-M` → `PoseMamba-L` 3D Pipeline Benchmarks

Executed sequentially via `backend/app/research/pose_benchmark/run_posemamba_benchmark.py` (`RTMPose-M` on ORT CPU -> explicit resource release -> `PoseMamba-L` on PyTorch `mps` with H36M flip TTA, `PoseMamba_L.bin`, `9,450,499` params, `CLIP_LEN=243`).

### 6.1 Single-Clip Device Baseline (`1 × 243 × 17 × 2` Synthetic Probe)

- **Scan Precision (`selective_scan_torch` vs sequential CUDA reference math, `L=200`):** `4.77e-07` max absolute difference; CPU vs MPS parity `4.72e-06`.
- **CPU (`torch 2.15.0`):** `17,608.0 ms` (`250.6 MB` delta RSS).
- **Apple M2 GPU (`mps`):** `9,307.5 ms` (`85.6 MB` delta RSS — **1.89× faster** and **~2.9× lower RAM** per window).

### 6.2 Integrated Video Sequences (3D Stability, Speed & Memory RSS)

| Clip | Model Stage | Frames (FPS target) | Latency (`ms/frame`) | Effective FPS | Peak RSS (MB) | After-Release RSS | `bone_length_cv_3d` (Raw → Smoothed) | `jitter_3d` (Raw → Smoothed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`squat_mathworks`** (`720×1280`) | `rtmpose_m_coco` (CPU) | 60 (20) | 56.31 | 17.76 | 667.58 | 666.17 | — | — |
| **`squat_mathworks`** *(walking toward cam)* | **`posemamba_l` (MPS + TTA)** | 60 (20) | 339.56 *(20,373.7 ms seq)* | 2.94 | 723.66 | 474.97 | 0.1434 → 0.1364 | **0.004858 → 0.002591** |
| **`squat_wikimedia`** (`1280×720`) | `rtmpose_m_coco` (CPU) | 60 (20) | 63.96 | 15.63 | 791.36 | 790.89 | — | — |
| **`squat_wikimedia`** *(barbell rear-diag)* | **`posemamba_l` (MPS + TTA)** | 60 (20) | 330.61 *(19,836.8 ms seq)* | 3.02 | 1004.14 | 285.25 | **0.0362 → 0.0346** | **0.004505 → 0.002498** |
| **`squat_outdoor_front`** (`3840×2160`) | `rtmpose_m_coco` (CPU) | 120 (15) | 77.93 | 12.83 | 735.41 | 764.78 | — | — |
| **`squat_outdoor_front`** *(stationary front)* | **`posemamba_l` (MPS + TTA)** | 120 (15) | 169.54 *(20,344.7 ms seq)* | 5.90 | 765.06 | 261.41 | **0.0278 → 0.0312** | **0.004657 → 0.003186** |
| **`squat_outdoor_front`** *(Rollback)* | `mediapipe_heavy` (CPU) | 120 (15) | 64.97 | 15.39 | 1076.81 | — | 0.0861 | 0.048729 |

**Key Takeaways:**
- On stationary camera clips (`squat_wikimedia` and `squat_outdoor_front`), `PoseMamba-L` reduces 3D bone-length CV by **2.38×–3.10×** (`0.0278–0.0362` vs MediaPipe Heavy's `0.0861–0.0863`) and cuts raw 3D temporal acceleration jitter by **9.4×–10.5×** (`0.004505–0.004657` vs `0.042455–0.048729`).
- On `squat_mathworks`, the subject walks toward the camera from `bbox_h = 287 px` (frame 0) to `555 px` (frame 59); because monocular screen lifting is uncalibrated, global skeleton scale grows proportionally (`0.1434` bone CV), reinforcing the platform's strict `is_calibrated_world = false` / `"Uncalibrated Monocular Root-Relative 3D Estimate"` guardrail.

### 6.3 Calculated Joint Angles: 2D Image Plane vs `PoseMamba-L` 3D

| Clip | Signal Basis | L Knee Flexion (Min–Max, ROM) | R Knee Flexion (Min–Max, ROM) | L Hip Flexion (Min–Max) | Trunk Inclination (Min–Max) |
|---|---|---|---|---|---|
| **`squat_wikimedia`** *(rear-diag)* | 2D (`rtmpose_m_coco`) | 70.12°–177.71° (`107.59°`) | 51.79°–179.26° (`127.46°`) | 70.59°–179.87° | 2.22°–14.54° |
| **`squat_wikimedia`** *(rear-diag)* | **3D (`posemamba_l`)** | 40.97°–165.89° (`124.92°`) | 56.48°–175.9° (`119.42°`) | 76.94°–177.48° | 9.42°–26.34° |
| **`squat_outdoor_front`** *(front view)* | 2D (`rtmpose_m_coco`) | 159.54°–180.0° (`20.46°`) | 170.54°–180.0° (`9.46°`) | 150.79°–169.82° | 0.5°–2.89° |
| **`squat_outdoor_front`** *(front view)* | **3D (`posemamba_l`)** | **92.21°–139.31° (`47.1°`)** | **94.01°–132.7° (`38.69°`)** | **78.66°–152.8°** | **11.67°–41.66° (`29.98°`)** |

Because straight-on frontal cameras compress knee flexion and forward trunk lean along the optical $Z$-axis, planar 2D projections under-report knee flexion (`20.46°` ROM) and trunk lean (`2.38°` ROM), whereas `PoseMamba-L` 3D depth lifting recovers sagittal depth (`47.1°` 3D knee ROM, `29.98°` 3D trunk ROM).

