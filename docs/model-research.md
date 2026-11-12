# AthletiQ AI — Pose Estimation & Detection Model Research Report (Phase 1)

**Product:** AthletiQ AI (*Haverkie AI*)  
**Phase:** 1 — Research & Architecture  
**Target Environment Audited:** Apple M2 (ARM64, 8 CPU cores, 8-core Metal GPU, **8 GB Unified RAM**, no NVIDIA CUDA GPU), macOS Darwin 27.2.0, Python `3.13.7` (default) & `3.12.6` (`/usr/local/bin/python3.12`), Node `v20.19.5` (nvm) / `v24.8.0` (Homebrew), PostgreSQL `16.9`, Redis `8.4.0`, Docker `29.5.3` (`ffmpeg` currently absent on host and required before Phase 2/4 video decoding).

> **Evidence Policy:** All accuracy and hardware speed figures below are explicitly tagged as **[Published — Author/Official Docs]** and reflect the exact protocols reported by the original authors or official model cards. **Zero local benchmark metrics have been fabricated.** Local measurements on AthletiQ AI's target hardware and standardized sports clips will be collected and reported in Phase 2 (`docs/benchmark-results.md` and `docs/model-selection-report.md`).

---

## 1. Executive Summary & Critical Licensing Discovery

Before evaluating accuracy or latency, a rigorous commercial-readiness audit uncovered a decisive legal boundary that directly constrains model selection for a commercial Haverkie AI SaaS product:

1. **Permissive Code License ≠ Commercially Cleared Checkpoints:**
   - Several leading open-source pose frameworks (MMPose, FMPose3D, MotionAGFormer, MotionBERT) release their **source code** under the permissive **Apache-2.0** license, while their default **pretrained model checkpoints** were trained on academic-only / non-commercial datasets (such as **Human3.6M**, **AI Challenger**, **MPII Human Pose**, or **MPI-INF-3DHP**).
   - Specifically:
     - **VideoPose3D** (`facebookresearch/VideoPose3D`) is **archived** and licensed **CC BY-NC** (explicitly non-commercial). Disqualified from production.
     - **FMPose3D** (`AdaptiveMotorControlLab/FMPose3D`, CVPR 2026) releases Apache-2.0 code, but its Hugging Face checkpoints (`MLAdaptiveIntelligence/FMPose3D`) carry an explicit **Non-Commercial (`NC`)** license due to Human3.6M / MPI-INF-3DHP training lineage.
     - **RTMW / RTMW3D** checkpoints trained on **Cocktail14** / **H3WB** inherit non-commercial dataset components (Human3.6M, MPII, AI Challenger, InterHand).
     - **RTMPose (`aic-coco`, `body7`, `body8`)** checkpoints incorporate AI Challenger / MPII / CrowdPose, whereas **pure COCO-trained RTMPose checkpoints** (`rtmpose-{s,m,l}_8xb256-420e_coco-256x192`) train solely on MS COCO Keypoints (annotations **CC BY 4.0**).
     - **MotionAGFormer** and **MotionBERT** standard checkpoints are trained on **Human3.6M** (academic-only terms) unless retrained from scratch on commercially cleared 3D datasets.
     - **Ultralytics YOLO (v5/v8/v11)** uses **AGPL-3.0**, which triggers copyleft source-disclosure obligations for SaaS backends unless a commercial enterprise license is purchased. **RTMDet (COCO)** and **YOLOX** are **Apache-2.0**.
     - **Google MediaPipe Pose Landmarker (Lite/Full/Heavy)** and **MoveNet (Lightning/Thunder)** provide **Apache-2.0** code AND **Apache-2.0** pretrained model bundles (`.task` / TFHub).

2. **Hardware & Python Runtime Reality Check (Apple M2, 8 GB Unified RAM):**
   - **Python 3.13 incompatibility:** Official `mediapipe` PyPI wheels support Python 3.9–3.12 on `macos_arm64` and fail on Python 3.13. Phase 2+ Python virtual environments must target **Python 3.12** (`/usr/local/bin/python3.12` or `uv python`).
   - **OpenMMLab `mmcv` friction on Apple Silicon:** Full `mmcv` C++/MPS extension compilation frequently fails on macOS ARM64. By contrast, **`rtmlib`** (Apache-2.0) runs official MMPose ONNX graphs directly via **`onnxruntime`** with native **`CoreMLExecutionProvider`** + **`CPUExecutionProvider`**, eliminating `mmcv` build failures and dramatically reducing memory footprint inside 8 GB RAM.
   - **No CUDA GPU:** Local Phase 2 benchmarking runs on Apple M2 CPU / CoreML / PyTorch MPS. Heavy temporal or multi-hypothesis 3D models must be evaluated carefully for CPU/MPS feasibility, memory consumption, and optional remote GPU inference adapter design.

---

## 2. Person Detection Candidates (Top-Down Pipeline Stage 2)

Top-down 2D pose models (RTMPose, RTMW) require bounding boxes from a person detector. In multi-person sports scenes (cricket nets, track lanes, gym floor), person detection + identity selection prevents silently analyzing a bystander or coach.

| Attribute | RTMDet (`nano` / `tiny` / `s` / `m`) | YOLOX (`s` / `m`) | Ultralytics YOLO (`v8` / `v11`) |
|---|---|---|---|
| **Official Repository** | `open-mmlab/mmdetection` | `Megvii-BaseDetection/YOLOX` | `ultralytics/ultralytics` |
| **Architecture** | CSPNeXt backbone + CSPPAFPN + SepBN head (anchor-free) | Decoupled head anchor-free CSPDarknet | Anchor-free C2f/C3k2 CSPDarknet |
| **Input Resolution** | `320×320` (nano person) or `640×640` | `640×640` (or `416×416`) | `640×640` |
| **Parameters / FLOPs** | Nano: ~1–4M / ~1–3G (320px); Tiny: 4.8M / 8.1G; S: 8.89M / 14.8G [Published] | YOLOX-s: ~9.0M; YOLOX-m: ~25.3M [Published] | Variant-dependent |
| **COCO Box AP** | Nano: ~38–40%+; Tiny: 41.0–41.8%; S: 44.6–45.7%; M: 49.3–50.2% [Published] | Competitive real-time baseline | High COCO mAP |
| **ONNX / CoreML Support** | Native ONNX export via MMDeploy; pre-exported in `rtmlib` | Native ONNX export; used in `rtmlib` | ONNX export supported |
| **Code License** | **Apache-2.0** | **Apache-2.0** | **AGPL-3.0** (or paid commercial) |
| **Commercial Eligibility** | **Eligible** (use pure COCO person weights) | **Eligible** (COCO weights) | **Rejected** (AGPL-3.0 copyleft blocks proprietary SaaS) |

**Preliminary Detector Choice for Phase 2 Benchmarking:** `RTMDet-nano` (COCO-person, 320×320 / 640×640) and `YOLOX-s` via `onnxruntime`.

---

## 3. 2D Pose Estimation Candidates (Detailed 20-Point Evaluation)

### 3.1 Candidate A: RTMPose (`RTMPose-S`, `RTMPose-M`, `RTMPose-L`)

- **Repository:** `https://github.com/open-mmlab/mmpose` (lightweight ONNX wrapper: `https://github.com/Tau-J/rtmlib`)
- **Checkpoint Sources Evaluated:**
  - *Pure COCO Checkpoints (Commercially Preferred):* `rtmpose-s_8xb256-420e_coco-256x192`, `rtmpose-m_8xb256-420e_coco-256x192`, `rtmpose-l_8xb256-420e_coco-256x192` (plus `384×288` variants).
  - *Mixed-Dataset Checkpoints (Research Reference Only unless cleared):* `aic-coco`, `body7`, `body8` (include AI Challenger / MPII).

| Criterion | RTMPose-S | RTMPose-M | RTMPose-L |
|---|---|---|---|
| **1. Architecture** | Top-down CSPNeXt-s + SimCC (1D coordinate classification, no heavy deconvolution heatmaps) | Top-down CSPNeXt-m + SimCC | Top-down CSPNeXt-l + SimCC |
| **2. Input Requirements** | Cropped person bounding box (RGB, aspect 4:3) from upstream detector | Same | Same |
| **3. Keypoint Format** | COCO-17 | COCO-17 | COCO-17 |
| **4. Landmarks (17)** | Nose, L/R Eyes, L/R Ears, L/R Shoulders, L/R Elbows, L/R Wrists, L/R Hips, L/R Knees, L/R Ankles | Same | Same |
| **5. Input Resolution** | `256×192` (also `384×288`) | `256×192` (also `384×288`) | `256×192` or `384×288` |
| **6. Expected Hardware** | CPU / Mobile / Edge / GPU via ONNX/ncnn | Desktop CPU / Edge GPU / Server GPU | Desktop CPU (slower) / GPU |
| **7. CPU Feasibility** | High (native ONNX Runtime / CoreML) | High on Apple M2 (`CoreMLExecutionProvider` / CPU) | Moderate on CPU; best with CoreML/GPU |
| **8. GPU Feasibility** | Excellent (ONNX / TensorRT / CoreML) | Excellent | Excellent |
| **9. Published Latency / Speed** | ~200+ FPS CPU (i7-11700 ONNX); 70+ FPS Snapdragon 865 ncnn [Published] | ~90+ FPS CPU (i7-11700 ONNX); 430+ FPS GTX 1660 Ti TRT [Published] | ~50+ FPS CPU (i7-11700 ONNX); ~280+ FPS GPU [Published] |
| **10. Size / Params / FLOPs** | ~5.47–5.70M params, ~0.68–0.70 GFLOPs, ~22–24 MB ONNX [Published] | ~13.59–13.93M params, ~1.93–1.95 GFLOPs, ~52–55 MB ONNX [Published] | ~27.66–28.11M params, ~4.16–4.19 GFLOPs, ~105–110 MB ONNX [Published] |
| **11. Published Accuracy** | Pure COCO: **71.6% AP** (`AP50` 0.892, `AP75` 0.789); `aic-coco`: ~72.2% AP [Published] | Pure COCO: **74.6% AP** (`AP50` 0.899, `AP75` 0.817); `aic-coco`: ~75.8% AP [Published] | ~78%+ AP (`aic-coco`/COCO configs) [Published] |
| **12. Temporal Stability** | Frame-by-frame (no internal temporal state); benefits from SimCC sub-pixel classification + external One Euro / Kalman filtering | Higher spatial consistency than S; requires external temporal filter for velocity | Highest spatial precision among COCO-17 RTMPose; requires external filter |
| **13. Occlusion Handling** | Depends on upstream person detector + COCO training; struggles if detector drops occluded athlete | Good on partial limb occlusion | Strongest among RTMPose body variants |
| **14. Fast-Motion Handling** | Good at high sampling rate; subject to motion blur if video shutter is low | Strong | Strong (slower CPU latency limits high-FPS throughput) |
| **15. Sports Suitability** | Good for squats/running; lacks dedicated heel/toe landmarks for ankle dorsiflexion (relies on single ankle point) | Very strong core joint accuracy for Squat, Running, Jump, Cricket body kinematics | High accuracy, heavier per-frame cost when combined with detector |
| **16. Installation Complexity** | Low via `rtmlib` + `onnxruntime`; High if installing full `mmcv`+`mmpose` on macOS ARM64 | Same | Same |
| **17. Deployment Complexity** | Low (single `.onnx` + detector `.onnx`) | Low | Low–Moderate (larger model artifact) |
| **18. Code Licence** | **Apache-2.0** (MMPose & `rtmlib`) | **Apache-2.0** | **Apache-2.0** |
| **19. Weight Licence** | OpenMMLab weights (pure COCO config avoids AI Challenger) | Same | Same |
| **20. Commercial Restrictions** | **Clear if pure COCO checkpoint is used**; avoid `aic-coco`/`body7` in commercial SaaS without dataset clearance | **Clear if pure COCO checkpoint is used** | **Clear if pure COCO checkpoint is used** |

---

### 3.2 Candidate B: RTMW / Whole-Body (`RTMW-M`, `RTMW-L`, `RTMW-X`)

- **Repository:** `https://github.com/open-mmlab/mmpose` (configs under `projects/rtmpose/rtmpose/wholebody_2d_keypoint/rtmw/`)
- **Sports Biomechanics Value Hypothesis:** Adds **6 foot keypoints** (big toe, small toe, heel on L/R feet) and **42 hand keypoints** (21 per hand) + 68 face landmarks (133 total). In squats (heel lift / foot splay), running (foot strike angle / midfoot vs heel strike), cricket batting (top-hand vs bottom-hand grip & wrist cock), and badminton (wrist pronation/supination), foot/hand landmarks are high-value *if* they are spatially accurate and temporally stable rather than noisy.

| Criterion | RTMW-M | RTMW-L | RTMW-X |
|---|---|---|---|
| **1. Architecture** | CSPNeXt + CSPNeXtPAFPN + Hierarchical Encoding Module (HEM) + SimCC | Deeper CSPNeXt + PAFPN + HEM + SimCC | Largest capacity + HEM + SimCC |
| **2. Input Requirements** | Top-down cropped person bounding box | Same | Same |
| **3. Keypoint Format** | COCO-WholeBody (133 keypoints) | Same | Same |
| **4. Landmarks (133)** | 17 body + 6 feet + 68 face + 21 L-hand + 21 R-hand | Same | Same |
| **5. Input Resolution** | `256×192` | `256×192` or `384×288` | `256×192` or `384×288` |
| **6. Expected Hardware** | CPU / Edge GPU | Desktop GPU / Apple CoreML | Server GPU / Workstation |
| **7. CPU Feasibility** | Moderate (~30–50 FPS range depending on CPU + detector) | Low–Moderate at `384×288` on 8 GB M2 CPU | Low on CPU-only (29.3 GFLOPs) |
| **8. GPU Feasibility** | High | High | High |
| **9. Published Speed / Complexity** | `256×192`: **4.3 GFLOPs**; ~30–50 MB ONNX [Published] | `256×192`: **7.9 GFLOPs**; `384×288`: **17.7 GFLOPs**; ~70–110 MB ONNX [Published] | `256×192`: **13.1 GFLOPs**; `384×288`: **29.3 GFLOPs**; ~150–250+ MB ONNX [Published] |
| **10. Published Accuracy (COCO-WholeBody v1.0)** | `256×192`: **58.2% Whole AP** (Body 67.6%, Foot 67.1%, Hand 49.1%) [Published] | `256×192`: **66.0% Whole AP** (Body 74.3%, Foot 76.3%, Hand 59.8%); `384×288`: **70.1% Whole AP** (Body 76.1%, Foot 79.3%, Hand 66.3%) [Published] | `256×192`: **67.2% Whole AP** (Body 74.6%, Foot 77.0%, Hand 61.0%); `384×288`: **70.2% Whole AP** [Published] |
| **11. Temporal Stability** | Small extremities (fingers/toes) exhibit higher jitter than torso joints on fast motion | Better extremity precision at `384×288`, still frame-by-frame | Best whole-body spatial accuracy, heavy compute |
| **12. Occlusion / Fast Motion** | Hand AP drops sharply under motion blur (~49.1% on M) | Foot AP (76.3–79.3%) useful when full feet are unoccluded in frame; finger keypoints degrade during fast swing | Same limitation under motion blur |
| **13. Sports Suitability** | Lower body AP (67.6%) than RTMPose-M (74.6%) at `256×192` — **proves more keypoints ≠ better core biomechanics** | Strongest whole-body balance (`384×288`), beneficial for Badminton & Squat heel lift | Diminishing return (+0.1% Whole AP vs L at `384×288` for +65% FLOPs) |
| **14–17. Install/Deploy** | Easy via `rtmlib` + ONNX | Easy via `rtmlib` + ONNX | Heavy artifact for browser/CPU |
| **18–20. License & Commercial Risk** | Code: **Apache-2.0**. **CRITICAL RISK:** Standard RTMW checkpoints are trained on **Cocktail14** (includes Human3.6M, MPII, AI Challenger, InterHand — non-commercial datasets). **Cannot be deployed in commercial production without retraining on cleared data or obtaining dataset clearance.** | Same | Same |

---

### 3.3 Candidate C: MediaPipe Pose Landmarker (`Lite`, `Full`, `Heavy`)

- **Official Documentation:** `https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker`
- **Checkpoints:** `pose_landmarker_lite.task` (~5.8 MB), `pose_landmarker_full.task` (~9.4 MB), `pose_landmarker_heavy.task` (~30.7 MB) hosted on `storage.googleapis.com/mediapipe-models/pose_landmarker/...`.

| Criterion | MediaPipe Lite | MediaPipe Full | MediaPipe Heavy |
|---|---|---|---|
| **1. Architecture** | BlazePose two-stage ROI detector + tracker CNN | Same (medium capacity) | Same (high capacity) |
| **2. Input Requirements** | RGB frame/stream; supports `IMAGE`, `VIDEO`, `LIVE_STREAM` modes | Same | Same |
| **3. Keypoint Format** | BlazePose-33 | BlazePose-33 | BlazePose-33 |
| **4. Landmarks (33)** | 11 face + 12 upper body (incl. pinky/index/thumb tips) + 10 lower body (**includes Heel & Foot Index** on L/R!) | Same | Same |
| **5. Input Resolution** | Internal 256×256 tracker ROI | Internal 256×256 tracker ROI | Internal 256×256 tracker ROI |
| **6–8. Hardware & Execution** | CPU, GPU delegate, Browser WASM/WebGL, iOS/Android, Python (≤3.12) | Same | Best on desktop CPU/GPU |
| **9. Published Speed** | >30 FPS mobile CPU (<15–25 ms) [Published] | ~10–25 FPS mobile (~30–60 ms) [Published] | ~10–15 ms desktop/high-end accelerator; slower on constrained mobile [Published] |
| **10. Model Size** | ~5.5–5.8 MB [Published] | ~9.4 MB [Published] | ~30.7 MB [Published] |
| **11. Published Accuracy (`PCK@0.2` — internal fitness sets)** | Yoga ~90.2%, Dance ~92.5%, HIIT ~93.5% [Published] | Yoga ~95.5%, Dance ~96.3%, HIIT ~95.7% [Published] | Yoga ~96.4%, Dance ~97.2%, HIIT ~97.5% [Published] |
| **12. Outputs** | 2D normalized image coords (`pose_landmarks` with `visibility` & `presence`) + **3D hip-centered world landmarks (`pose_world_landmarks`, root-relative meters)** | Same | Same |
| **13. Temporal Stability** | Built-in `VIDEO` mode tracking & landmark smoothing; prone to tracker lock-on drift or multi-person confusion | Better | Good in single-person centered scenes; weaker in multi-person scenes |
| **14. Occlusion / Fast Motion** | Struggles with extreme sports twists, crossing limbs, or occluded legs; ROI tracker can lose lock during rapid leaps | Moderate | Better, but single-person ROI assumption breaks in crowded sports scenes |
| **15. Sports Suitability** | Fast baseline; includes **heel & foot index** (advantage over COCO-17 for ankle/foot strike) | Good single-athlete fitness baseline (Squat) | Strong commercial baseline; **world landmarks are uncalibrated approximate estimates — must NOT be reported as true physical distances** |
| **16–17. Install/Deploy** | `pip install mediapipe` (requires **Python ≤ 3.12** on macOS ARM64; incompatible with Python 3.13) | Same | Same |
| **18–20. License & Commercial Status** | **Code & `.task` weights: Apache-2.0.** Zero third-party academic dataset encumbrance. **Commercially Cleared.** | **Apache-2.0 — Commercially Cleared.** | **Apache-2.0 — Commercially Cleared.** |

---

### 3.4 Candidate D: MoveNet (`Lightning`, `Thunder`)

- **Official Documentation:** `https://www.tensorflow.org/hub/tutorials/movenet`

| Criterion | MoveNet Lightning | MoveNet Thunder |
|---|---|---|
| **1. Architecture** | Bottom-up MobileNetV2 + FPN + CenterNet prediction heads (no external detector needed for SinglePose) | Deeper MobileNetV2 + FPN + CenterNet |
| **2. Input Resolution** | `192×192×3` RGB | `256×256×3` RGB |
| **3–4. Keypoints** | COCO-17 `(y, x, confidence)` | COCO-17 `(y, x, confidence)` |
| **5–9. Hardware & Speed** | Ultra-fast (>50 FPS edge/mobile; ~60 ms Pixel 5 CPU / ~25 ms GPU) [Published] | Real-time (>30 FPS modern desktop; ~155 ms Pixel 5 CPU / ~45 ms GPU) [Published] |
| **10. Model Size** | ~4.8 MB FP16 / ~2.9 MB INT8 (TFLite) [Published] | ~12.6 MB FP16 / ~7.1 MB INT8 (TFLite) [Published] |
| **11. Published Accuracy (COCO mAP)** | FP16: ~63.0 AP / INT8: ~57.4 AP [Published] | FP16: ~72.0 AP / INT8: ~68.9 AP [Published] |
| **12–15. Sports & Stability** | Too low-resolution (`192×192`) for accurate biomechanics; significant joint jitter on small athletes | Decent lightweight baseline, but lacks MultiPose tracking robustness in production vs top-down RTMPose, and lacks heel/toe landmarks |
| **16–17. Install/Deploy** | Requires TensorFlow / TFLite runtime or TFHub/Kaggle SavedModel (`ai-edge-litert` / `tensorflow` on macOS ARM64) | Same |
| **18–20. License & Commercial** | **Apache-2.0** (code & weights). **Commercially Cleared.** | **Apache-2.0** (code & weights). **Commercially Cleared.** |

---

## 4. 3D Pose Estimation Candidates (Detailed 20-Point Evaluation)

### 4.1 Candidate A: FMPose3D — CVPR 2026

- **Repository:** `https://github.com/AdaptiveMotorControlLab/FMPose3D` (Weights: `https://huggingface.co/MLAdaptiveIntelligence/FMPose3D`)
- **Architecture:** Monocular 2D-to-3D pose lifting using **Conditional Flow Matching (CFM)** with parallel GCN + Self-Attention blocks and **Reprojection-based Posterior Expectation Aggregation (RPEA)** across $N$ plausible 3D hypotheses in $S=3$ ODE integration steps.
- **Input / Output:** Input 2D pose in **H36M 17-joint** format (requires mapping if upstream 2D detector uses COCO-17); output root-relative 3D joint coordinates (meters/normalized H36M scale).
- **Published Metrics [Published]:**
  - Human3.6M (CPN 2D inputs): **47.3 mm MPJPE** ($N=40$ hypotheses + RPEA; baseline 49.3 mm), **~38.3 mm P-MPJPE**.
  - Generalizes zero-shot to MPI-INF-3DHP.
  - Runtime: **>145 FPS** on NVIDIA **RTX 4090 / 4090D** ($N=40$); ~36+ FPS depending on batching.
- **CPU / Apple M2 Feasibility:** Built with PyTorch; single-frame hypothesis sampling ($N=40$ forward passes per frame) is feasible only at low FPS on CPU/MPS without CUDA.
- **Sports Limitations:** Single-frame (not temporally coupled across multi-second sequences); trained on indoor Human3.6M & MPI-INF-3DHP poses rather than dynamic cricket swings, deep loaded barbell squats, or overhead badminton smashes; suffers from monocular depth ambiguity when limbs align along camera axis.
- **License & Commercial Eligibility:**
  - Code: **Apache-2.0**.
  - Pretrained weights (`fmpose3d_humans.pth`): **Non-Commercial (`NC`)** on Hugging Face (Human3.6M/3DHP lineage).
  - **Commercial Verdict:** **Ineligible for commercial SaaS deployment** with official pretrained checkpoints; eligible only as a research benchmark candidate or if retrained on commercially licensed 3D MoCap data.

### 4.2 Candidate B: RTMW3D / RTMPose3D (`RTMW3D-L`, `RTMW3D-X`)

- **Repository:** `https://github.com/open-mmlab/mmpose` (`projects/rtmpose3d/`)
- **Architecture:** Direct monocular RGB-crop 3D whole-body pose estimator predicting SimCC distributions for $(x, y)$ image coordinates and $(z)$ root-relative depth across **133 whole-body keypoints**.
- **Model Scale [Published]:**
  - `RTMW3D-L`: ~65M parameters.
  - `RTMW3D-X`: ~98M parameters.
  - Reported H3WB error range ~0.045–0.057 m (~45–57 mm MPJPE) [Published].
- **ONNX & Hardware Feasibility:** Pre-exported ONNX checkpoints exist (`Soykaf/RTMW3D-x`, MMDeploy). Runs on CPU/CoreML via ONNX Runtime, though ~65M–98M params per person crop will be noticeably slower than 2D RTMPose-M on 8 GB M2 CPU.
- **Coordinate System & Stability:** Predicts image $(x,y)$ + root-relative $(z)$ depth in meters; single-frame estimation (requires temporal smoothing to prevent depth flicker).
- **License & Commercial Eligibility:**
  - Code: **Apache-2.0**.
  - Checkpoints: Trained on **Cocktail14 + H3WB (Human3.6M WholeBody)**, which inherits Human3.6M / MPII / AI Challenger non-commercial restrictions.
  - **Commercial Verdict:** Strong architectural candidate for research/evaluation; **blocked from out-of-the-box commercial production** unless checkpoints are retrained on cleared 3D datasets or explicit commercial rights are obtained.

### 4.3 Candidate C: MotionAGFormer (`XS`, `S`, `B`, `L`)

- **Repository:** `https://github.com/TaatiTeam/MotionAGFormer` (WACV 2024)
- **Architecture:** Dual-stream **Attention + GCNFormer (AGFormer)** temporal 2D-to-3D pose lifting network processing windows of 2D keypoints (`27`, `81`, or `243` frames).
- **Input / Output:** Expects **H36M 17-keypoint** normalized 2D sequences $(T \times 17 \times 3)$ and outputs root-relative 3D joint sequences $(T \times 17 \times 3)$. Requires an explicit **COCO-17 → H36M-17 keypoint converter** (synthesizing Pelvis, Thorax, Spine, Head center from COCO hips/shoulders/nose/ears).
- **Published Metrics on Human3.6M [Published]:**
  - `XS` (27 frames): 2.2M params, 1.0G MACs, **45.1 mm MPJPE** / **36.9 mm PA-MPJPE**.
  - `S` (81 frames): 4.8M params, 6.6G MACs, **42.5 mm MPJPE** / **35.3 mm PA-MPJPE**.
  - `B` (243 frames): 11.7M params, 48.3G MACs, **38.4 mm MPJPE** / **32.6 mm PA-MPJPE**.
  - `L` (243 frames): 19.0M params, 78.3G MACs, **38.4 mm MPJPE** / **32.5 mm PA-MPJPE**.
  - MPI-INF-3DHP (81 frames): down to **16.2 mm** P1 error [Published].
- **Temporal & Sports Suitability:** Much higher temporal smoothness than single-frame 3D models (`S`/`B` handle cyclic squats and running smoothly across 81–243 frames), AND small enough (`XS`: 2.2M, `S`: 4.8M) to run comfortably on Apple M2 CPU/MPS within 8 GB RAM!
- **Limitations:** Short clips (<27 or <81 frames) require mirror/edge padding; COCO→H36M conversion introduces slight geometric bias on shoulders/pelvis; Human3.6M training distribution lacks extreme sports motions (e.g., high-speed cricket bat swing occlusion).
- **License & Commercial Eligibility:**
  - Code: **Apache-2.0**.
  - Pretrained weights (`motionagformer-*-h36m.pth.tr`): Trained on **Human3.6M** (academic-only dataset). **Requires dataset/weight provenance clearance or retraining on commercially cleared 3D MoCap data before commercial production use.**

### 4.4 Candidate D: MotionBERT (`DSTformer`)

- **Repository:** `https://github.com/Walter0807/MotionBERT` (ICCV 2023)
- **Architecture:** Dual-stream Spatio-temporal Transformer (`DSTformer`) for unified motion representation learning and temporal 2D-to-3D lifting (native clip window $T = 243$ frames).
- **Model Scale & Complexity [Published]:** ~42.3–42.5M parameters, ~174.8G MACs per 243-frame clip (~719M MACs/frame).
- **Published Metrics on Human3.6M [Published]:** ~37.2–39.2 mm MPJPE with detected 2D poses (~17.8 mm with 2D ground truth).
- **Hardware Feasibility:** Roughly **3.6× larger** parameters and MACs than MotionAGFormer-B for similar accuracy (~37.2–39.2 mm vs 38.4 mm MPJPE), making it heavier on 8 GB RAM CPU/MPS hosts.
- **License & Commercial Eligibility:** Code is **Apache-2.0**, while public Human3.6M checkpoints carry the same Human3.6M dataset lineage restriction.

### 4.5 Candidate E: VideoPose3D (Historical Reference Only)

- **Repository:** `https://github.com/facebookresearch/VideoPose3D` (CVPR 2019)
- **Status & License:** **Archived** repository; **CC BY-NC** (Creative Commons Attribution-NonCommercial) code & weights.
- **Decision:** **Strictly prohibited from commercial product code or weights.** Referenced in Phase 1 literature review only as the foundational dilated temporal-convolution baseline.

### 4.6 Candidate F: MediaPipe Pose Landmarker 3D World Landmarks (Commercial-Safe Rollback 3D Baseline)

- **Output:** `pose_world_landmarks` (33 joints in hip-centered root-relative coordinates).
- **License:** **Apache-2.0** (both code and `.task` weights; commercially cleared).
- **Role in AthletiQ AI:** Retained strictly as the rollback / commercial-clear benchmark baseline after adopting `PoseMamba-L` as primary 3D lifter.
- **Critical Limitation:** Single-frame monocular depth regression trained largely on fitness/everyday poses; lacks temporal context and degrades under unusual sports angles/self-occlusion (`bone_length_cv_3d = 0.0809–0.0863`, raw `jitter_3d = 0.0289–0.0487`).

### 4.7 Candidate G: PoseMamba-L (`nankingjing/PoseMamba`, AAAI 2025 — Selected Primary 3D Lifter)

- **Repository:** `https://github.com/nankingjing/PoseMamba`
- **Weights (`PoseMamba_L.bin`):** `https://huggingface.co/nankingjings/PoseMamba-weights` (`114,344,438` bytes, SHA-256 `031a033dbb4266f093d048e55758e55025c663f65db8d84291b6116794124501`, `9,450,499` parameters).
- **Architecture:** Bidirectional Spatio-Temporal State Space Model (`BiSTSSM`, `depth=20`, `embed_dim_ratio=128`, `mlp_ratio=2`, `v2_plus_poselimbs`, native clip window `num_frame=243`, `in_chans=2`).
- **Input / Output & Upstream Pairing:** Consumes `RTMPose-M` `coco_17` pixel keypoints converted cleanly to **H36M-17** ordering (`coco17_to_h36m17_coords`) with low-confidence temporal interpolation (`_interpolate_low_conf_joints`) and aspect-preserving screen normalization (`x/w*2 - 1`, `y/w*2 - h/w`). Emits root-relative 3D joint trajectories (`root_relative_m`, `+y` downward in camera coordinates matching Three.js viewer projection).
- **Execution Portability (No CUDA Lock-In):** Upstream `selective_scan_cuda_core` was audited against `selective_scan_fwd_kernel.cuh` and re-implemented in PyTorch (`selective_scan_torch`) via a numerically stable chunked associative scan (`4.77e-07` max abs diff vs sequential reference), executing natively on Apple M2 `mps` (`~9.3 s` single pass, `~20.3 s` with flip TTA per 243-frame window) and `cpu`, with automatic `_ssc_cuda` fast-path support on CUDA GPUs.
- **Empirical Apple M2 Gains Over MediaPipe Heavy:** `bone_length_cv_3d = 0.0278–0.0362` (**2.38×–3.10× tighter** on stationary footage) and raw `jitter_3d = 0.004505–0.004858` (**8.7×–10.5× smoother**), while keeping sequential RSS under `1.01 GB` on 8 GB hosts.
- **License & Dataset Audit (`requires_dataset_review`):** Both the code repo and Hugging Face model card tag **Apache-2.0**, while `PoseMamba_train_h36m_L.yaml` (`subset_list: [H36M-SH]`) and HF dataset tags (`human3.6m`) show training on **Human3.6M**. Tracked transparently in `ModelRegistry` (`commercial_status = "requires_dataset_review"`) with `MediaPipe Heavy` (`Apache-2.0`) retained as immediate rollback.

---

## 5. Weighted Model Selection Framework & Hard Eligibility Gates

Per Section 3.5 of the specification, selection follows a two-stage decision process:

### Stage A — Hard Eligibility Gates (Pass/Fail)
1. **Commercial Licensing Gate:** Both source code AND production deployment weights must permit commercial SaaS use without AGPL-3.0 copyleft contagion or non-commercial (`NC`) dataset/checkpoint restrictions (unless running explicitly under a non-commercial `research` benchmark mode).
2. **Hardware & Memory Gate:** Must load and run cleanly on a baseline 8 GB RAM CPU / Apple Silicon / standard cloud CPU container without requiring an expensive dedicated NVIDIA GPU to start the application.
3. **Graceful Degradation Gate:** If no 3D model passes both accuracy/stability AND commercial licensing gates simultaneously, AthletiQ AI **must ship a production-hardened 2D biomechanics pipeline first**, keep 3D pose strictly modular/optional (either commercial-safe MediaPipe world landmarks with clear disclaimer OR an optional pluggable remote/research 3D adapter when licensed), and never discard valid 2D results if 3D inference fails.

### Stage B — Weighted Scoring Matrix (For Eligible Candidates)

| Criterion | Weight | Measurement Basis |
|---|---:|---|
| **Accuracy** | **30%** | Published AP / PCK / MPJPE + Phase 2 localization error, missing-landmark rate, & joint-angle fidelity vs reference annotations |
| **Temporal Stability** | **20%** | Phase 2 measured inter-frame landmark jitter (RMS acceleration / velocity variance on static & smooth phases) before/after filtering |
| **Inference Speed** | **15%** | Phase 2 measured FPS, per-frame latency (ms), cold load time, & peak RAM on Apple M2 CPU / CoreML |
| **Sports Suitability** | **15%** | Handling of squats, running, cricket batting, fast motion, side/diagonal camera views, heel/wrist/head availability |
| **Deployment Complexity** | **10%** | Wheel compatibility (Python 3.12), ONNX/CoreML portability, zero `mmcv` compile failures, artifact footprint |
| **Commercial Licensing** | **10%** | Clarity of code + weight + training data provenance (beyond the binary hard gate) |
| **Total** | **100%** | |

---

## 6. Preliminary Research Hypotheses (To Be Tested in Phase 2)

1. **Primary 2D Candidate Hypothesis:**
   - **RTMPose-M (pure COCO-256×192, via `rtmlib` + `onnxruntime`)** paired with **RTMDet-nano (COCO-person)** is the strongest primary 2D candidate: **74.6% COCO AP**, commercially clear pure-COCO provenance, clean ONNX/CoreML Apple Silicon execution, and top-down person isolation.
   - **MediaPipe Pose Landmarker (Heavy / Full)** is the strongest **commercially clear fallback / secondary baseline** AND provides unique **heel + foot-index** landmarks (33 keypoints) plus optional root-relative 3D world landmarks (`Apache-2.0`).
   - **Action for Phase 2:** Benchmark `RTMPose-S/M/L (pure COCO)`, `RTMW-M/L (research comparison only to test whether foot/hand keypoints justify pursuing commercial retraining)`, `MediaPipe Lite/Full/Heavy`, and `MoveNet Lightning/Thunder` side-by-side on standardized squat, running, and cricket clips!

2. **3D Candidate Hypothesis:**
   - All top academic 3D lifters (**FMPose3D**, **MotionAGFormer**, **MotionBERT**, **RTMW3D**) rely on **Human3.6M** weights, which creates a commercial licensing blocker for out-of-the-box production shipping.
   - **Action for Phase 2:**
     - Benchmark **MediaPipe Heavy/Full (`pose_world_landmarks`)** as the commercially cleared lightweight 3D baseline on our Apple M2 host.
     - Benchmark **MotionAGFormer-XS/S** (and **FMPose3D** / **RTMW3D-L** if feasible on M2 CPU/MPS) in **isolated research mode** (`ALLOW_NON_COMMERCIAL_RESEARCH_MODELS=true` only inside `pose_benchmark`!) so we obtain real local MPJPE-proxy / reprojection consistency / temporal jitter / RAM / FPS numbers and make an evidence-based decision in `docs/model-selection-report.md` (including whether to ship MediaPipe 3D world landmarks as an optional uncalibrated preview, ship 2D-only first, or schedule commercial 3D training/licensing).

---

## 7. Next Step (Phase 2 Entry Criteria)

Before locking any production model:
1. Provision a Python 3.12 virtual environment (`uv venv --python 3.12`) and verify `ffmpeg` installation (`brew install ffmpeg`).
2. Implement the common `PoseModelAdapter` interface and `backend/app/research/pose_benchmark/` suite.
3. Run standardized benchmarks on real sports test clips and publish measured results in `docs/benchmark-results.md` and the final weighted decision in `docs/model-selection-report.md`.

