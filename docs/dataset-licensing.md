# AthletiQ AI — Dataset & Licensing Audit (Phase 1)

**Product:** AthletiQ AI (*Haverkie AI*)  
**Purpose:** Evaluate candidate 2D and 3D human pose and sports movement datasets for annotation quality, keypoint schema, sports relevance, preprocessing cost, and **commercial legal compliance** before downloading data or selecting pretrained weights.

---

## 1. Executive Licensing Matrix

| Dataset | Annotations | Video / Multi-View | Keypoint Schema | Code / Annotation License | Underlying Media / Access Terms | Commercial Training / Product Use |
|---|---|---|---|---|---|---|
| **COCO Keypoints** | 2D body (17 kp) + WholeBody extension | Still images only | COCO-17 (WholeBody: 133) | **CC BY 4.0** (annotations) | Flickr images retain original uploader licenses | **Permitted** (industry-standard; avoid redistributing raw Flickr images) |
| **MPII Human Pose** | 2D body | Still frames extracted from YouTube | 16 body joints | Simplified BSD (code/annotations) | Explicit **No Commercial Use** (YouTube copyright) | **PROHIBITED** |
| **AI Challenger** | 2D body | Still images | 14 body joints | Custom Non-Commercial | Academic research & teaching only | **PROHIBITED** |
| **Human3.6M** | 3D MoCap + 2D + RGB video | Yes (4-camera indoor studio, 50 Hz) | 32 / 17 H36M joints | Proprietary Academic Agreement | Manual registration; **Academic Use Only** | **PROHIBITED** |
| **3DPW** | 3D SMPL + 2D + RGB video | Yes (IMU + moving camera outdoor) | SMPL / 24+ joints | Max Planck Non-Commercial Agreement | Scientific research only | **PROHIBITED** |
| **Fit3D** | 3D MoCap + SMPL-X/GHUM + multi-view video | Yes (repetitive fitness movements) | 3D skeleton + SMPL-X | Non-Commercial Research License | Restricted to academic/research | **PROHIBITED** |
| **FineGym** | Temporal action/sub-action labels (+ FineGym-skeleton 2D) | Gymnastics videos (YouTube links) | Action hierarchy (derivative 2D skeletons) | **CC BY 4.0** (annotations) | Source videos hosted on YouTube (respect video copyright) | **Annotations Cleared (CC BY 4.0)**; do not redistribute raw YouTube footage |
| **GymPose** | 2D keypoints + gymnastics phase labels | Frame sequences | COCO-WholeBody / 25–26 kp | Community repo / Kaggle terms | Depends on upstream gymnastics broadcast media | **Verify upstream media rights** before commercial training; usable for research validation |
| **SportsPose** | 3D poses across 5 sports + multi-view video | Yes (176k+ 3D poses) | 3D body joints | Custom Academic-Only License | Request via academic email only | **PROHIBITED** |

---

## 2. Detailed Dataset Evaluations

### 2.1 COCO Keypoints (2017) & COCO-WholeBody
- **Scope:** ~200k+ images, >250k labeled person instances across everyday, outdoor, and recreational sports scenes.
- **Keypoints:** Standard 17 body landmarks (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). `COCO-WholeBody` extends annotations to 133 points (adds 6 foot, 68 face, 42 hand).
- **Strengths:** Universal 2D benchmark; pure COCO annotations are **CC BY 4.0**; strong in-the-wild scale and appearance diversity.
- **Limitations:** Still images only (no temporal continuity, motion blur profiles, or repetition labels); lacks dedicated athletic stances (e.g., side-view deep barbell squat or cricket front-foot stride at high frame rates).
- **Usage Decision:** Approved baseline benchmark reference and cleared pretraining lineage (`rtmpose-*-coco` checkpoints). Do **not** bulk-download raw images unless running a dedicated COCO validation benchmark.

### 2.2 MPII Human Pose
- **Scope:** ~25k images (~40k people) covering 410 human activities including sports/exercise.
- **Keypoints:** 16 joints (includes thorax and pelvis, omits facial eyes/ears).
- **Licensing Verdict:** **Non-commercial only.** Must **not** be used for commercial model training or commercial weight inheritance (`body7` / `body8` checkpoints).

### 2.3 Human3.6M (and H3WB Derivative)
- **Scope:** 3.6 million 3D poses across 11 professional actors performing 17 indoor scenarios (walking, sitting, greeting, posing, etc.) captured with Vicon MoCap at 50 Hz.
- **Licensing Verdict:** **Strictly Academic Only.** Requires institutional registration and prohibits commercial product use.
- **Critical Architecture Impact:** Because **FMPose3D**, **MotionAGFormer**, **MotionBERT**, **RTMW3D** (via H3WB/Cocktail14), **VideoPose3D**, and **`PoseMamba-L`** (`PoseMamba_train_h36m_L.yaml`, `subset_list: [H36M-SH]`) train on Human3.6M, their H36M-trained 3D checkpoints require dataset license clearance before SaaS weight redistribution. Specifically for `PoseMamba-L`, both the GitHub repo and Hugging Face model card tag **Apache-2.0**, so AthletiQ AI classifies it transparently as `requires_dataset_review` (active research/evaluation default) while keeping pure Apache-2.0 **MediaPipe Heavy** as an immediate one-flag commercial rollback.

### 2.4 3DPW (3D Poses in the Wild)
- **Scope:** 60 outdoor video sequences combining mobile camera RGB with body-worn IMUs to yield SMPL meshes and 3D joints.
- **Licensing Verdict:** **Max Planck Non-Commercial Research License.** Prohibited in commercial products.

### 2.5 Fit3D
- **Scope:** >3M images across 13 subjects performing 47 repetitive gym/fitness exercises (squats, deadlifts, lunges, curls, warmups) from 4 synchronized cameras with Vicon MoCap + SMPL-X / GHUM ground truth.
- **Relevance:** Technically the closest match to AthletiQ AI's squat/exercise biomechanics domain (includes repetition cycles and left-right asymmetries!).
- **Licensing Verdict:** **Non-Commercial Research License.** Cannot be used to train commercial models or redistributed in demos. Useful only as a research literature reference for exercise biomechanics patterns unless commercial licensing is negotiated with the dataset authors (IMAR).

### 2.6 FineGym (`FineGym99` / `FineGym288` / `FineGym-Skeleton`)
- **Scope:** Fine-grained hierarchical temporal action annotations on gymnastics videos (event → set → element/sub-action boundaries), plus community `FineGym-skeleton` 2D sequences.
- **Licensing Verdict:** Annotations carry **CC BY 4.0**. Underlying videos come from YouTube and remain subject to YouTube/copyright terms—so AthletiQ AI must **not** bundle or redistribute raw YouTube video clips in demo mode.
- **Relevance:** Valuable reference taxonomy for **hierarchical temporal phase segmentation** (e.g., preparation → execution → landing/recovery).

### 2.7 GymPose
- **Scope:** Artistic gymnastics frames annotated with temporal phase labels and 2D keypoints (25/26-keypoint ViTPose/RTMPose extensions).
- **Relevance:** Demonstrates phase-segmented sports pose annotation, though specific to gymnastics rather than squats, running, or cricket.
- **Licensing Verdict:** Community-hosted research resource; verify raw media permissions before any commercial training use.

### 2.8 SportsPose
- **Scope:** >176,000 3D human poses from 24 subjects performing 5 dynamic sports actions (soccer, tennis, volleyball, running/jumping drills) captured via multi-view high-speed markerless/MoCap setup.
- **Licensing Verdict:** **Custom Academic-Only License** (requires academic email request). Strictly prohibited from commercial deployment.

---

## 3. Commercial-Safe Benchmarking & Demo Data Strategy

To respect all dataset licenses while still executing genuine Phase 2 benchmarks and shipping a compelling Demo Mode:

1. **Zero Bulk Ingestion of Restricted Datasets:** We will not download Human3.6M, Fit3D, SportsPose, MPII, 3DPW, or AI Challenger into the workspace.
2. **Phase 2 Standardized Test Clips (`datasets/benchmark_clips/`):**
   - Generate and/or source **CC0 / Creative Commons / synthetic / self-recorded** sports video clips covering:
     - **Squat** (side + front-diagonal views, multiple repetitions)
     - **Running / Sprint** (side sagittal view)
     - **Cricket Batting** (front/side crease view)
   - Store verified metadata (source URL, license, resolution, FPS, camera angle, SHA-256) in a local `datasets/benchmark_clips/manifest.json` during Phase 2.
3. **Commercial 3D Path Forward:**
   - Option A (Immediate MVP): Use commercially cleared **MediaPipe Pose Landmarker (`pose_world_landmarks`, Apache-2.0)** strictly as an *uncalibrated root-relative 3D preview* alongside a rock-solid **2D biomechanics pipeline (`RTMPose-M pure COCO` + `RTMDet-nano COCO`)**, or ship 2D-first where 3D quality is insufficient.
   - Option B (Future Commercial 3D Upgrade): Train/fine-tune our Apache-2.0 temporal lifting architecture (e.g., MotionAGFormer-S) on **legally acquired commercial MoCap or synthetic 3D athletic datasets** (e.g., Unity/Blender-rendered athletic sequences or licensed commercial MoCap studios) in a future release.

