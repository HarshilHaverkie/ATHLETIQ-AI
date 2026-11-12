# AthletiQ AI — Biomechanics & Movement Analysis Methodology (Phase 1)

**Product:** AthletiQ AI (*Haverkie AI*)  
**Principle:** Every measurement, phase label, and technique observation must be deterministically computed in Python from traced pose landmarks and frame timestamps. Never fabricate real-world physical units (cm, m, m/s) from uncalibrated monocular video, and never delegate biomechanical calculations or rule judgements to an LLM.

---

## 1. Coordinate System Taxonomy & Integrity Rules

AthletiQ AI strictly tags every measurement and visualization with one of four coordinate tiers:

| Coordinate Tier | Source | Units | Valid Uses | Prohibited Uses |
|---|---|---|---|---|
| **1. `image_pixel` / `image_normalized`** | 2D Pose Estimator (`RTMPose`, `MediaPipe`, etc.) | Pixels or `[0, 1]` | 2D overlay rendering, in-plane 2D joint angles (when camera axis is near-orthogonal to movement plane), relative timing, L/R symmetry comparisons | True metric distances (meters/cm), true out-of-plane 3D rotation |
| **2. `root_relative_3d_m`** | Monocular 3D Estimator (`MediaPipe world`, `MotionAGFormer`, etc.) | Hip/pelvis-centered relative units | Interactive 3D skeleton viewer, qualitative 3D posture inspection, relative segment orientation | Claiming ground-truth world depth or calibrated physical step length / bar displacement |
| **3. `camera_relative_3d_estimate`** | Direct monocular 3D projection | Uncalibrated camera-relative scale | Same as Tier 2 with explicit uncertainty disclaimer | Physical speed (km/h, m/s) without known calibration reference |
| **4. `calibrated_world`** | Multi-camera / known planar calibration object *(future)* | Verified meters (m) | True metric kinematics & linear velocity | Never claimed unless explicit calibration metadata exists (`is_calibrated_world = true`) |

---

## 2. Joint Angle Calculations & Confidence Gating

### 2.1 Vector Geometry Formula

For three ordered landmarks $A$, $B$ (vertex joint), and $C$ in either 2D $(x, y)$ or root-relative 3D $(x, y, z)$:

$$\vec{u} = A - B, \qquad \vec{v} = C - B$$

$$\theta_B = \arccos\left( \operatorname{clip}\left(\frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \, \|\vec{v}\|_2},\; -1.0,\; 1.0\right) \right) \times \frac{180}{\pi}$$

For **segment inclination** relative to vertical (e.g., trunk inclination from hip midpoint $H_{\text{mid}}$ to shoulder midpoint $S_{\text{mid}}$):

$$\vec{s} = S_{\text{mid}} - H_{\text{mid}}, \qquad \vec{g}_{\text{up}} = (0, -1)\text{ in image coords (where }y\text{ points downward)}$$

### 2.2 Confidence & Degenerate-Vector Gating

An angle at frame $t$ is **marked invalid (`null` / `NaN`)** and **excluded** from min/max/ROM/velocity summaries whenever:
1. Any constituent landmark ($A$, $B$, or $C$) has `score < min_landmark_confidence` (default `0.35`, sport-configurable), OR `visibility < min_visibility` when visibility is provided.
2. Either segment vector has near-zero length ($\|\vec{u}\|_2 < \varepsilon$ or $\|\vec{v}\|_2 < \varepsilon$, where $\varepsilon$ scales with bounding-box height, preventing perspective foreshortening blow-up).
3. If fewer than `min_valid_frame_pct` (default `70%`) of active movement frames pass gating, the summary metric is flagged with `confidence_level = "low"` and a `data_quality` observation is generated rather than hiding missing landmarks.

### 2.3 Angular Velocity

Computed only when video timestamps are monotonic and frame-rate metadata is reliable (and not overly VFR-corrupted):

$$\omega(t_i) = \frac{\theta(t_{i+1}) - \theta(t_{i-1})}{t_{i+1} - t_{i-1}} \quad (\text{deg/s})$$

Computed on **temporally filtered** valid angle spans (never differentiated across `NaN` gaps).

---

## 3. Temporal Smoothing Strategy

Raw frame-by-frame pose predictions exhibit high-frequency landmark jitter (~1–4 px), which amplifies severely under finite-difference differentiation (angular velocity) and causes false repetition peaks.

| Filter | Mechanism | Strengths | Risks | AthletiQ Role |
|---|---|---|---|---|
| **One Euro Filter** | Adaptive low-pass filter whose cutoff frequency scales with signal speed | Smooths slow/static stances while preserving sharp high-speed transients (foot strike, jump take-off, cricket downswing) | Needs tuned `min_cutoff` & `beta` per FPS | **Default production filter** |
| **Kalman Filter (CV/CA)** | State-space position + velocity tracker | Handles short 1–3 frame occlusions smoothly via prediction step | Slight phase lag during abrupt impact reversals | **Selectable option** (occlusion-heavy scenes) |
| **Savitzky-Golay** | Local polynomial fit over odd window $W$ | Zero phase shift for offline angle curves & peak extrema | Edge artifacts; requires uniform sampling & gap interpolation | **Offline curve analytics option** |
| **Exponential Moving Average (EMA)** | Fixed $\alpha$ recursive filter | Zero overhead | Heavy lag on fast motion; attenuates peak flexion | Baseline comparison only |

**Rule:** Always store **both raw and smoothed** landmark series (`raw_landmarks` and `smoothed_landmarks`) so engineers and coaches can verify that smoothing has not erased genuine peak kinematics.

---

## 4. Activity-Specific Biomechanics Configurations

Each activity defines its own camera-angle requirements, required landmarks, phase state machine, metrics, and reviewable rule sets.

### 4.1 Squat Analysis *(MVP Priority 1)*
- **Recommended Camera Angles:** `side` (sagittal: best for knee/hip flexion, ankle dorsiflexion, trunk lean), `front` (frontal: best for bilateral symmetry / knee valgus proxy), `diagonal` (45° compromise). Warn if `unknown` or `rear`.
- **Required Landmarks:** Left/Right Hips, Knees, Ankles, Shoulders (plus Heel/Foot Index when available).
- **Movement Phases (State Machine per Rep):**
  1. `standing` (knee angle $\ge 165^\circ$, vertical hip velocity near 0)
  2. `descent` (knee flexion increasing / hip $y$ descending past hysteresis threshold)
  3. `bottom` (local minimum of knee angle / lowest hip position window)
  4. `ascent` (knee extending, hip $y$ rising)
  5. `return_to_standing` (cycle completes when returning above standing threshold — **1 rep counted only after full cycle**, preventing half-rep or jitter double-counting)
- **Measurements:** Rep count, min/max/ROM hip & knee & ankle angles, trunk inclination at bottom, descent/ascent duration & tempo ratio, L/R knee flexion symmetry diff (deg), inter-rep depth consistency (SD & CV across reps).
- **Traceable Rules (Examples):**
  - *Depth relative to configured reference:* e.g., sagittal hip crease vs knee line or knee angle threshold (e.g., `< 95°` parallel proxy) — tagged with exact bottom frame & measured angle.
  - *Trunk inclination delta:* peak trunk angle change from standing to bottom.
  - *Bilateral symmetry difference:* $|\theta_{\text{L,knee}} - \theta_{\text{R,knee}}|$ at bottom / peak ROM (observation only — **never a medical diagnosis**).

### 4.2 Running / Sprint Analysis *(MVP Priority 2)*
- **Recommended Camera Angles:** `side` (sagittal kinematics), `rear` / `front` (frontal alignment).
- **Required Landmarks:** Hips, Knees, Ankles, Shoulders, Elbows, Wrists (Heel/Toe when available).
- **Movement Phases (Per Stride Cycle):** `foot_strike` (estimated via ankle vertical velocity zero-crossing + forward extension peak), `stance`, `push_off` (max knee/hip extension behind hip vertical line), `swing`.
- **Measurements:** Estimated step timing, **Estimated Cadence** (steps/min — only reported when $\text{FPS} \ge 24$ and $\ge 4$ steps detected, explicitly tagged `is_estimate=true`), hip/knee ROM, trunk inclination, arm swing symmetry, stride-to-stride consistency.
- **Explicit Limitation Rule:** **Never claim millisecond-accurate ground-contact time from standard 24–30 FPS video** (frame quantization at 30 FPS is $\pm 33.3\text{ ms}$!). Warn clearly when FPS $< 60$.

### 4.3 Cricket Batting Analysis *(MVP Priority 3)*
- **Recommended Camera Angles:** `front` (bowler's-end view: head stability, alignment, front-foot stride direction) or `side` (crease view: backlift, weight transfer, downswing, contact alignment).
- **Movement Phases:** `initial_stance` → `trigger_movement` → `backlift` (hands/wrists rising above waist/shoulder plane) → `forward_or_backward_movement` → `bat_downswing` → `contact_zone` → `follow_through`.
- **Measurements:** Head horizontal/vertical stability relative to stance baseline, shoulder & hip alignment proxies, front/back elbow angle traces, front-foot/back-foot displacement relative to stance width, phase durations.
- **Isolated Optional Bat Tracking (`cv/equipment/`):**
  - Separated from human pose estimation! Evaluated separately via object detection/tracking/segmentation.
  - **Strict Honesty Rule:** If the bat is occluded, blurred, or unconfigured, render full body biomechanics and omit bat trajectory rather than fabricating bat angles from wrist positions.

### 4.4 Badminton Overhead Stroke Analysis *(Follow-on)*
- **Phases:** `ready_position` → `preparation_rotation` → `racket_arm_extension` → `contact_window` → `follow_through` → `recovery`.
- **Measurements:** Shoulder elevation/rotation proxy, hitting-arm elbow extension at peak reach, wrist velocity & trajectory (benefiting from whole-body/hand landmarks where confidence permits), trunk rotation proxy, split-step / foot placement timing.

### 4.5 Jump and Landing Analysis *(Follow-on)*
- **Phases:** `preparation` (countermovement) → `take_off` (extension peak / ankle lift) → `flight` → `landing` (initial foot contact to peak knee flexion) → `recovery`.
- **Measurements:** Peak knee/hip flexion during countermovement & landing, trunk inclination at landing, bilateral knee/hip landing symmetry diff, flight duration (frame-rate dependent estimate).
- **Clinical Guardrail:** **Never label visual landing valgus/asymmetry as an injury-risk prediction or clinical diagnosis.** Present strictly as measurable kinematic differences for coach review.

---

## 5. Movement Reference & Technique Comparison

When comparing an athlete's session $A$ against a reference session or reference movement $B$:
1. **Temporal Alignment via Dynamic Time Warping (DTW):**
   - Extract normalized multivariate joint-angle trajectories (e.g., `[left_knee, right_knee, left_hip, right_hip, trunk_inclination]`) over comparable repetition or phase windows.
   - Standardize or range-normalize features (`0..1` or degrees scaled by configurable weights) and align via constrained DTW (Sakoe-Chiba band to prevent pathological warping).
   - Output frame-to-frame warping path `(frame_A, frame_B)` so the side-by-side Comparison UI synchronizes both skeletons at matched *biomechanical phase*, not raw elapsed seconds.
2. **Movement Similarity Score (Optional Summary):**
   - Computed from the DTW-aligned mean absolute angular difference mapped monotonically to `0–100`, with explicit documentation of:
     - Features included & weights
     - Missing-landmark handling (masking invalid pairs; lowering comparison confidence if $>20\%$ masked)
     - Camera-angle mismatch warning (refuse/warn when comparing `side` vs `front`)
   - **Labeling Rule:** Always labeled **"Movement Similarity Score (Experimental DTW Metric)"** — never presented as an objective athletic ability score.

---

## 6. AI Performance Explanation Layer (`google-genai`)

- **Role:** Optional narrative assistant consuming a frozen JSON snapshot (`input_snapshot_json`) of verified measurements, valid frame percentages, camera angle, and rule observations.
- **Prompt & Output Guardrails:**
  1. Cite exact numbers and frame/timestamp ranges from the snapshot.
  2. Explicitly state any low-confidence joints, missing landmarks, or camera-view limitations.
  3. Distinguish **observed measurements** ("measured 6° L/R peak knee flexion difference") from **coaching review suggestions** ("review frames 84–96").
  4. Prohibited: fabricating numbers, diagnosing medical conditions/injuries, or promising performance gains.
  5. **Fallback:** If `GEMINI_API_KEY` is unset or the API fails, every quantitative metric, chart, rule observation, and PDF report still renders completely.

