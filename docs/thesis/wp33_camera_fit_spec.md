# WP 3.3 — Cameras from robot silhouettes, 10 Dec 2026

Replaces WP 3.3 in `data_free_roadmap.md` §4. Reference plan: the proposal of 27 Oct 2026, Step 1 ("extrinsics can be estimated") and Step 2 (the render-and-compare initialiser needs calibrated cameras). Anything not verified by running it is marked **(check)**.

**Goal.** Fit the main camera (`d405_0_rgb`) and the side camera (`d405_1_rgb`) to the real robot masks from SAM 3. The fitted parameters are the pose (6), plus the intrinsics f, cx and cy, because the lab's intrinsics haven't arrived (O28). The fit is trusted only for a camera on which a synthetic test of the same kind passed first.

**Why this is allowed under the "don't estimate" rule.** The camera is measured from the data, not taken from a datasheet. Part A shows on synthetic data whether the data can give it precisely. A camera that fails Part A keeps its placeholder.

**Facts that shape the WP:**
- **The robot is a known object.** Its joint angles are known in every frame (joint backup), and WP 3.1 renders it with real UR5 meshes. Since O46, the gripper meshes are correct and a tape placeholder fills the finger gap.
- **The two cameras see different parts of the robot** (O42, WP 3.1 Step 0a):
  - on the main camera, SAM 3's robot mask holds most of the arm;
  - on the side camera, it misses the shoulder and upper arm and holds mainly the wrists and gripper.

  So the side camera may be poorly determined. Part A measures exactly that.
- **Not modelled:** the robot cable, the white wrist bracket, the light-blue caps, the tape's true shape. Real IoU therefore stays below 1 even with a perfect camera.
- **Camera and robot timing are unknown** (O40, V28). Using only frames where the arm moves slowly makes this negligible (≤ 20 mm/s × tens of ms ≈ 1 mm).
- **The laptop occludes the arm in some frames.** On the main camera the lid stands between camera and gripper. Using only frames where the robot's and the laptop's SAM 3 masks are apart avoids modelling the laptop here (its pose is WP 3.2's job).
- **Rendering costs about 4 ms per mask set** (WP 3.1 R1), so a few tens of thousands of renders per fit are affordable.

**Out of scope:**
- the wrist camera (no use before Step 9);
- lens distortion (assumed zero, a labelled assumption; R3 checks the residuals for a pattern);
- the laptop pose and lid angle (WP 3.2);
- fitting the time offset (report only, R4).

---

## Step 0 (before any test)

### 0a. Which links each camera sees (fixed here, before any fit)
On the WP 4.3 overlays and 5 mid-episode frames per camera from fitting-half episodes (local only; the side camera shows people), list per camera the robot links that SAM 3's mask covers **reliably**. These become each camera's `robot_links` for the whole WP. Excluded links are still rendered as occluders (WP 3.1 C8). Write the two lists into `progress.md` before Step 0b.

### 0b. Frames and their SAM 3 masks
1. **Candidates:**
   - from the fitting half (`configs/close_twin_split.json`): frames where the TCP speed (measured joints, FK, ±2 frames) is ≤ 20 mm/s, home rows excluded;
   - pick **120 per camera** by farthest-point sampling in joint space (fixed seed 0);
   - the same from the calibration half: **60 per camera**.
2. **SAM 3** on these frames with the frozen `configs/sam3_prompts.json`: robot and laptop prompts, the selection rules of WP 4.3 unchanged, and its runner and environment. This is a new run on new frames, not a change to WP 4.3.
3. **Keep** a frame for a camera only if:
   - its robot mask is found (at least one piece ≥ 0.3);
   - its robot and laptop masks are at least 10 px apart (no laptop found also counts as apart);
   - the robot mask doesn't touch the image border by more than 5 % of its boundary.
4. **Final sets per camera, in joint-space farthest-point order:**
   - the fit set: the first **40** kept fitting-half frames;
   - the held-out set: the first **20** kept calibration-half frames.

   Record the counts. If fewer than 20 fit or 10 held-out frames remain for a camera, report it and stop for that camera.
5. **Privacy:** frames, masks and overlays stay local. Only counts and numbers go into git.

---

## 1. Fit: `src/twin/camera_fit.py`

- **Parameters:**
  - the pose as a rotation vector and translation relative to an initial pose;
  - **intrinsics f (fx = fy), cx, cy**, with width and height fixed at 640×480;
  - with known intrinsics (the A1 mode, or the lab's values later), the pose only.
- **Loss:** 1 − mean IoU over the frames, between the rendered robot mask (the camera's `robot_links`, robot-only scene) and the observed mask. Coarse-to-fine is allowed (e.g. masks downsampled 4×, then full resolution). The final loss and every criterion are at full resolution.
- **Optimiser:** `scipy.optimize` (Nelder-Mead or Powell), if `import scipy` works in the main environment (it is in the `real` extra; check). If it doesn't, stop and ask. **Restarts:** 5 starts around the initial guess, keeping the best.
- **Initial guess:** the placeholder camera from `configs/twin_cameras.json`.
- **Output:** a `CameraFit` with the parameters, the loss, the per-frame IoUs and the 5 starts' results.
- **Workspace reprojection** (the measure of what matters for WP 3.2): a 3 × 3 × 3 grid of points spanning the laptop's working volume (the placeholder laptop's footprint ± 10 cm, from the table up to 30 cm), projected by two camera estimates (fitted vs true in Part A, fitted vs best fit in Part B) and compared in pixels. It depends only on the two cameras, not on the frames.

## 2. Part A: synthetic recovery (fixed now)

**Truth:** each camera's placeholder (the WP 3.1 values), used as the true camera. The joint configurations are those of the camera's real fit and held-out sets (Step 0b), and only the camera's `robot_links` are counted.

**Synthetic observed masks:** the true render, then per frame:
- the boundary eroded or dilated by a uniform random 0-2 px;
- with probability 0.1, one random counted link's pixels removed;
- seed fixed.

**Initial guesses:** 10 per camera, the truth perturbed by a uniform ±5 cm in position, ±5° about a random axis, ±10 % in f and ±20 px in cx and cy (seed fixed).

| # | Test (per camera) | Criterion |
|---|---|---|
| A1 | Known intrinsics, pose only, 10 inits | in every init: position error ≤ 3 mm, rotation error ≤ 0.1°; workspace reprojection (fitted vs true camera) median ≤ 0.5 px |
| A2 | Unknown intrinsics (f, cx, cy) and pose, 10 inits | in every init: workspace reprojection median ≤ 1.0 px and max ≤ 3.0 px; f within 1.5 %; cx and cy within 5 px; position ≤ 15 mm; rotation ≤ 0.3° |
| A3 | Held-out IoU | the held-out frames' mean IoU at the fitted camera is within 0.01 of their mean IoU at the true camera |

**Report only:**
- R1: A2's errors against the number of fit frames (5, 10, 20, 40) and with the noise doubled (0-4 px, 0.2 link drop);
- R2: the time per fit.

**Rule:** Part B runs **only for a camera that passed A1-A3**. A camera that fails keeps its placeholder; report it with its numbers and continue with the other camera.

## 3. Part B: the real fit (fixed now)

For each camera that passed Part A: fit f, cx, cy and the pose on the camera's real fit set, starting from the placeholder, with the 5 restarts.

| # | Test (per camera) | Criterion |
|---|---|---|
| B1 | Held-out IoU | median IoU on the held-out set ≥ 0.85, and (fit-set median − held-out median) ≤ 0.03 |
| B2 | Stability | 10 fits from inits perturbed as in Part A: workspace reprojection between any fit and the best one, median ≤ 1.0 px |
| B3 | Plausibility | f between 300 and 1,200 px; cx and cy within 60 px of the image centre; the camera on the side of the robot that the real view implies (main in front of the laptop, side to the side). Bounds wide on purpose: they only catch a wrong local minimum |

**If B1-B3 pass:** write the fitted values into `configs/twin_cameras.json`. Each value's source becomes "WP 3.3 fit, <date>, <n> frames", with B2's spread as its uncertainty, and O28 updated. **If any fails:** the placeholder stays; report with the numbers.

**Report only:**
- R3: the IoU per frame against the image position of the robot mask's centroid (a pattern at the edges would suggest lens distortion);
- R4, the time offset (O40): the B1 IoU with the joints shifted by −2, −1, +1, +2 frames, at the fitted camera, with no refit;
- R5, overlays (local only): rendered robot outline on 5 held-out frames per camera. One main-camera overlay with no person visible, checked by eye, is saved locally for the midterm;
- R6: the fitted values next to the placeholders.

## 4. Deliberate breaks (at least 8, each caught, then reverted)
- excluded links counted in the loss → an A-test with excluded links;
- cx and cy swapped in the parameter vector → A2;
- calibration-half frames used in the fit set → a split test;
- held-out set equal to the fit set → a test;
- the workspace reprojection computed with the same camera on both sides → a test that a known 1° error gives > 0 px;
- the synthetic noise not applied → a test that noisy masks differ from clean ones by the expected amount;
- the Step 0b selection ignoring the laptop-separation rule → a test on a synthetic overlap;
- an optimiser that returns its start → A1;
- a control (an equivalent rewrite) is **not** caught.

Unit tests also cover: noise-free synthetic data from the true start returns the truth (workspace reprojection ≤ 0.05 px); the parameter vector round-trips.

## 5. Definition of done (CLAUDE.md), plus
- `progress.md`:
  - the Step 0 lists and counts;
  - A1-A3 per camera with numbers;
  - B1-B3 per camera with numbers;
  - R1-R6;
  - the breaks table;
  - the tests first, shown failing.
- `open_items_and_deviations.md`:
  - O28 (what is fitted, from which frames, with what spread);
  - O40 (R4);
  - O42 (the final link lists);
  - a new item for the zero-distortion assumption;
  - a deviation if a camera stays a placeholder.
- Book chapter 04: a short section on the camera fit, text only (no real frame).
- Code docs; `mkdocs build --strict`; `tests/test_docs.py`.
- The roadmap's WP 3.3 becomes a one-line pointer to this spec.
- "Exact next step" updated for after my push.

---

## Prompt for Claude Code

> Read `CLAUDE.md`, `docs/thesis/progress.md` (the WP 3.1, WP 4.3 and O46 entries), O28, O40, O42 and O46 in `docs/thesis/open_items_and_deviations.md`, `src/twin/cameras.py`, `src/twin/render.py`, `src/twin/masks.py`, `configs/twin_cameras.json`, `configs/sam3_prompts.json` and the new spec `docs/thesis/wp33_camera_fit_spec.md`. I copied it in. It replaces WP 3.3 in `data_free_roadmap.md` §4, so turn that section into a one-line pointer to the spec. Implement only WP 3.3.
>
> 1. **Step 0a:** the link lists per camera, written into `progress.md` before Step 0b. Privacy: the side camera shows people, so frames and overlays stay local.
> 2. **Step 0b:** select the frames and run SAM 3 on them with the frozen config, the WP 4.3 runner and its environment. This is a new run on new frames; nothing in the config changes. Report the counts.
> 3. **Tests first, shown failing:** the fit module, then Part A for both cameras. Run Part B only for a camera that passed Part A. Then:
>    - R1-R6;
>    - the deliberate breaks;
>    - the twin test subset and the docs checks (paste the outputs);
>    - the docs;
>    - one commit.
>
>    Do not push.
>
> Criteria are fixed: a failure is reported with its numbers, and for that camera you stop. Flag any rerun before running it. If `scipy` isn't importable in the main environment, stop and ask. Mark anything unverified "(check)". If the spec is wrong or ambiguous, stop and ask.
