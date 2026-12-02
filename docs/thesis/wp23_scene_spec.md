# WP 2.3 — Real laptop scene (milestone T3), revised 2 Dec 2026

Replaces the 25 Nov version of WP 2.3 in `data_free_roadmap.md` §3, which was written before the data arrived. Reference plan: the proposal of 27 Oct 2026 (Step 1 general twin, Step 3 rest check, Step 6.2 A_feas, Step 1 ψ). Anything not verified by running it is marked **(check)**.

**What changed since 25 Nov, and why:**
- the gripper is closed in every demo (O27), so only `mode="fixed_closed"` is built now;
- the laptop is a T430 with a rear battery (O2), so its dimensions come from PSREF, not a 13-15" guess;
- WP 6.3 gives the closed-lid TCP point and the descent direction, which set the default placement;
- the fingers slide on the lid (O32), so finger-lid friction must be a real parameter of ψ;
- the hinge stays a placeholder until WP 3.3 (O31);
- the 1 Dec method rules: look at real episodes first, fix the criteria before the first run, report a failed criterion, timebox side measurements.

**Out of scope:** cameras and masks (WP 3.1); the controller model, lag and gains (WP 3.4/6.2); `mode="parallel"`; any fit of ψ (Step 5.1); hinge estimation (WP 3.3).

---

## Step 0 (before any test or model code)

### 0a. Fix `geometry.json` yaw statistics (own small commit, before WP 2.3's)

`twin.lid_descent._stats` averages `descent_yaw_deg` linearly, so values near ±180° give a meaningless mean (137°) and std (82°).
- Test first: yaws `[179, -179, 177, -177]` must give a circular mean of 180° (±0.01°) and a circular std of about 2°. The linear code gives a mean of 0°; show the test failing.
- Then use the circular mean `atan2(mean sin, mean cos)` and the circular std `sqrt(-2 ln R)`, where R is the mean resultant length (new notation: the length of the average of the unit vectors; R = 1 when all directions agree).
- Recompute `geometry.json` from `episodes.csv` without re-running the WP 6.3 detection. The values must match the circular ones already in `progress.md` (159°, std 15°).
- Commit message starts with `WP 6.3 fix:`.

### 0b. Look at three real episodes, then stop and report

Use fitting-half episodes **4, 14, 24** (`configs/close_twin_split.json`). Look at the main (`d405_0`), side (`d405_1`) and wrist (`d435`) cameras at four moments:
- frame 1;
- the WP 6.3 descent start;
- first finger-lid contact, judged by eye;
- the closed lid.

Save the frames under `outputs/wp23/step0/` (gitignored). Answer each question in `progress.md` with the frames as evidence.

| Q | Question | Sets |
|---|---|---|
| Q1 | Does the laptop's front (keyboard edge) face the robot, with the hinge on the far side? | placement rule |
| Q2 | Lid angle at frame 1, from the side camera, by eye (±10°)? | `lid_angle0` default |
| Q3 | Finger closing direction relative to the hinge line (across or along it)? | `gripper_yaw` about the tool axis |
| Q4 | Which part touches the lid: fingertip ends, pad faces, the tape, the outer finger faces? | collision geoms |
| Q5 | Does the battery visibly raise the rear (base tilt)? | battery capsule size, tilt β |
| Q6 | Anything that contradicts this spec (the laptop taped or on a mat, the base sliding, a second contact)? | stop |

**Hypothesis H1, to check with Q1-Q2.** It comes from the WP 6.3 numbers and the T430 depth (all 36 episodes; recompute on the fitting half):
- The descent starts in the air at TCP (−366, −92, 238) mm. It ends with the lid closed at (−400, −82, 31) mm, near the middle of the closed lid.
- The horizontal motion is small: about 34 mm, toward more negative x, at 10° from vertical. So the fingers move toward the hinge while they slide from the top edge to the middle.
- That only works if the lid starts less than 90° open and leans toward the robot. A lid open more than 90° would need about 190 mm of horizontal travel to close.
- With the end point at half the lid depth L ≈ 0.232 m and the contact about 8 mm further toward the robot than the start, the top edge sits about 0.14-0.15 m in front of the hinge. Then

$$\cos\theta_0 \approx \frac{0.145}{0.232} \;\Rightarrow\; \theta_0 \approx 50^\circ,\qquad z_{\text{edge}} \approx h_{\text{hinge}} + L\sin\theta_0 \approx 0.025 + 0.18 \approx 0.20\ \text{m}.$$

  Here θ₀ is the lid angle at the start (0 = closed) and h_hinge the hinge height.
- This matches the contact at about 190 mm seen by eye in episode 4.
- H1 therefore says: the front faces the robot; the laptop's forward axis (hinge → front) points at about 159° − 180° = −21° in B; the lid starts at 45-55°.

**Step 0 answers are qualitative** (which way the laptop faces, what touches the lid). No number read by eye is reported as a measurement. Defaults set from them stay labelled `placeholder`, and the per-episode laptop pose and lid angle come later from the initialiser (WP 3.2) on calibrated cameras.

**Outcome (2 Dec):** H1's start angle was compatible, its orientation was **reversed**. The hinge is on the robot's side, the front faces the main camera, and the fingers move 18-42 mm away from the robot after contact, ending at about 0.8-0.86 L from the hinge. Placement decisions: see §1.

**Stop after 0b.** Send me the answers and the frames, and wait for "go" before writing tests. If H1 is wrong, the placement rule below changes.

---

## 1. Configuration with provenance

New file `configs/twin_laptop_scene.json`, loaded into `LaptopGeometry`, `PhysicsParams` and `GripperModel`:
- Every number has `value`, `unit`, `source` and `item`.
  - `source` is one of `PSREF`, `WP6.3-fit`, `Menagerie`, `step0-eye`, `placeholder`.
  - `item` is the open item it waits on (O2, O27, O31, O32).
- Nothing numeric in the generated XML is written by hand.
- Swapping this file is the only change needed when the lab answers, or when the planned twin-fidelity ablation (placeholder scene vs refined scene) needs the refined one.
- **Any default taken from data uses the fitting half only.**

Default values (placeholders unless the source says otherwise):

| Group | Parameter | Default | Source |
|---|---|---|---|
| Laptop | footprint width × depth | 0.3405 × 0.232 m | PSREF T430 |
| | closed thickness | 0.0299 m, split base 0.0219 + lid 0.008 | PSREF total; split placeholder (O2) |
| | lid depth; hinge setback from the rear edge | 0.222 m; 0.010 m | placeholder (O31) |
| | hinge height | top face of the base | placeholder (O31) |
| | battery | capsule along the rear bottom edge; radius 0.012 m, raising the rear (tilt β about 2°) | placeholder; Q5 |
| | lid angle at start θ₀ | 45° (Step 0: 35-55° by eye; contact heights 35-47°) | placeholder (decided 2 Dec) |
| | lid joint range | [0, π] rad; the lower limit is "closed" | placeholder (ThinkPads open to about 180° (check)) |
| Placement | laptop pose in B | **revised after Step 0 (2 Dec): the hinge is on the robot's side (H1's orientation was wrong).** Forward axis (hinge → front) = fit-half circular-mean descent yaw, 160.3°. The closed-lid TCP point (−0.394, −0.083 m) lies on the lid's centre line at f · L from the hinge, with f = cos θ₀ + s/L ≈ 0.86 (s = 33 mm, the fit-half horizontal shift), so that the scripted path meets the top edge at the start | placeholder derived from WP6.3-fit + Step 0 |
| | table top | z = 0 in B | assumption (O2) |
| Masses | lid; base | 0.5 kg; 2.0 kg (T430 with 9-cell about 2.5 kg (check)) | placeholder |
| Gripper | model | Robotiq 2F-85 from Menagerie, baked closed (§2.2) | Menagerie (O27) |
| | closed position | measured 228-230/255 → driver angle 0.8 · 229/255 ≈ 0.72 rad (Menagerie's actuator map (check)) | data + Menagerie |
| | tip offset | lowest fingertip point at the TCP (0.18 m), offset 0 | WP 6.3 closed-lid check |
| | yaw about the tool axis | from Q3 | step0-eye |
| | tape | ignored: the fingers are taped shut (Mattia, 2 Dec), so the tape's thickness is not modelled; recorded as a simplification | decision |

---

## 2. Model: `LaptopScene.mjcf_xml()`

### 2.1 Bodies, joints, contact
- **Table:** a static box with its top at z = 0 in B.
- **Laptop base:** free joint; a box plus the battery **capsule**, not a cylinder, since MuJoCo's capsule-box contact is more robust than cylinder contact (check).
- **Lid:** a hinge about the hinge line, with `frictionloss`, `damping`, `armature` and `range`.
  - Exclude lid-base contact; "closed" is the joint's lower limit, so the two bodies never fight.
- **Robot:** from `ur5_mjcf_xml()`, plus position actuators on the six joints and `gravcomp="1"` on the arm bodies (check the attribute in the installed MuJoCo).
  - The arm links stay visual-only. The gripper base, mount and finger pads collide with the lid, base and table.
- **Options, chosen and recorded in the config:** `timestep = 1/480`, 16 substeps per 30 Hz frame, `integrator="implicitfast"`, `cone="elliptic"`, `impratio`, and contact `solref` with time constant ≥ 2 × timestep.
  - Record the friction-combination rule of the installed MuJoCo version (guide §4 pitfall).

### 2.2 Gripper, `mode="fixed_closed"`
- New `scripts/make_twin_gripper_mjcf.py`, like `make_twin_ur5_mjcf.py`. It loads Menagerie's `2f85.xml` alone, sets the actuator to the closed position and simulates to rest.
- It writes the rest poses of all linkage bodies relative to `base_mount` into a small generated asset (`src/twin/assets/robotiq_2f85_closed.xml` plus the Menagerie meshes and `LICENSE`, BSD-2).
- The scene attaches that asset as **one rigid body with no joints**: no linkage dynamics and no equality constraints in the scene.
- Mount offset: Menagerie's pinch point sits 0.156 m from the mount face. The flange-to-mount offset is chosen so that the lowest fingertip point lands at TCP + tip offset. Record the value it implies (expected about 20 mm; adapter (check)).
- Collision: Menagerie's pad boxes, thickened by the tape, plus a box for the gripper body. Visual: the meshes.
- **Commanded opening.** The real fingers are taped shut (Mattia, 2 Dec), so a commanded opening has no physical effect, and the twin keeps the fingers closed, which is correct physics. When a commanded gripper value leaves the closed band [closed − δ, 1] (δ from the demos' commanded and measured values), set the per-frame flag `gripper_commanded_open` and log it; no abstention. Ctrl-World receives the same command and may imagine the fingers opening, so a disagreement there is a genuine discrepancy. Whether the tape stays on during E4: (check) with the lab.
- `mode="parallel"` raises `NotImplementedError` with a pointer to O27.

### 2.3 Servo: a near-ideal tracker
- The real controller (lag about 6 frames, gains) is modelled in WP 3.4/6.2 as a separate stage *before* the scene. The scene's own servo must therefore add no dynamics of its own.
- Use stiff position servos (kp and kv chosen for criterion A7, recorded as numerical settings, not part of ψ). If A7 cannot be met, report it and ask; do not switch to writing qpos directly without asking.
- Targets: first-order hold. Over the 16 substeps of frame t, interpolate linearly from the target of frame t−1, the previous chunk's last target for the first frame, to the target of frame t. The state is recorded at the end of the frame.

---

## 3. Simulation API (as in the `scene.py` docstring, plus fields)

- `reset(state)`: place the laptop 1 mm above the table at `laptop_xy`, `laptop_yaw` and `lid_angle`, with the arm at `q`. Settle for 0.5 s with the arm held. The settled state is the episode start.
- `step_chunk(q_targets (H,6), gripper (H,))`: returns a `ChunkRollout` with the existing fields, plus:
  - `base_pose (H,3)`: x, y, yaw;
  - `finger_table_contact (H,)`;
  - `gripper_commanded_open (H,)`;
  - `wall_time_s`.
- `get_state()`: a `SceneState`; lid angle 0 = closed.
- `PhysicsParams.controller_lag_frames` is not used by the scene. Leave it, with a docstring pointing to WP 3.4/6.2 and the 0-10 frame range (removed there).

---

## 4. `ParamPrior` and the hold condition

**Hold condition (new form; the current docstring's `m g l sin θ` uses another angle convention).**
- θ is the lid angle (0 = closed), β the base tilt (rear raised), l_c the hinge-to-COM distance and m the lid mass.
- The lid's angle above the horizontal is θ − β, so the gravity torque about the hinge is

$$\tau_g(\theta) = m\,g\,l_c\,\lvert\cos(\theta-\beta)\rvert .$$

- The lid holds at every angle in the working range [θ_hold,min, θ₀] iff

$$\texttt{frictionloss} \;\ge\; \max_{\theta\in[\theta_{\text{hold,min}},\,\theta_0]} \tau_g(\theta).$$

- θ_hold,min is a new placeholder, 15° (check). Real lids often fall shut in the last few degrees. This sets what the twin says when a policy stops mid-push, so it is listed as an open item, not hidden.

**Default ψ must pass the condition.**
- The current default fails it: 0.3 N·m against about 0.41 N·m near closed for 0.4 kg and l_c = 0.105 m.
- New default: frictionloss = 1.5 × the requirement computed from the default geometry; record the number.

**Prior** (ranges are placeholders, guide §4; all recorded in the config):

| Parameter | Prior |
|---|---|
| hinge frictionloss | log-uniform [1 ×, 5 ×] the hold requirement of the drawn geometry and mass |
| hinge damping | log-uniform [0.01, 1] N·m·s/rad |
| lid mass | ±30 % uniform |
| lid COM fraction | uniform [0.4, 0.6] |
| base mass | log-uniform [1.5, 3] kg |
| μ finger-lid (tape, O32) | uniform [0.2, 1.0] |
| μ base-table (rubber feet on wood) | uniform [0.3, 0.9] |
| solref, solimp | fixed (numerical) |

- `ParamPrior.sample(rng)` draws, applies the analytic hold test and rejects failures. It reports the rejection rate.

**Possible MuJoCo issue (check first).** Dry friction in MuJoCo is a soft constraint, so a lid under constant gravity torque may *creep* slowly even below the friction limit, and fail A2 at 1e-6 m.
- Measure the creep before building on it.
- Allowed remedies, all numerical settings recorded in the config: `noslip_iterations` (check whether it acts on joint `frictionloss` in the installed version), joint `solreffriction` / `solimpfriction`.
- If none reaches A2, report the creep you achieved and ask. Do not loosen A2.

---

## 5. Table collision in `probe_feasible` (Step 6.2, third condition of A_feas)

- Replace `_no_scene_yet`: when `scene` is given, run the joint path through `mj_kinematics` and the collision step only (no dynamics).
- Report `TABLE_COLLISION` if any gripper or wrist geom penetrates the table.
- Lid and base contacts are not infeasibility: touching the laptop is the task.
- Add `TABLE_COLLISION` to the reason codes and the docs.

---

## 6. Scripts

- `scripts/twin_scripted_close.py`: an operator-like synthetic close built from the fit-half WP 6.3 medians. It starts 238 mm above the table over the top-edge point, follows a straight line at 10° from vertical in the descent direction to the closed-lid point at `z_lowest`, takes 3.5 s, and goes through IK to joint targets.
  - Renders PNG frames from two hand-placed MJCF cameras, `overview` and `side_approx`, with WP 1.1's renderer (`MUJOCO_GL=egl` on the lab PC). No video file: `imageio` would be a new dependency.
- `scripts/twin_replay_demos.py`, report only:
  - drives the scene with the **measured** joints (joint backup) of episodes 4, 14 and 24, home rows excluded (`home_target_mask`);
  - places the laptop per episode, from that episode's own closed-lid TCP point and descent yaw (`episodes.csv`).
  - Measured joints isolate the scene from the controller model, which is not built yet.

---

## 7. Acceptance criteria (fixed now, before the first run)

Pass criteria. Default ψ unless stated; "prior draws" are post-rejection draws with a fixed seed.

| # | Test | Criterion |
|---|---|---|
| A1 | Scripted close | final lid angle ≤ 2°; base translation ≤ 5 mm and yaw ≤ 2°; max penetration ≤ 2 mm; the lid moves ≤ 0.1° before the first finger-lid contact (causality) |
| A2 | Null action from the reset state (arm above the lid, not touching) for 5 s | every body moves ≤ 1e-6 m (the lid measured at its top edge); default ψ and 20 prior draws |
| A3 | Determinism | two runs give bitwise-equal qpos and qvel at every frame, in the same process and in a fresh process |
| A4 | Stability, 200 prior draws, scripted close | no NaN or Inf; max penetration ≤ 2 mm; lid speed ≤ 10 rad/s; base speed ≤ 1 m/s. The share that closes the lid is report only |
| A5 | Timestep halving (1/960 s, 32 substeps), default ψ + 10 draws | final lid angle differs by ≤ 0.5°, **and** the lid angle at matched 30 Hz frames by ≤ 1° (added: the final angle alone sits at the joint limit, so it is a weak test) |
| A6 | Hold test vs simulation | draws with frictionloss ≥ 1.2 × requirement pass A2; draws with ≤ 0.8 × move by > 1° within 2 s; the band between is report only |
| A7 | Servo tracking on real measured joints, episodes 4, 14, 24, frames before the descent start, no laptop contact | TCP error vs FK(targets): median ≤ 0.5 mm, max ≤ 2 mm |
| A8 | Gripper bake | baked poses equal Menagerie's at rest to ≤ 0.1 mm; lowest fingertip at TCP + tip offset to ≤ 0.1 mm |
| A9 | Table collision | a path 1 cm below the table top → `TABLE_COLLISION`; 1 cm above → feasible; a path touching only the lid → feasible |
| A10 | Commanded opening | a commanded value below the closed band sets `gripper_commanded_open` on exactly those frames, and the finger geometry is unchanged (bitwise-equal rollout to the same chunk commanded closed) |

**Report only (no criterion):**
- R1, replays of episodes 4, 14 and 24: final lid angle; frame of the first finger-lid contact against the WP 6.3 side-camera onset; TCP height at closure against `z_lowest`; base displacement; max penetration; PNG frames.
  - A lid that does not close here is a finding about the placeholder hinge (O31), not a WP failure.
- R2: prior rejection rate.
- R3: wall time per 32-frame chunk on the lab PC CPU, since Θ needs K·M runs per chunk.

**Deliberate-break checks** (at least 8; each must be caught by a test, then reverted; run without bytecode as in WP 6.3):
- no gravcomp → A7;
- frictionloss at 0.5 × requirement → A2/A6;
- hinge axis sign flipped → A1;
- lid-base exclude removed → A1 or A4;
- tip offset +1 cm → A8;
- servo targets not interpolated (zero-order hold) → A7 or A5;
- table-collision filter that counts the lid → A9;
- gripper flag off by one frame → A10;
- a commanded opening that changes the finger pose → A10;
- a control (a change with the same behaviour) is **not** caught.

---

## 8. Definition of done (CLAUDE.md), plus

- `progress.md`: Step 0 answers and frames; the numerical settings chosen (kp, kv, noslip, solref); A1-A10 results; R1-R3.
- `open_items_and_deviations.md`:
  - update O2, O27, O31, O32;
  - new items: θ_hold,min; gripper yaw and mount offset; finger tape thickness;
  - new deviations: gripper baked closed from Menagerie; the scene servo is near-ideal and the controller is a separate stage; A5 strengthened.
- Book chapter 04 (twin) and chapter 06 (decisions); `docs/code/` pages; `make_code_deps.py`; `mkdocs build --strict`; `tests/test_docs.py`.

---

## Prompt for Claude Code

> Read `CLAUDE.md`, `docs/thesis/progress.md`, `docs/thesis/twin_detailed_guide.md` §4 and the new spec `docs/thesis/wp23_scene_spec.md` (I copied it in; it replaces WP 2.3 in `data_free_roadmap.md` §3: replace that section with a one-line pointer to the spec). Implement only WP 2.3.
>
> 1. Step 0a first: the `geometry.json` yaw fix, test shown failing, then its own commit (`WP 6.3 fix: ...`).
> 2. Step 0b: look at episodes 4, 14, 24 as the spec says, answer Q1-Q6 in `progress.md` with the frames, say whether H1 holds, then **stop and wait for my "go"**. No tests or model code before that.
> 3. After "go": I cloned MuJoCo Menagerie to `external/mujoco_menagerie` inside the repo (gitignored; sparse, `robotiq_2f85` only; record the commit hash from `git -C external/mujoco_menagerie rev-parse HEAD`). Copy only what the gripper asset needs (`2f85.xml`, the meshes, `LICENSE`, BSD-2) under `src/twin/assets/`; nothing else new. Write the tests for A1-A10 first and show them failing, then implement until they pass. Criteria are fixed: if one fails, report it with the numbers and stop; do not change a criterion or a physics value to make it pass. Numerical settings (kp, kv, noslip, solref) may be chosen, and must be recorded.
> 4. Check MuJoCo dry-friction creep early (spec §4) and tell me what you find before building the prior on it.
> 5. Run the deliberate-break checks, the twin test subset (`python -m pytest tests/test_twin_*.py -q`) and the docs checks; paste the outputs. Then R1-R3, the docs per the definition of done, and one commit. Do not push.
>
> All numbers in `configs/twin_laptop_scene.json` with their source; nothing hard-coded in the XML. Mark anything unverified "(check)". If the spec is wrong or ambiguous, stop and ask.
