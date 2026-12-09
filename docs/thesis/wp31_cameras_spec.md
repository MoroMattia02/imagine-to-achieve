# WP 3.1 — Cameras, rendered masks and UR5 meshes, 9 Dec 2026

Replaces WP 3.1 in `data_free_roadmap.md` §4 ("Cameras, segmentation masks, texture hook"). Reference plan: the proposal of 27 Oct 2026, Step 2 (render-and-compare initialiser), Step 4 remark (silhouette fallback), Step 9 (arm masks). Anything not verified by running it is marked **(check)**. CPU and EGL rendering on the lab PC; no SAM 3, no GPU model.

**Goal.** The twin can render each physical camera as a pinhole camera (any K, any pose, fixed or on the wrist) and return **visible-part masks** in WP 4.3's `MaskSet` format, with a UR5 that looks like the real one. Then:
- **WP 3.3** fits the cameras to SAM 3's robot masks (extrinsics, and, if the lab's intrinsics don't arrive, the intrinsics too) without new rendering code;
- **WP 3.2** fits the laptop's pose and lid angle without new rendering code.

**Why now, without the lab.** Every camera number is an input. Until WP 3.3 or the lab provides them, they are labelled placeholders, used only for synthetic tests. No placeholder is used for any result on real data.

**Facts that shape the WP:**
- The twin's UR5 is capsules along the DH segments (`src/twin/assets/ur5.xml`, group 1). The real UR5 has shoulder and elbow offsets (about 0.136 m and 0.120 m along the joint axes) that DH folds into d4, so **the capsules are not where the real links are**. Their silhouettes cannot be fitted to real masks. Realistic visual meshes are needed (roadmap WP 3.3 note).
- **MuJoCo Menagerie has only the UR5e**, whose geometry differs (d1 = 0.1625 m vs the UR5's 0.0892 m). It cannot be used.
- The Robotiq 2F-85 is already a mesh (Menagerie, visual geoms in group 2, collision in group 3).
- WP 4.3's masks are **visible-part masks**: what the camera sees of each part, occlusion included. The rendered masks must be the same kind.
- WP 4.3 stores the parts `robot` (all pieces merged), `laptop` (both cameras) and `lid` (side camera only), with no base mask (O43). On the side camera SAM 3 never sees the robot's base cylinder (O42), so WP 3.3 must be able to render a **subset of the robot's links**.
- The real-frame resolution is 480×640. The RL loop's 192×320 is not needed here.
- Camera keys are the physical names in `twin.cameras.PHYSICAL_CAMERAS` (`d405_0_rgb` main, `d405_1_rgb` side, `d435_rgb` wrist).

**Out of scope:**
- fitting any camera (WP 3.3) or the laptop (WP 3.2);
- the texture hook (moves to the WP that first renders RGB for comparison with real frames);
- the wrist camera's hand-eye transform (placeholder only);
- the 192×320 resize.

---

## Step 0 (before any test): look first, then the meshes

### 0a. Look at the real first frames (the 1 Dec rule)
Fitting-half laptop episodes 4, 14 and 24, cameras `d405_0` and `d405_1` (the frames from WP 4.3, local). For each camera, answer in `progress.md`:
1. Which robot links are visible (base, shoulder, upper arm, forearm, wrists, gripper), and which are cut by the image border or hidden by the laptop?
2. What does the real scene show that the twin will not model (pedestal or mount under the robot, cables, the pole at the top of the side view, the table edge)? These are things a WP 3.3 fit must ignore.

Privacy: the side camera shows people. Frames and any comparison stay local, never in git, the book or a figure.

### 0b. UR5 (CB-series) visual meshes
1. **Find a source with UR5 (not UR5e) meshes and joint origins in plain numbers.** Candidates (check):
   - ROS-Industrial `universal_robot` (`ur_description`: meshes, joint origins in a xacro macro plus a kinematics YAML; no ROS tools may be installed, so compute the origins from the YAML by hand, as the macro does);
   - Gepetto `example-robot-data` (`ur_description`, plain URDF).
2. **Approved:** clone the chosen source into `external/` (gitignored) and record its commit. No other download, and nothing installed into either environment.
3. **Format.** MuJoCo loads STL and OBJ. If the visual meshes are only DAE, use the source's collision STLs if they follow the visual shape (by eye on a render). Don't add a converter dependency without asking.
4. **Licence, decision rule fixed now.**
   - The meshes' own licence explicitly allows redistribution (BSD, MIT, Apache or similar): copy the files used into `src/twin/assets/ur5_meshes/` with the licence file, as was done for the 2F-85.
   - Otherwise, or if unclear: load them from `external/`. Tests that need them skip when the folder is absent, and CI keeps the capsule robot.
   - Record which case applies, with the licence text's location.
5. **Stop and ask** if no source has UR5 meshes with usable joint origins, or if the only usable licence forbids even local use.

---

## 1. Cameras: `src/twin/cameras.py`

- **Config:** a new `configs/twin_cameras.json`, in the scene config's style (value, unit, source, open item per entry). One entry per physical camera:
  - intrinsics (fx, fy, cx, cy, width, height);
  - for a fixed camera, the pose as a look-at (position, target, up) converted to `T_WC`;
  - for the wrist camera, the body it is attached to (`wrist_3_link`) and `T_EC`.
- **Every value is `placeholder` now** (O28):
  - intrinsics: fx = fy = 600 px, cx = 319.5, cy = 239.5, noted "not an estimate; for synthetic tests only";
  - fixed-camera poses: hand-placed so a render roughly resembles the real view of Step 0a, noted "by eye; for synthetic tests only";
  - `T_EC`: a plausible placeholder, noted the same way.
- **`camera_mjcf(camera) -> XML element`:** a MuJoCo camera with the exact pinhole K. Use MuJoCo's intrinsic attributes (`focalpixel`, `principalpixel`, `resolution`, `sensorsize`; check that MuJoCo 4.0.1 honours an off-centre principal point and fx ≠ fy). Convert the axes: OpenCV (x right, y down, z forward) vs MuJoCo (looks along −z, y up). A wrist camera goes inside its body.
- **`project(...)`** (exists) stays the reference. Add `camera_pose_world(camera, data)` for attached cameras (T_WC = T_W,body(q) · T_EC).
- `LaptopScene` gets the physical cameras from the camera config. The existing `overview` and `side_approx` cameras stay unchanged.

## 2. Robot visuals: meshes on the DH bodies

- **A config switch:** `render.robot_visual` = `"mesh"` or `"capsule"`.
- **In mesh mode:**
  - each UR5 link's mesh is placed in its DH body by a **fixed transform** `T_DH,i → URDF,i`, derived from the source's joint origins (§5 C6 checks that it is constant over configurations);
  - mesh geoms are visual only (group 2, `contype` = `conaffinity` = 0, no mass);
  - the capsules move to a hidden group, so they are not rendered.
- **Physics unchanged:** contacts, masses and inertias are the same in both modes (§5 C7).
- **The gripper and its mount:** as in WP 2.3 (Menagerie 2F-85, 6.31 mm placeholder mount, O34). The tape is not modelled.

## 3. Rendered masks: `TwinRenderer.render_masks`

```text
render_masks(data, camera, *, parts=("robot", "laptop", "lid", "base"),
             robot_links=None) -> MaskSet   # source="render", score 1.0 per part, 480x640
```

- **How:** MuJoCo's segmentation rendering (per pixel, the id and type of the geom it shows), mapped to the parts:
  - `robot`: the UR5 links and the gripper with its mount;
  - `lid`;
  - `base`: the laptop base, battery capsule included;
  - `laptop` = `lid` ∪ `base`, exactly;
  - `table`;
  - `background`.
- **Only geoms visible in the RGB render count.** No collision-only geom (group 3) and no hidden capsule may appear in a mask.
- **Visible-part masks:** a part hidden behind another is not in its mask, as for SAM 3.
- `robot_links`: an optional subset of link names (e.g. without `base` for the side camera, O42).
  - The `robot` mask is then those links' **visible pixels**. Excluded links still occlude: they are rendered, just not counted.
  - Per-link masks are also returned on request (`parts` may name individual links), for WP 3.3's diagnostics.
- **Speed:** one renderer per camera, reused (as `TwinRenderer` does). R1 reports the time per mask set.

---

## 4. Test scenes (synthetic, fixed now)

- **Arm configurations:** the measured joints of the fitting-half episodes (`configs/close_twin_split.json`), 20 frames per test drawn with a fixed seed from the whole episodes (free space, contact and closed lid).
- **Laptop:** the scene config's placeholder pose; lid angles in [0°, 50°].
- **Cameras:**
  - the placeholder cameras;
  - for C1, also a test camera with fx ≠ fy and an off-centre principal point (cx = 339.5, cy = 224.5, fx = 610, fy = 590).
- **Markers** for C1 and C2: small spheres (radius chosen so each spans 6-12 px) in a test-only scene. Each sphere is its own part, and its mask centroid is compared with `project()` of its centre.

## 5. Acceptance criteria (fixed now)

| # | Test | Criterion |
|---|---|---|
| C1 | Projection vs render, fixed cameras (placeholder cameras and the off-centre test camera) | 50 markers per camera in view: the mask centroid is within **0.5 px** of `project()` for every marker |
| C2 | Attached camera | 10 arm configurations, 20 markers in view each: within **0.5 px** using `camera_pose_world` |
| C3 | Masks | 20 test scenes × 2 fixed cameras: `robot`, `lid`, `base`, `table`, `background` partition all pixels; `laptop == lid \| base` bitwise; every pixel maps to a known geom of its part; no group-3 geom and no hidden capsule in any mask; the output is a `MaskSet` (`source="render"`, `bool[480, 640]`, score 1.0) that round-trips bit-exactly and compares with a SAM 3 `MaskSet` through `part_ious` |
| C4 | TCP inside the robot | in every test scene where the TCP is in view and nearer to the camera than any non-robot geom on its ray: `project(TCP)` lies inside the `robot` mask or within 2 px of it |
| C5 | Lid sensitivity (side placeholder camera) | at lid angles 10°, 30° and 45°, the IoU of the `lid` mask between θ and θ + δ is ≥ 0.99 for δ = 0.1° and decreases strictly over δ = 0.1°, 0.5°, 1°, 2°, 5°, 10° |
| C6 | Mesh frame mapping | 100 random configurations: the source's joint-origin chain gives the flange pose of the twin's DH FK within **1e-6 m and 1e-6 rad**; each link's `T_DH,i → URDF,i` computed from the two chains is constant over the configurations (spread ≤ 1e-9) and equals the one in the code |
| C7 | Physics unchanged | in mesh mode, the replays of fitting-half episodes 4, 14 and 24 (WP 2.3) give **bitwise** the same states as in capsule mode; the twin test subset passes unchanged |
| C8 | Robot subset | with `robot_links` excluding `base`: the `robot` mask equals the union of the other links' per-link masks bitwise, and the base still occludes what lies behind it |

A failed criterion is reported with its numbers, then stop. The thresholds don't change after a run.

**Report only:**
- R1: the time per mask set at 480×640 (fixed camera, wrist camera; capsule vs mesh mode).
- R2: by eye, mesh robot vs capsule robot vs a real first frame from roughly the same viewpoint (local only). Does the mesh robot look like the real one?
- R3: the mesh source, commit, format, licence and which case of the decision rule applies.
- R4: the mask areas per part for the 20 test scenes on the placeholder cameras (sanity; no criterion).

**Deliberate-break checks** (at least 9, each caught, then reverted):
- the OpenCV → MuJoCo axis flip removed → C1;
- the principal point's sign or origin flipped (e.g. cy from the bottom) → C1 with the off-centre camera;
- fx and fy swapped → C1;
- the attached camera frozen at its first pose → C2;
- one robot geom mapped to `background` → C3;
- `laptop` built from `base` only → C3;
- a group-3 collision geom left in the robot mask → C3;
- one link's fixed mesh transform rotated by 180° → C6;
- the mesh geoms given mass → C7;
- `robot_links` that also drop the excluded link from occlusion → C8;
- a control (a change with the same behaviour) is **not** caught.

## 6. Definition of done (CLAUDE.md), plus
- `progress.md`:
  - the Step 0 answers;
  - C1-C8 with the numbers;
  - R1-R4;
  - the deliberate-break table;
  - the tests written first, shown failing.
- `open_items_and_deviations.md`:
  - O28: the camera config holds placeholders, filled by WP 3.3 or the lab;
  - a new item for the UR5 meshes (source, licence, which links' visual shape is approximate);
  - O42 and O43 updated (the renderer supports both);
  - a deviation if the collision STLs stand in for the visual meshes.
- **Book chapter 04:** a short section on cameras and rendered masks. A figure only if `make_book_figures.py` can generate it in CI; otherwise text only. No real frame.
- `docs/code/` and `make_code_deps.py`; `mkdocs build --strict`; `tests/test_docs.py`.
- The roadmap's WP 3.1 becomes a one-line pointer to this spec.

---

## Prompt for Claude Code

> Read `CLAUDE.md`, `docs/thesis/progress.md` (the WP 2.3 and WP 4.3 entries), `src/twin/cameras.py`, `src/twin/render.py`, `src/twin/masks.py`, `src/twin/scene.py` and the new spec `docs/thesis/wp31_cameras_spec.md` (I copied it in; it replaces WP 3.1 in `data_free_roadmap.md` §4: replace that with a one-line pointer). Implement only WP 3.1. Also fix two stale lines in `progress.md`: the WP 4.3 entry says "staged, not pushed" and the next step says "review and commit"; WP 4.3 is `e2f6f98`, pushed.
>
> 1. **Step 0a:** look at the real first frames as the spec says and answer in `progress.md`. Privacy: the side camera shows people, so frames and comparisons stay local.
> 2. **Step 0b, approved:** clone one UR5 (CB-series, not UR5e) mesh source into `external/` and record its commit. No other download; nothing installed into either environment. Apply the licence rule in the spec as written. Stop and ask only in the two cases the spec names.
> 3. Tests for C1-C8 first, shown failing; then the camera config, `cameras.py`, the mesh visuals, `render_masks`; then the acceptance run, R1-R4, the deliberate-break checks, the twin test subset and the docs checks (paste the outputs), the docs per the definition of done, and one commit. Do not push.
>
> Every camera number is a labelled placeholder for synthetic tests only; none is used for any result on real data. Criteria are fixed: a failure is reported with its numbers, then stop. Mark anything unverified "(check)". If the spec is wrong or ambiguous, stop and ask.
