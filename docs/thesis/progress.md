# Twin progress log

Last updated: 10 Dec 2026 (**WP 3.3: neither camera is accepted (side fails A1 and A2, main fails B2), the placeholders stay; your decision, see "Exact next step"**. O46 is `4dbf01a`, the videos and the viewer `5f16755`, WP 3.1 `9011105`, all pushed). Branch `twin`. Milestones refer to `docs/thesis/twin_implementation_plan.md`; work packages (WP) to `docs/thesis/data_free_roadmap.md`. Open items and deviations from the plan are collected in `docs/thesis/open_items_and_deviations.md`.

## Done

**Midterm figures (11 Dec, for the talk on 17 Dec; not a WP).** `scripts/make_midterm_figures.py` writes seven figures (PNG and PDF, 13.33 in wide) and a `README.md` with the numbers to quote into `outputs/midterm/` (gitignored): `controller`, `identifiability`, `sam3_coverage`, `sam3_example`, `camera_fit`, `video_stills`, `renderer`. None was skipped. Nothing was fitted, segmented or simulated again. The script stops when a number differs from this file; all agree.
- **`controller` uses R4's numbers throughout** (11.8, 1.48, 0.57 mm). The brief expected 1.61 mm for the 6-frame shift, which is WP 6.1's number, on the recorded commands.
- **`camera_fit` shows the main camera's fit that failed B2**, and says so. Its overlay is the stored one redrawn from the same masks in colour-blind-safe colours; it is the best of the 16 held-out frames (IoU 0.920).
- **Privacy:** real frames from the main camera only, each checked by eye on 11 Dec: nobody visible.

**Videos and a GUI viewer for the laptop scene (10 Dec; not a roadmap WP; part 2 of the O46 session). Report-only tools for the midterm; no result depends on them.** `scripts/twin_make_videos.py` (lab PC, off-screen), `scripts/twin_view.py --scene laptop`, the shared `twin.replay`, and the guide `docs/code/visualise.md`. No new dependency.

**Commit: `5f16755`.** Its message is wrong: it repeats the O46 message ("O46: fix the gripper's visual meshes, add a tape placeholder"). The O46 fix itself is `4dbf01a`. Both are pushed, so the history stays as it is.

**What was built:**
- **A replay is the scene's full `qpos` per frame** (`twin.replay.SceneReplay`). The videos and the viewer set the same stored states and simulate nothing, so they show the same thing.
- **The replay file refuses to play** when the scene config, the camera config or the MuJoCo version differs, with a message that says which and what to do. The config hashes are taken over the parsed JSON, so a Windows checkout gives the lab PC's hash. Playing a file needs numpy and mujoco only.
- **File names:** as in the brief, plus `ep004_replay_commanded.npz`, because one name for both drives would overwrite the other.
- **Privacy:** the real half is the main camera only. The script writes the contact sheet (one frame in 30, to `outputs/video_checks/`) and makes a side-by-side only for episodes recorded as checked. **Checked by eye on 10 Dec, 36 frames of episodes 4, 14 and 24: nobody visible, so none was skipped.**
- **The viewer opened on the lab PC's desktop** (10 Dec, 5 s each): 29.8 frames/s at speed 1, 15.0 at 0.5, every state equal to the file. On Windows: (check).
- **The how-to draft (`midterm_visuals_howto.md`, yours, not committed) corrected where it differed:** the laptop needs `numpy` and `mujoco` only (its `.[dev]` would not have installed MuJoCo); centring the view is a *right* double-click, and Esc returns to the free view instead of closing; no SSH address in the public docs.

**The run (10 Dec): episodes 4, 14, 24, both drives.** 30 files in `outputs/videos/` (gitignored): per episode and drive, three twin views and the side-by-side (480 × 640 per view, H.264, 30 frames/s; every frame count checked with ffprobe), and the replay.

| Episode | Measured: frames, duration | Commanded: frames, duration | Simulate + render and encode (4 videos), per drive |
|---|---|---|---|
| 4 | 365, 12.2 s | 320, 10.7 s | 0.3 + 5.1 s; 1.5 + 4.8 s |
| 14 | 284, 9.5 s | 256, 8.5 s | 0.3 + 6.0 s; 0.6 + 6.5 s |
| 24 | 332, 11.1 s | 320, 10.7 s | 0.3 + 9.0 s; 0.7 + 8.1 s |

The whole run takes 21.5 s (measured) and 22.8 s (commanded). The commanded drive covers whole 64-frame chunks only, so it ends earlier.

**By eye: does the twin's lid close when the real one does?** Twelve stills per episode, the twin (both drives) under the real frame. The real start is the contact by eye of WP 2.3 (± 4 frames), the real end lies between two stills; the twin's are from its lid angle (start: 1° moved; end: below 2°).

| Episode | Real lid: starts, closed | Twin, measured | Twin, commanded | Answer |
|---|---|---|---|---|
| 4 | 120, 212-223 | 120, 217 | 122, 219 | **Yes**, start and end |
| 14 | 78, 142-151 | 77, 149 | 77, 149 | **Yes**, start and end |
| 24 | 124, 183-192 | 109, 189 | 109, 189 | **Closes with it, but starts 15 frames (0.5 s) early**: the twin's lid starts at 45°, the real one lower (O31) |

- The two drives look the same. In episode 4 the lid stops at 0.7° (measured) and 1.3° (commanded); in the others it closes fully.
- **Episode 14's laptop is visibly turned** against the real one. Each replay places the laptop along that episode's own descent direction (WP 2.3, R1): 173°, 148° and 177° for episodes 4, 14 and 24, while the real laptop hardly moves. **Episode 4 is the best one for slides.**
- The twin looks dark: a black laptop on an unlit background.

**Deliberate breaks (10 Dec):** the camera config's hash not checked, the MuJoCo version not checked, a video one frame short, the viewer simulating, a person's episode forced with `--checked`: all caught, the control (`concatenate` for `hstack`) not. The last break was **not caught at first**: no episode in the table had a person, so the rule was never exercised; the test now sets one.

**Checks (10 Dec, part 2):**
```text
$ python -m pytest tests/test_twin_*.py -q
466 passed in 103.32s (0:01:43)          (448 after part 1 + 18)
$ python scripts/make_code_deps.py --check
docs/code/deps.md is up to date
$ python -m pytest tests/test_docs.py -q
24 passed in 0.28s
$ mkdocs build --strict
INFO    -  Documentation built in 2.56 seconds          (exit 0)
$ ruff check; ruff format --check                       (the new and changed files)
All checks passed!   6 files already formatted
```
The book did not change in part 2.

**O46, the gripper's visual meshes (10 Dec; not a roadmap WP; part 1 of a two-part session, your brief). Done: G1-G3 pass; G4 failed in run 5 (C4) and passes in run 6, after your visual-only tape placeholder; 4 deliberate breaks caught, the control not.** The WP 2.3 bake wrote each visual mesh geom's compiled pose into `robotiq_2f85_closed.xml`, and MuJoCo applied the mesh's own frame a second time on loading. The physics is bitwise unchanged throughout.

**Commit: `4dbf01a`.** `5f16755` has the same message but holds part 2, the videos and the viewer (the entry above).

**Your criteria (fixed before any run):**

| # | Criterion |
|---|---|
| G1 | For every visual mesh of the baked gripper, the compiled world positions of its vertices equal those of Menagerie's 2F-85 at rest at the same `ctrl` (both in the mount frame): max error ≤ 1e-6 m |
| G2 | Physics unchanged: the gripper's collision geoms, mass, COM and inertia bitwise unchanged; WP 2.3's replays of episodes 4, 14, 24 bitwise the same states; WP 3.4's digests unchanged; the twin subset passes |
| G3 | The mount offset (O34, 6.31 mm) and the pad gap at 229/255 (O35, 6.4 mm) recomputed from the corrected asset, with the geometry each comes from. If either changes: report and stop |
| G4 | Run 5 of WP 3.1's render tests (C1-C5, C8, the RGB silhouettes) passes unchanged; report the median IoU of `robot` and `robot.gripper` per camera against the masks before the fix; by eye, does the gripper look like the real one? |

**How they are evaluated (fixed before the fix):** G1 and A8 on the compiled `LaptopScene`, in the baked body's frame, against Menagerie's own model simulated to rest. A8 keeps its 0.1 mm and now also checks the rotation (1e-4 rad) and all 18 geoms (14 meshes, 4 pads). A new test rebuilds WP 2.3's first asset and requires A8 to reject it. G2 by sha256 digests recorded from commit `9011105` before any change: the asset's inertia, boxes and sites as text (any platform); the compiled gripper's physics and the three replays (10 arrays each) bitwise (the lab PC's platform only, as WP 3.4's C1). G4's baseline: the masks of WP 3.1's 20 test scenes × 3 cameras, saved before the fix.

**Tests written first, on the unfixed asset:** A8 fails (`base_mount_vis1: 0.4 mm off`), G1 fails (largest vertex error 76.3 mm); the G2 digests and the rejection test pass.

**The fix:** `gripper._file_pose` takes the mesh's own frame (`mesh_pos`, `mesh_quat`) out of the compiled pose before it is written. The regenerated asset differs in its 14 mesh lines only; `base_mount` now sits at exactly 0 with no rotation, `base` at Menagerie's 3.8 mm. `read_baked_geoms`, which only A8's old form used, is gone.

**Results (10 Dec):**

| # | Result | Verdict |
|---|---|---|
| G1 | 14 meshes, largest vertex error 5.4e-10 m (criterion 1e-6); A8 on the compiled scene 5.4e-7 mm | **pass** |
| G2 | the asset's inertia, boxes and sites, the compiled gripper's physics, every body's mass and inertia, and the replays of episodes 4, 14, 24: unchanged bitwise. **Not run, because of the stop:** WP 3.4's digests, the twin subset | pass so far |
| G3 | mount offset 6.307774 mm and pad gap 6.413447 mm, both unchanged. Both come from the **collision boxes**: the offset is TCP (180 mm) minus the distance from Menagerie's root site to the lowest corner of the pad boxes (173.69 mm); the gap is the distance between the pad boxes. Neither uses a visual mesh. The corrected meshes agree: silicone pads 6.413 mm apart, mounting disk from 6.308 mm beyond the flange | **pass** (no change) |
| G4 | run 5: C1, C2, C3, C5, C8 and the RGB silhouettes pass; **C4 fails: 17 of 35 (scene, camera) pairs over 2 px, largest 3.258 px** | **FAIL** |

G4's IoU, corrected masks against those before the fix (20 test scenes; median, worst in brackets), as predicted on 10 Dec: `robot` 0.924 (0.884) main, 0.971 (0.952) side, 0.721 (0.073) wrist; `robot.gripper` 0.630 (0.601), 0.723 (0.528), 0.721 (0.073). By eye (main camera, episode 24): **yes, the gripper now looks like a 2F-85**, flush with the wrist, its linkages and fingers in place. **One difference: a visible gap between the fingers; the real ones touch, taped.**

**C4's failure, diagnosed (no rule or code changed):**
- **The TCP lies in the air between the fingers.** The gripper is baked at 229/255, where the pads are 6.4 mm apart (O35). The TCP is on the midline between them, and the main camera looks straight through the gap. All 17 failures are on `d405_0` (17 of its 20 pairs, median 2.45 px); the nearest robot pixel is always a pad's silicone face, and half the gap projects to 2.3-2.9 px there. The side camera sees the fingers from the side: 0 of 15 fail, largest 0.56 px.
- **Runs 1-4 passed only because the misplaced meshes covered the gap.**
- So the render is right, and C4's premise (the TCP is inside the robot) does not hold for fingers baked apart. O35 said to revisit 229/255 if WP 3.3's silhouettes show the gap; the rendered ones do now.

**Stopped (10 Dec), as the rule says. Your decision:** (a) keep 229/255 and correct C4's input (a point on each fingertip instead of the TCP between them; 2 px unchanged), as run 6; (b) bake at 255, where the pads touch: new physics, so WP 2.3's and WP 3.4's results are rerun; (c) accept C4 as failed. Not done until then: the rest of G2, the deliberate breaks, the docs, the commit, and part 2 (videos and viewer).

**Your decision (10 Dec): (d), none of the three. Keep 229/255 and the physics; add a visual-only tape placeholder to the baked gripper.** One geom in group 2, contype = conaffinity = 0, no mass, neutral grey, that fills the gap between the two pads over the pads' extent. It stands for "the real fingers touch", which the real frames show by eye; the real tape's shape is unknown, so it is a labelled placeholder (the scene config, O35). **Run 6** of WP 3.1's render tests then uses C4's original input, the TCP. **This is a model change, not a criterion change;** run 5 stays on record as failed. G1 must hold for the Menagerie meshes, G2 for everything except the one new geom; one more deliberate break: the tape geom given contype 1, which G2 must catch. If C4 still fails, report and stop.

**How the tape is built (fixed before run 6):** a box in the gripper's frame, from the four pad boxes of the bake: along the closing axis it reaches the inner face of every pad (so it overlaps the pads, tilted by 1.6°, by up to 1.1 mm, inside them); across and along the fingers it has the pads' own extent. No number of it is measured.

**Run 6 of WP 3.1's render tests (10 Dec; C4 with its original input, the TCP): all 14 pass.**
- **C4:** the same 35 pairs, nearest robot pixel 0.103-0.584 px (limit 2), the same values as runs 1-4.
- C1 max 0.225 / 0.220 / 0.180 px, as before; C2 max 0.248 px, median 0.090 px (run 5: 0.244 px; its markers are placed around the gripper, so they moved); C3, C5, C8 and the silhouettes pass.
- **IoU change against run 5** (the tape against no tape; 20 test scenes, median, worst in brackets):

  | Part | `d405_0` | `d405_1` | `d435` (wrist) |
  |---|---|---|---|
  | `robot` | 0.995 (0.993) | 1.000 (1.000) | 0.948 (0.948) |
  | `robot.gripper` | 0.979 (0.973) | 0.999 (0.997) | 0.948 (0.948) |

  The tape adds 179 px (median) to the gripper on the main camera, 5 px on the side, 5,277 px on the wrist camera, which looks at it from close up.
- By eye (main camera, episode 24): the fingers now look closed, as the real ones do. The real tape is yellow and bulkier.

**G2, finished:** WP 3.4's digests unchanged; the twin subset **448 passed** (440 + 8 new); the collision boxes, the gripper's inertia, every body's mass and inertia and the three replays bitwise as before O46. The gripper has one new geom, `gripper_tape` (group 2, contype = conaffinity = 0, mass 0). **G1** still holds for the 14 Menagerie meshes (5.4e-10 m).

**Deliberate breaks (10 Dec; scratch script: the break applied, the asset regenerated, `tests/test_twin_scene.py` run, everything restored and checked by sha256):**

| Break | Caught by |
|---|---|
| 1 the mesh frame applied twice again | G1; also A8 |
| 2 one collision box moved by 1 mm | G2 (the asset's physics, the compiled gripper, the three replays); also A8 and the fingertip test |
| 3 A8 back to comparing the XML's numbers | the test that WP 2.3's first asset must fail; also A8 |
| 4 the tape geom given contype 1 | G2 (the compiled gripper, the three replays); also the tape test |
| control: the mesh poses written as a rotation matrix (`xyaxes`) | **not caught** (35 passed), as it should be |

**Docs (10 Dec):** O46 resolved, O34 and O35 annotated, a table in `open_items_and_deviations.md` §2; `docs/code/` (files, types, testing, layout, deps); book chapters 04 and 06.

**Checks (10 Dec, part 1):**
```text
$ python -m pytest tests/test_twin_*.py -q
448 passed in 103.53s (0:01:43)          (440 before O46 + 8)
$ python scripts/make_code_deps.py --check
docs/code/deps.md is up to date
$ python -m pytest tests/test_docs.py -q
24 passed in 0.27s
$ mkdocs build --strict
INFO    -  Documentation built in 2.55 seconds          (exit 0)
$ make -C docs/book                                     (TinyTeX; exit 0; 89 pages)
Overfull \hbox (3.86995pt too wide) in paragraph at lines 6--6   (figures/04_mujoco.tex, as before)
$ ruff check; ruff format --check                       (the changed files)
All checks passed!   3 files already formatted
```

**WP 3.1 (`docs/thesis/wp31_cameras_spec.md`, 9-10 Dec; replaces WP 3.1 in roadmap §4, now a one-line pointer): cameras, rendered masks and UR5 meshes. Done (10 Dec): C1-C8 pass; R1-R4 reported; 11 deliberate breaks caught, the control not.** C2 failed in run 2 and passed in run 3 after your correction of the marker rule. R2 then showed a defect in the rendered masks that C1-C8 could not see; you had it fixed, and run 4 repeated C1-C5 and C8. R2 also showed that WP 2.3's gripper bake misplaces the gripper's meshes (**O46, open, not touched here**). Every camera number is a labelled placeholder for synthetic tests only; none is used for any result on real data. Commit `9011105`, pushed.

**Step 0a, the real first frames (9 Dec, before any test).** Fitting-half laptop episodes 4, 14, 24, frame 0, cameras `d405_0` (main) and `d405_1` (side), from `laptop_data/other/g1_first_frames/laptop/` (local). By eye only; the side camera shows people (episodes 4 and 24: a torso or an arm at the top right; episode 14: a seated person, face visible), so nothing from it leaves the local folders. In both cameras the three frames look alike: the cameras did not move between these episodes (by eye).
1. **Visible robot links:**
   - **Main camera.** Behind the laptop, upper centre: the **base** (the bolted mounting ring on the tabletop), the **shoulder** (the grey J1 housing, with the light-blue J2 cap facing the camera) and the lower part of the **upper arm** (the vertical tube with the "UR robot" label), cut by the top border. The **elbow, forearm and wrist 1 are out of view** (above the image). Top right, close to the camera and large: the **gripper** (Robotiq 2F-85: black body with its logo, the finger linkages, the taped fingertips on the lid's edge) and above it the wrist with a white bracket (probably the wrist camera's mount (check)), cut by the top and right borders. Which wrist links show behind the gripper cannot be told by eye (check). **Hidden by the laptop: nothing**; the fingertips are in front of the lid's edge strip and cover a piece of it (episodes 4 and 14) or touch it (24).
   - **Side camera.** Bottom-left corner, very close to the camera and cut by the left and bottom borders: a large grey housing with a light-blue cap and a short silver tube above it at the left edge. The UR5 meshes of Step 0b make the robot's `base` link only the 24 mm mounting plate, so this object is most likely the **shoulder** (J1 housing) and the **upper arm's** lower end with its J2 cap, not the base plate (check with a render, R2). Top centre: the **wrist and gripper** (black gripper body, the taped yellow fingertips, the white bracket), cut by the top border. The rest of the upper arm, the elbow, the forearm and wrist 1 are out of view (above and left). **Hidden by the laptop: nothing**; the gripper is above the lid's top edge.
2. **What the twin will not model** (a WP 3.3 fit must ignore it):
   - **Main camera:** the black pole (a lamp or camera stand) at the top left with its foot on the table; cables (a bundle at the left, the robot cable along the upper arm, the cable connector at the base); the shelf and lab equipment at the top left and the green wall; the table's left, right and bottom edges and the floor beyond; the red tape mark behind the lid; the white bracket and the camera on the wrist; the tape on the fingers; the bright blue and white cover on the laptop's base (O2). **No pedestal:** the base's mounting ring sits on the same wooden tabletop as the laptop (an adapter plate cannot be ruled out by eye (check)).
   - **Side camera:** the vertical pole right under the gripper, behind the laptop (the spec's "pole at the top of the side view"); a second dark stand left of it; the robot cable hanging from the top left to the wrist; the green curtain with an LED strip on the left; monitors, a keyboard, a tape roll and a person in the background (top right); the table's far edge with a blue edge strip on the right, and the floor and desk beyond; the red tape outline on the table; the laptop's logos and its bright base cover.
   - **For WP 3.3 (O42):** SAM 3 "never finds the robot base cylinder" on the side camera (WP 4.3). If that object is the shoulder and upper-arm housing, excluding the `base` link alone is not enough there (check with the R2 render).

**Step 0b, the UR5 meshes (9 Dec, before any test).**
- **Source:** ROS-Industrial `universal_robot` (the first candidate), cloned sparse (`ur_description` only) into `external/universal_robot` (gitignored, 98 MB), branch `noetic-devel`, **commit `39ad110d8f2e8f66856a201cca88aa7a7025e3eb`** (20 Jul 2026). Nothing else downloaded; nothing installed.
- **Joint origins in plain numbers:** `ur_description/config/ur5/default_kinematics.yaml` (UR5 CB-series: z 0.089159, x −0.425, x −0.39225 with z 0.10915, y −0.09465, y 0.0823; rolls 1.570796327). The fixed frames and the mesh origins are in `urdf/inc/ur_macro.xacro`: `base_link → base_link_inertia` rpy (0, 0, π) (equal to the controller's `base` frame, so `base_link_inertia` is the DH base B); `wrist_3 → flange → tool0`; visual origins with `shoulder_offset` 0.13585 and `elbow_offset` 0.0165 (`physical_parameters.yaml`) and the `visual_offset`s −0.093, −0.095, −0.0818 (`visual_parameters.yaml`). Computed by hand as the macro does; no ROS tool.
- **Format: the visual meshes are DAE only**, so the 7 collision STLs (binary, metres, 446-1,176 triangles) stand in for them. By-eye check (scratch script, my own parse of the DAE triangle arrays, nothing installed): silhouettes of DAE visual vs collision STL from 4 views per link, **IoU 0.969-1.000** (lowest: the forearm seen from the side); on the overlay sheet no visible difference. A deviation (spec §6).
- **Licence: case 1 of the rule (copy into the repo).** The source's README, section "License": only the UR8 Long, UR15, UR18, UR20 and UR30 meshes are UR "Graphical Documentation" under UR's terms; "All other content is licensed under the BSD-3-Clause license or Apache-2.0 respectively". `ur_description/package.xml` line 18: `<license>BSD</license>`, with licence files only for those five mesh folders (lines 21-25). `ur_description/LICENSE`: the BSD-3-Clause text, which allows redistribution; it has no copyright line. The UR5 mesh files carry no notice of their own (STL headers "Exported from Blender", DAE author "Blender User"). Copied unchanged (sha256 identical) to `src/twin/assets/ur5_meshes/`: the 7 STLs (276 KB), `LICENSE`, and `SOURCE.md` (URL, commit, the licence statement).

**How the criteria are evaluated (fixed 9 Dec, before the first test was written; my reading where the spec leaves a detail open):**
- **Test scenes (§4):** all measured rows (joint backup) of the 20 fitting-half episodes of `configs/close_twin_split.json`, pooled (home-target rows included: their joints are measured too); **20 rows drawn without replacement with seed 20261209**, then a lid angle per scene from U[0°, 50°] with the same generator. The laptop at the config's placeholder pose (forward yaw 160.3°, placed from the closed-lid TCP point, resting, no drop). The scene is placed kinematically (`mj_forward`), not simulated. Without the lab dataset these tests skip, as A7 does.
- **C1:** one test-only model per camera with only the camera and 50 marker spheres: one per cell of a 10 × 5 grid over the image, at a uniform pixel inside the cell (margin 10 px), depth U(0.4, 2.0) m, radius so the diameter is U(6.5, 11.5) px. Cameras: `d405_0`, `d405_1` (placeholders) and the off-centre test camera (fx 610, fy 590, cx 339.5, cy 224.5) at `d405_0`'s placeholder pose, named `d405_0_rgb` in its own model (a `MaskSet` needs a physical name). Centroid: the mean (column, row) of the marker's mask pixels, with OpenCV pixel centres at integer coordinates. Pass: every marker within 0.5 px of `project()`; each marker's mask spans 6-12 px (area-equivalent diameter; a check of the setup).
- **C2:** the scene model (mesh robot, laptop, table, the three physical cameras) plus 20 mocap marker spheres; the first 10 of the 20 test scenes. Per configuration, with the markers out of view, the geom-id image of the wrist camera; 20 markers in distinct cells of a 6 × 5 grid, at pixels whose disc (radius + 2 px) shows no robot geom, at U(0.3, 0.7) × the distance to the first geom along the pixel's ray (1.5 m when none). Placed and checked with `camera_pose_world`; pass: every marker within 0.5 px.
- **C3:** the 20 scenes × `d405_0`, `d405_1`. The test renders its own geom-id image with `mujoco.Renderer` (default geom groups 0-2, sites hidden) and assigns geoms to parts by name independently of the code: robot = every geom in the subtree of body `base`; lid = `laptop_lid_box`; base = `laptop_base_box`, `laptop_battery`; table = `table`; background = no geom.
- **C4:** the TCP site; "in view" = projected inside [0, 639] × [0, 479] with positive depth; "nearer than any non-robot geom on its ray" = `mj_ray` from the camera centre to the TCP over the non-robot geoms (all in group 0, asserted) finds no hit closer than the TCP. Pass: the nearest robot-mask pixel centre within 2 px of `project(TCP)`. Added guard: at least one scene qualifies (else the test fails as vacuous).
- **C5:** the side placeholder camera; arm at the home pose (`HOME_JOINTS`), laptop at the placeholder pose; IoU of the `lid` mask.
- **C6:** 100 configurations U[−π, π]⁶, seed 20261209. The source chain from `default_kinematics.yaml` read in the clone (the code's copy of the numbers when the clone is absent; the test says which). Flange: URDF `base → tool0` vs `twin.robot.fk(q, tcp=False)`: position ≤ 1e-6 m, geodesic angle ≤ 1e-6 rad. Each of the 7 links (the DH body `base` ↔ `base_link_inertia`, and the six arm links by name): T_DH,i→URDF,i from the twin's MuJoCo body frames and the URDF chain; spread = max over configurations of the position difference and geodesic angle to the first configuration, ≤ 1e-9 (m, rad); "equals the one in the code" = the same 1e-9 against `twin.ur5_meshes`. Also: each mesh geom's pose in the compiled scene equals the code's T_DH,i→URDF,i times the source's visual origin (1e-9).
- **C7:** full replays (`replay_measured_joints`, default ψ) of episodes 4, 14, 24 in mesh and capsule mode: `qpos`, `qvel`, TCP, lid angle, contact flags and forces bitwise equal; and the twin test subset (`tests/test_twin_*.py`) passes in the default mode.
- **C8:** the 20 scenes × 2 cameras with `robot_links` = all but `base`. The per-link parts are named `robot.<link>` (`robot.base`, …, `robot.gripper`), because the spec's `parts` already uses `base` for the laptop base. Pass: `robot` equals the union of the other seven per-link masks bitwise; `robot.base` is disjoint from `robot`, `table`, `background`, `lid` and `base` (it still occludes); `robot` ∪ `robot.base` equals the full robot mask. Added guard: the base visible in at least one scene.
- **My readings, not asked:**
  - **The wrist camera's `T_EC`** is stored in the TCP frame E (the repo's E, `fk` gives T_BE); the MuJoCo camera sits in body `wrist_3_link` at T_body,E · T_EC, with T_body,E the TCP offset (d6 + 0.18 m along z), so `camera_pose_world` = T_W,body(q) · T_body,E · T_EC.
  - The robot links for `robot_links` are `base`, the six arm links and `gripper` (the Menagerie gripper with its baked mount body; the 6.31 mm mount gap of WP 2.3 has no geom, as before).
  - Sites (TCP, flange, lid edge markers) are hidden in every render of `TwinRenderer`, RGB included, so that the masks and the RGB show the same objects.
  - **"One renderer per camera, reused":** read as "the renderer and its GL context are created once and reused over frames", not one per call; one `TwinRenderer` serves all cameras of a model.

**MuJoCo 4.0.1's camera attributes, probed before the tests (scratch, 9 Dec):** `principalpixel` is an offset from the image centre with **both components of the opposite sign** to OpenCV's: cx = (W − 1)/2 − px, cy = (H − 1)/2 − py (max error 0.23 px with the OpenCV pixel-centre convention; 0.7 px with W/2). fx ≠ fy is honoured. The segmentation render gives only valid geom ids or −1 (no blended ids at edges). **(Wrong on the second point, found 10 Dec: where two geoms meet, a pixel can get a blended id that is valid but belongs to another geom; see "The multisampling defect" below.)** MuJoCo keys mesh assets by bare file name, so the UR5 `base.stl` would clash with Menagerie's: the UR5 files are loaded as `ur5_<file>`. Zero-mass mesh geoms leave body masses and inertias bitwise unchanged; `stat.meansize` and `stat.extent` change.

**Tests written first, shown failing (9 Dec)** (`tests/test_twin_cameras.py`: C1-C5, C8 and the interface; `tests/test_twin_ur5_meshes.py`: C6, C7, the source checks):
```text
$ python -m pytest tests/test_twin_cameras.py tests/test_twin_ur5_meshes.py -q
E   ImportError: cannot import name 'ur5_meshes' from 'twin'
1 error in 0.24s
$ python -m pytest tests/test_twin_cameras.py -q
      7 E       AttributeError: module 'twin.cameras' has no attribute 'load_cameras'
      1 E       AttributeError: module 'twin.cameras' has no attribute 'look_at'
      2 E       AttributeError: 'LaptopScene' object has no attribute 'place'
      1 E       AttributeError: 'LaptopScene' object has no attribute 'robot_visual'
      1 E       AttributeError: module 'twin.render' has no attribute 'ROBOT_LINKS'
      1 E       AssertionError: assert {'d405_0_rgb'...'side_approx'} <= {'overview', 'side_approx'}
6 failed, 7 errors in 0.88s
```

**Implementation (9 Dec):** `configs/twin_cameras.json` (every camera value a placeholder, O28); `twin.cameras` (`Camera` fixed or attached, `look_at`, `camera_mjcf`, `camera_pose_world`, `load_cameras`); `twin.ur5_meshes` (the source's numbers, `DH_TO_URDF`, `add_mesh_visuals`); `twin.scene` (`render.robot_visual` = `"mesh"` by default, the physical cameras, `place`); `twin.render` (`render_masks`, `geom_ids`, sites hidden); `twin.transforms.matrix_to_quat`; the scene config gets `render.robot_visual` and `render.ur5_mesh_rgba` (cosmetic).

**The placeholder camera poses (9 Dec, by eye, before the acceptance run; not changed after it):** three rounds of renders of episode 4 frame 0 (measured joints, placeholder laptop) blended 50/50 with the real frames (scratch, local only). `d405_0`: position (−0.95, 0.11, 0.65) m, target (−0.15, −0.05, 0.0); `d405_1`: (0.14, 0.5, 0.6) → (−0.32, −0.08, 0.03); `d435` in E: (−0.03, 0.08, −0.13) → (0, 0, 0.02), up along the finger axis. With fx = 600 px (narrower than the real views) they resemble the real views only roughly: the main view has the base, upper arm and gripper where the real ones are; the side view the shoulder at the bottom left, the laptop centre right, the gripper at the top; the wrist view the fingers entering from the right.

**Acceptance run 1 (9 Dec):**

| # | Result | Verdict |
|---|---|---|
| C1 | error max 0.209 / 0.243 / 0.208 px (`d405_0` / `d405_1` / off-centre), median 0.09-0.11 px | criterion met; **the test failed on my setup check**: one `d405_0` marker spans 12.05 px (> 12) |
| C2 | 49 of 200 markers not rendered (configurations 0, 1, 2, 9); the rendered ones up to 4.126 px | **failed** (a harness bug, below) |
| C3 | partition, `laptop` = `lid` ∣ `base`, geoms per part, no group-3 or hidden geom, round trip, `part_ious`: 20 scenes × 2 cameras | pass |
| C4 | 35 (scene, camera) pairs qualify; nearest robot pixel 0.103-0.584 px (≤ 2) | pass |
| C5 | IoU at δ = 0.1°: 0.9981 / 0.9980 / 0.9979 (θ = 10°, 30°, 45°), strictly falling to 0.829 / 0.856 / 0.800 at δ = 10° | pass |
| C6 | flange 2.09e-10 m, 6.00e-10 rad; spread ≤ 3.51e-10 m, ≤ 7.76e-10 rad (wrist 3); vs code ≤ 2.38e-10 m, ≤ 8.01e-10 rad; mesh geoms at the mapped pose | pass |
| C7 | episodes 4, 14, 24 (365, 284, 332 frames): `qpos`, `qvel` and 12 other arrays bitwise equal; 13 model arrays bitwise equal | pass (replays) |

A test bug in the source check (`ur_macro.xacro` has a comment between `<visual>` and `<origin>` for wrist 1; the regex now skips it) was fixed in the same run; it touches no criterion.

**Two harness bugs, fixed before run 2 (no criterion and no written rule changed):**
1. **C1/C2 marker size.** The written rule is "radius so the diameter is U(6.5, 11.5) px"; the code used the on-axis size 2 f r / Z, but off the axis a sphere's image grows by 1 / √cos θ in area-equivalent diameter (up to about 10 % in this camera's corners). The radius now includes that factor.
2. **C2 near clipping plane.** The test's marker model parks the hidden markers at z = −5 m, which raised MuJoCo's `stat.extent` from 1.41 m to 5.69 m and so the near clipping plane (`znear` × extent) from 1.41 cm to 5.69 cm: markers between them were clipped. The marker model now takes the scene's `stat.extent` and `stat.center`, so it renders as the scene does.

**Acceptance run 2 (9 Dec): C1 passes, C2 FAILS.**
- **C1:** error max 0.225 / 0.220 / 0.180 px, median 0.083 / 0.084 / 0.081 px; diameters 6.4-11.5 px: **pass**.
- **C2:** 9 of 10 configurations pass (max 0.223 px, median 0.088 px). **Configuration 2 (episode 8, frame 190, lid 47.5°): 5 of 20 markers not rendered, one at 0.776 px > 0.5: FAIL.**
- **Diagnosis (scratch replica of the test, same random stream):** the scene pairs an arm pose measured near the closed lid with a drawn lid angle of 47.5°, so in this kinematic scene the wrist camera is 3.2 cm in front of the open lid (`mj_ray`; the lid fills the view). The rule puts markers at 0.3-0.7 × that distance, i.e. 0.9-2.7 cm. The 5 missing markers lie wholly in front of the near clipping plane (depth 0.93-1.39 cm, plane at 1.41 cm); the 0.776 px marker straddles it (near side at 1.41 cm, partly clipped). Every marker wholly beyond the plane is within 0.163 px in this configuration. So the camera model is not at fault; my placement rule (fixed before the run) places markers that are not in view of the rendered camera, which the spec's "20 markers in view" excludes.
- **The twin test subset:** 438 passed, 1 failed (C2): **all 419 earlier twin tests pass unchanged in mesh mode**, WP 2.3's A3 and WP 3.4's sha256 digests included.

**Stopped at C2's failure (9 Dec), as the rule says.** Run 2 stays on record as failed, with the numbers above.

**Your decisions (10 Dec, before run 3):**
- **C2, run 3 with one change to the marker rule:** a marker counts as in view only if it lies **wholly beyond MuJoCo's near clipping plane and wholly inside the image**; markers are placed only where that holds, still 20 per configuration. The 0.5 px threshold and everything else stay as written. Reason: the change corrects the test's input, not the criterion. A marker in front of the near plane cannot be rendered, so it tests clipping, not projection.
- The two harness fixes between run 1 and run 2 are accepted (they restored the written rules); from now on a rerun is flagged before it is run.
- Accepted as taken: `T_EC` stored in the TCP frame, per-link masks named `robot.<link>`, sites hidden in every render, the placeholder camera poses set by eye before the acceptance run.

**How run 3 applies the rule (fixed 10 Dec, before the run):** a drawn marker with centre depth Z and radius r is rejected and redrawn, inside the existing rejection loop, unless (1) Z − r ≥ `vis.map.znear` × `stat.extent` (MuJoCo's near plane, 1.41 cm in this scene) and (2) its exact image extent (the tangent rays of the sphere in u and in v) lies inside [−0.5, 639.5] × [−0.5, 479.5]. No other line of the test changes. Consequence: the redraws in configuration 2 advance the random stream, so the later configurations get other markers than in run 2, drawn by the same rule.

**Acceptance run 3 of C2 (10 Dec): pass.** 200 of 200 markers rendered; error max **0.220 px**, median 0.090 px (≤ 0.5). Per configuration, max 0.178 / 0.179 / **0.171** / 0.166 / 0.188 / 0.179 / 0.187 / 0.170 / 0.191 / 0.220 px (configuration 2, which failed run 2, in bold).

**The multisampling defect (found 10 Dec in R2, after run 3).** In R2's per-link overlay, a dashed line of `robot.gripper` pixels lay along the laptop's front edge, where there is no gripper.
- **Cause.** `render_masks` drew MuJoCo's id image with the model's 4× multisampling (`vis.quality.offsamples` = 4). Multisampling averages the colours of the samples in a pixel, and in the id image the colour *is* the geom id, so a pixel between two geoms can come out as the id of a third: a valid id, but the wrong geom (between `table` and `laptop_base_box`: a gripper geom).
- **Where (checked after run 4; narrower than first written here, "at edges").** Only where two surfaces touch or nearly touch in depth: the laptop on the table, the lid on the base, the robot's base on the table, neighbouring gripper parts. Of 54,424 edge pixels in 6 images, 1,097 differ from the unsampled render, none next to the background; median depth gap across the edge 1.1 mm (largest 16 mm) against 133 mm at the other edges. Ordinary silhouette edges are not affected, so C1's and C2's numbers did not change.
- **Size** (20 test scenes; the multisampled masks against unsampled ones; no criterion evaluated): main camera: 90-96 stray robot pixels (> 2 px from the robot) in every scene; worst IoU robot 0.996, lid 0.982, base 0.974, laptop 0.996. Side camera: 4 stray robot pixels; worst IoU base 0.989. Wrist camera: up to 151 px of the lid labelled robot, and in at least one scene a `base` mask of up to 25 px with no base in view (IoU 0).
- **Why C1-C8 did not catch it.** C3 compares the masks with the test's own id image, which came from the same multisampled renderer, so both were wrong in the same way. This is the G2 risk: the check shared the code's path.
- **Affected:** runs 1-3 of C1-C5 and C8, and R4 of run 1, all used the multisampled id image. They stay on record as they are.

**Your decision (10 Dec): fix it, then run 4.** The id image is rendered without multisampling, in `render_masks` and in C3's reference; RGB stays antialiased. All criteria and thresholds stay as written. Runs 1-3 stay on record with this defect described. A failure in run 4 is reported with its numbers, then stop.

**A regression test added after the defect was found (10 Dec; not a change to C3)**, `test_each_mask_lies_inside_its_parts_own_silhouette`: for each part (the eight robot links, `robot`, `lid`, `base`, `laptop`, `table`), an **RGB** render in which only that part's geoms are visible; its non-background pixels are the part's silhouette. In the full scene, every part's mask must lie inside its own silhouette, exactly. It uses no id image, so it cannot share the defect: white geoms under ambient light on the black background, unsampled, in a model copy of its own. The 20 test scenes × 3 cameras. The stray gripper pixels must fail it.

**How run 4 is run (fixed before it):** C1-C5 and C8 as written, C2 with run 3's marker rule; the two harness changes are C3's reference image and C2's "no robot geom under the marker" image, both now unsampled (they share one class). The new test runs alongside.

**Acceptance run 4 (10 Dec): all pass.** C1-C5 and C8 with the unsampled id image; C6 and C7 use no id image and stand from run 1 (they pass again in the twin subset below).

| # | Result | Verdict |
|---|---|---|
| C1 | error max 0.225 / 0.220 / 0.180 px (`d405_0` / `d405_1` / off-centre), median 0.083 / 0.084 / 0.081 px; diameters 6.4-11.5 px; criterion 0.5 px | **pass** |
| C2 | 200 of 200 markers; error max 0.220 px, median 0.090 px; criterion 0.5 px | **pass** (failed in runs 1-2) |
| C3 | 20 scenes × 2 cameras: partition, `laptop` = `lid` ∣ `base`, geoms per part, no group-3 or hidden geom, round trip, `part_ious` | **pass** |
| C4 | 35 (scene, camera) pairs qualify; nearest robot pixel 0.103-0.584 px; criterion 2 px | **pass** |
| C5 | IoU at δ = 0.1°: 0.9981 / 0.9980 / 0.9979 (θ = 10°, 30°, 45°), strictly falling to 0.831 / 0.856 / 0.800 at 10°; criterion 0.99 | **pass** |
| C6 | flange 2.09e-10 m, 6.00e-10 rad; spread ≤ 3.51e-10 m, ≤ 7.76e-10 rad; vs code ≤ 2.38e-10 m, ≤ 8.01e-10 rad (run 1) | **pass** |
| C7 | episodes 4, 14, 24: 14 arrays per replay and 13 model arrays bitwise equal (run 1); the twin subset passes | **pass** |
| C8 | 20 scenes × 2 cameras; the robot's base visible in 40 of 40 | **pass** |
| new | each mask inside its part's own silhouette: 20 scenes × 3 cameras × 13 parts, 0 px outside | **pass** |

- **The new test on the unfixed code, before the fix:** failed, as you asked: `d405_0` `robot` and `robot.gripper` 90-96 px outside their silhouette in all 20 scenes; `d405_1` 4 px in all 20; `base` 2 px (`d405_1`, 1 scene) and 5-25 px (`d435`, 2 scenes); shoulder, forearm and wrist 3 1-2 px (`d405_0`, 1-2 scenes).
- **RGB unchanged:** sha256 of 10 renders (5 cameras × 2 sizes) equal before and after the fix.
- C1's and C2's numbers equal runs 2 and 3 to the digit: ordinary silhouette edges were never blended (see "Where" above).

**Report only (R1-R4):**
- **R1, time per mask set** (480×640, EGL, RTX 4070, the default four parts, 100 measured arm poses per camera, after a warm-up round, two rounds):

  | Mode | `d405_0` | `d405_1` | `d435` (wrist) |
  |---|---|---|---|
  | mesh | 3.9-4.0 ms | 4.0-4.1 ms | 4.1-4.2 ms |
  | capsule | 3.9-4.0 ms | 4.0-4.1 ms | 4.1-4.2 ms |

  (medians; p95 at most 4.8 ms). The meshes cost nothing measurable: the gripper's meshes, in both modes, are 63,706 of the 69,034 triangles. About 3.1 ms is the id image, the rest the masks; all 14 parts take 4.5 ms.
- **R2, by eye (episodes 4 and 24, main camera; episode 4, side camera; local only):**
  - **The UR5 arm: yes, it looks like the real one.** On the main camera the base ring with its cable stub, the J1 housing, the J2 joint beside it and the upper-arm tube have the real robot's shape and arrangement. The capsule robot does not: its upright tube stands where the real arm is not, with no shoulder housing.
  - **The gripper: no.** A thin stalk shows between wrist 3 and the gripper body, and the fingers look open and twisted. It is WP 2.3's bake, not WP 3.1 (O46, below).
  - Not modelled, as listed in Step 0a: the light-blue caps and the label (the mesh is uniform grey), the robot cable, the white bracket, the tape. The placeholder views match the real ones only roughly, so nothing here is a measurement.
- **R3, the mesh source:** ROS-Industrial `universal_robot`, commit `39ad110d8f2e8f66856a201cca88aa7a7025e3eb`; the collision STLs (the visual meshes are DAE only); BSD-3-Clause; case 1 of the rule (copied, with `LICENSE` and `SOURCE.md`). Details in Step 0b. **Silhouette IoU of STL against DAE, lowest of 4 views per link** (recomputed 10 Dec): base 0.995, shoulder 0.995, upper arm 0.989, **forearm 0.969** (seen along the mesh's y axis), wrist 1 0.995, wrist 2 0.994, wrist 3 0.993.
- **R4, mask areas** (px, 20 scenes: min / median / max; run 4):

  | Part | `d405_0` | `d405_1` |
  |---|---|---|
  | robot | 26,167 / 34,944 / 41,233 | 39,462 / 47,986 / 73,061 |
  | lid | 2,536 / 12,996 / 21,296 | 19,331 / 20,662 / 21,225 |
  | base | 3,424 / 15,730 / 26,618 | 4,609 / 7,171 / 10,360 |
  | laptop | 21,706 / 28,255 / 34,755 | 23,940 / 28,234 / 30,082 |
  | table | 149,158 / 152,346 / 154,666 | 144,352 / 147,780 / 149,699 |
  | background | 88,028 / 93,837 / 97,547 | 63,492 / 83,117 / 90,705 |

**O42, checked with a render (10 Dec; by eye, placeholder side camera).** The render agrees with the Step 0a finding: the object SAM 3 misses at the side camera's bottom left is most likely the **shoulder and upper-arm housing**, not the base.
- In the render of episode 4's frame 0 the bottom left holds the shoulder (14,821 px) and the upper arm (27,377 px), with the base plate under them (4,002 px) and the gripper at the top (2,843 px). So shoulder and upper arm are 86 % of the robot's visible pixels, the base 8 %: leaving out `base` alone would not be enough.
- The real object has a light-blue cap. In the source's DAE files the shoulder, upper arm, forearm, wrist 1 and wrist 2 have a blue part (by material name); the base has none.
- Still (check): the camera is a placeholder. WP 3.3 decides which links to exclude per camera.

**The gripper's meshes are misplaced (O46; found 10 Dec in R2; WP 2.3, commit `2f78a23`; not changed here; fixed later the same day, see the O46 entry).** `bake_closed_gripper` writes each mesh geom's *compiled* pose into `robotiq_2f85_closed.xml`. That pose already contains the mesh's own frame, and MuJoCo applies the frame again when it loads the file.
- **Size:** the vertices sit 17-43 mm from Menagerie's (median per mesh; at most 76 mm). The mounting disk stands on edge (the stalk of R2).
- **Physics is not affected:** the gripper's collision geoms are five boxes, and its inertia comes from Menagerie.
- **A8 cannot see it:** it compares the numbers in the XML with Menagerie's, not the compiled scene.
- **Effect on the masks** (as is against the pose corrected in memory, 20 test scenes; median IoU, worst in brackets): `robot.gripper` 0.63 (0.60) main, 0.72 (0.53) side, 0.72 (0.07) wrist; `robot` 0.92 (0.88), 0.97 (0.95), 0.72 (0.07); `laptop`, through what the gripper hides, 0.99 (0.89), 1.00 (0.99), 0.97 (0.87).
- **C1-C8 pass with it:** none of them tests the gripper's shape.

**Deliberate-break checks (10 Dec; scratch script, each break applied, both WP 3.1 test files run, the source restored and checked by sha256):**

| Break | Caught by |
|---|---|
| 1 the OpenCV → MuJoCo axis flip removed | C1 (all three cameras); also C2, C4, C5, C8 and the new test |
| 2 cy counted from the bottom | C1, off-centre camera |
| 3 fx and fy swapped | C1, off-centre camera; also the pinhole test |
| 4 the attached camera frozen at its first pose | C2 |
| 5 one robot geom (the upper arm's mesh) mapped to background | C3 |
| 6 `laptop` built from `base` only | C3 |
| 7 the gripper's group-3 collision geoms drawn | C3; also the new test |
| 8 the forearm's mesh transform rotated by 180° | C6 |
| 9 the mesh geoms given mass | C7 |
| 10 `robot_links` also drops the excluded links from occlusion | C8 |
| 11 multisampling switched back on for the id image | the new test; also C3, whose reference is now unsampled |
| control: `laptop` by `np.isin` instead of `∣` (same behaviour) | **not caught** (21 passed), as it should be |

**Docs (10 Dec):** `docs/code/` (files, types, flows, testing, layout, deps, a page for `twin.ur5_meshes`); book chapter 04, "Cameras and rendering" (text only); `open_items_and_deviations.md` (O28, O42, O43, V9 updated; new O45, O46; the WP 3.1 table).

**Checks (10 Dec, after the docs):**
```text
$ python -m pytest tests/test_twin_*.py -q
440 passed in 102.78s (0:01:42)          (419 before WP 3.1 + 14 + 7)
$ python scripts/make_code_deps.py --check
docs/code/deps.md is up to date
$ python -m pytest tests/test_docs.py -q
24 passed in 0.28s
$ mkdocs build --strict
INFO    -  Documentation built in 2.53 seconds          (exit 0)
$ make -C docs/book                                     (TinyTeX; exit 0; 89 pages)
Overfull \hbox (3.86995pt too wide) in paragraph at lines 6--6   (figures/04_mujoco.tex, also at HEAD)
$ ruff check; ruff format --check                       (the new and changed files)
All checks passed!   7 files already formatted
```

**WP 4.3 (`docs/thesis/wp43_sam3_spec.md`, 4 Dec; replaces WP 4.3 in roadmap §5, now a one-line pointer): SAM 3 masks of the real first frames. Done (8 Dec): S1, S2, S3, S4 (bitwise), S6, S7 pass; S5 failed on the main camera's laptop (25 of 37, needed ≥ 34), accepted as failed by you, no run 2 (O44); R1-R5 reported; 11 deliberate breaks caught, the control not.** Step 0 and the frozen `configs/sam3_prompts.json` are commit `7cdba7d`; the rest is commit `e2f6f98`, pushed. The WP stopped at S5's failure as the rule says and continued after your decision (8 Dec).

**Step 0a, the environment (4 Dec):**
- **Python 3.12 without root:** none was installed; the existing `uv` (0.13.8) installed CPython 3.12.16 into `/data/moro/uv-python` (`UV_PYTHON_INSTALL_DIR`) and put a symlink `~/.local/bin/python3.12` there, as for 3.11. No new tool.
- **`/data/moro/envs/sam3`** (uv venv, Python 3.12.16): torch 2.10.0+cu128, torchvision 0.25.0+cu128, triton 3.6.0 from the cu128 index (SAM 3's README asks for exactly these); SAM 3 editable from **`external/sam3`, commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`** (17 Nov 2026), with its declared dependencies (timm 1.0.31, numpy 1.26.4, since SAM 3 requires numpy < 2, huggingface-hub 2.6.0, iopath, ftfy, regex, tqdm); plus three modules SAM 3 imports but does not declare: einops 0.8.2, pycocotools 2.0.11, psutil 7.2.2 (installed one at a time until the image model and the video predictor imported). torch was pinned in every install, so it stayed at 2.10.0.
- **The main environment is unchanged** (Python 3.11.18, torch 2.10.0+cu128, numpy 2.4.6; `import sam3` fails there; no site-package modified on 4 Dec).
- **Weights:** `facebook/sam3` (`config.json`, `sam3.pt`, 3,450,062,241 bytes, sha256 `9999e234…c8c9e` equal to its blob name) under `HF_HOME=/data/moro/cache/huggingface`, where the token from 1 Dec is. The first download (Hugging Face's Xet transfer) stalled at 361 MiB ("connection struggling"); plain HTTP (`HF_HUB_DISABLE_XET=1`) ran at about 10 MiB/s. **The stalled partial file `…/blobs/9999…ddac05cb.incomplete` (361 MiB) is still in the cache: my delete was blocked; remove it yourself.** `/data/moro/env.sh` sets `HF_HOME=/data/moro/hf` while the shell profile sets `/data/moro/cache/huggingface`; the runner will pass it explicitly (which one should `env.sh` hold? (check)). Home folder: 434 MB.
- **Precision:** float32 fails inside the model (a bf16 tensor meets a float32 layer); SAM 3's official example turns TF32 on and runs everything under bf16 autocast, which is what the runner will do (recorded in the config).
- **Smoke test** (episode 4, main camera, "laptop"): model load 5.3 s, 3.33 GiB of weights; 3.2 s for the first call, then 177-181 ms per image and prompt; peak 5.08 GiB allocated (5.29 GiB reserved) of the RTX 4070's 12 GB. The dev run below: median 0.39 s per image with 3-9 prompts, peak 5.21 GiB (5.76 reserved).

**Step 0b, the dev frames (laptop fitting-half episodes 4, 14, 24; duck, Push-T, cups episodes 0, 1, 2; all three cameras; excluded from every reported number).** Looked at first (contact sheets), then 3-9 candidate prompts per task with every instance above 0.05 kept (the processor's own 0.5 cut lowered). Local, gitignored: `laptop_data/other/sam3_dev/{task}/` (masks `.npz`, instances `.json`, one overlay sheet per image, filtered views `view_*.png`) and `laptop_data/other/sam3_dev/frozen/{task}_{camera}.png` (what the frozen config selects).

**Privacy finding: the side camera shows people.** Laptop episode 4 (a torso) and episode 14 (a seated person, face visible); duck, Push-T and cups: a person in all three dev episodes. The main and wrist cameras showed no one in the dev frames. So a laptop figure is possible only from a frame checked by eye; the book will use a main-camera frame.

1. **Which objects are visible** (frame 0):
   - **Laptop.** Main camera (`d405_0`): the base's bright cover with its dark frame, the lid nearly edge-on as a thin dark strip along the far edge, the arm (base column) and the gripper with its taped fingers over the lid's edge. Side camera (`d405_1`): the lid's outer face, large and black, with the base visible as a strip under it; the gripper and wrist at the top edge; the robot base cylinder at the bottom left. Wrist camera (`d435`): the taped fingers and the table edge only, **no laptop**.
   - **Duck.** Main: four duck toys on the left of the table, a wicker basket, the arm; side: three ducks (one cut by the edge), the basket; wrist: the basket's edge and the lab desk, no duck.
   - **Push-T.** Main and side: the black T-block and a red T outline on the table, the arm and gripper; wrist: the fingers, no block.
   - **Cups.** Main: four paper cups (three in a row, one in front); side: the same four plus a small cup on the desk behind; wrist: the lab desk with a cup on it, no task cup.
2. **Prompts that give the right instances:**
   - **Laptop, side:** "laptop" (0.98, one instance) and "laptop lid" (0.95-0.96, one instance). The lid mask lies inside the laptop mask (at most 3 px outside); laptop minus lid is 4,900-5,800 px (13 %), the visible base. "laptop base" is scattered (0.21-0.50, several pieces, one of them the whole laptop); "laptop screen" and "laptop keyboard" are weak.
   - **Laptop, main:** only the whole laptop: "laptop" masks it correctly but scores 0.07, 0.11, 0.49 ("open laptop", "laptop computer", "notebook computer" are no better: 0.06-0.61); "laptop screen" masks the base cover; "laptop lid" finds nothing on two of three frames. **Lid and base cannot be separated on the main camera, and the base has no prompt on any camera.**
   - **Robot:** "robot arm" returns the arm in 1-5 pieces, never as one instance; on the main camera every piece above 0.3 is robot (the column, the wrist with the gripper); on the side camera only the gripper and wrist at the top edge are found, **never the robot base cylinder** (also not with "robot base", "robotic arm", "industrial robot", "robot"); on the wrist camera the taped fingers, with spill onto the background. "gripper" and "robot gripper" find nothing anywhere.
   - **Duck:** "toy duck" (main 0.88-0.96, side 0.41-0.88) beats "rubber duck" (0.80-0.92 main, 0.26-0.82 side) and "duck". **Push-T:** "black T-shaped block" (main 0.96-0.97, side 0.89-0.91; the block, never the outline) beats "T-shaped block" (side 0.34-0.68). **Cups:** "cup" (main 0.91-0.94, side 0.92-0.97).
3. **Counts:** laptop 1 and lid 1 (side); laptop 1 (main); robot: a union of pieces (at least one); ducks 4 (main), 3 (side); T-block 1; cups 4 (main), **5 (side: the four plus the desk cup, in all three dev frames)**; wrist camera: 0 for every task object (report only).
4. **Thresholds** (rule fixed before choosing: halfway between the highest wrong and the lowest right instance on the dev frames, rounded to 0.05; 0.05 when no wrong instance is above the floor; union parts 0.3, the lowest score at which every piece was robot on the main and side cameras of all four tasks; wrist parts: the same part's threshold on the main camera, laptop: side):

   | Task | Camera | Part: prompt, mode, expected, min score (dev evidence: right / highest wrong) |
   |---|---|---|
   | laptop | main | robot: "robot arm", union, 0.3 (highest piece below 0.271); laptop: "laptop", 1, **0.05** (0.07-0.49 / none) |
   | laptop | side | robot: union 0.3 (partial); laptop: "laptop", 1, 0.60 (0.98 / 0.21); lid: "laptop lid", 1, 0.60 (0.95-0.96 / 0.21) |
   | laptop | wrist | robot: union 0.3; laptop: 0 at 0.60 (report only) |
   | duck | main / side | robot: union 0.3; duck: "toy duck", 4 at 0.65 (0.88-0.96 / 0.41) / 3 at 0.30 (0.41-0.88 / 0.20) |
   | Push-T | main / side | robot: union 0.3; t_block: "black T-shaped block", 1 at 0.55 (0.97 / 0.14; 0.89-0.91 / 0.21) |
   | cups | main / side | robot: union 0.3; cup: "cup", 4 at 0.50 (0.91-0.94 / 0.09) / 5 at 0.50 (0.92-0.97 / 0.12) |
   | duck, Push-T, cups | wrist | robot: union 0.3; the object: 0 (report only; cups: the desk cup passes, 0.91 and 0.88) |

**Frozen:** `configs/sam3_prompts.json` (4 Dec, with the dev evidence per part, the model, its checksum, the commit and the precision). With these settings no dev frame raises a flag. Frozen in commit `7cdba7d`; unchanged since.

**Your decisions after Step 0 (8 Dec; your "go" for item 3; also at the top of the spec and in `open_items_and_deviations.md`):**
- **Robot as one mask: agreed.** All "robot arm" pieces ≥ 0.3 merged into `robot`. The side camera never finds the robot base cylinder, so WP 3.3 renders only the links SAM 3 sees there (new O42).
- **No laptop-base prompt: agreed.** `laptop` on both cameras, `lid` on the side camera only, no derived base. WP 3.2 compares `laptop` with the rendered union of lid and base, `lid` with the rendered lid (new O43).
- **Five cups on the side camera: agreed.** The fifth is a background cup on the desk behind; the cups task's TaskConfig (proposal G1) must exclude it. Report only (new V33).
- **Main-camera laptop threshold 0.05: kept.** An S5 failure on `d405_0` is reported with its numbers; no retuning.
- **Clarifications:** S5 checks robot (at least one piece ≥ 0.3 after merging) and laptop (exactly one instance at the frozen threshold); the side camera's lid is report only (R5). Video smoke test: "laptop lid" on episode 4's `d405_1`; that camera shows a person, so the overlay strip stays local. `/data/moro/env.sh` now sets `HF_HOME=/data/moro/cache/huggingface` (was `/data/moro/hf`, an empty folder), as the shell profile does.

**How the criteria are evaluated (fixed 8 Dec, before the first GPU run; my reading where the spec leaves a detail open):**
- **Images:** the frames `laptop_data/other/g1_first_frames/{task}/ep{e:03d}_{camera}.png` (640×480 RGB): 1,470, of which 36 are dev frames, so the full run has **1,434** (laptop 111, duck 591, Push-T 441, cups 291). Every prompt of the task and camera in the frozen config, every instance above the processor floor 0.05 kept by the runner; the selection (top-k, union, thresholds) is done afterwards by the adapter, from the config.
- **S1:** the runner's environment report: `import sam3`, `torch.cuda.is_available()`, the Python, torch, torchvision and SAM 3 versions and the clone's commit; the checkpoint path that `huggingface_hub` resolves must lie under `/data/moro` and not under the home folder (`/home/moro`), and its blob name must equal the frozen sha256.
- **S4:** 20 non-dev laptop frames, episodes 0, 1, 2, 3, 5, 6, 7, 8, 9, 10 on `d405_0` and `d405_1`, run twice in two separate runner processes (two model loads). Criterion on the stored `MaskSet` parts: every part present in both runs, and every mask bitwise equal, or else IoU ≥ 0.999 for every mask (report which). The raw instances (count, score, mask) are compared and reported too.
- **S5:** per camera (`d405_0`, `d405_1`) and per part, on the 37 non-dev episodes: robot right = no `empty:robot` flag; laptop right = no `count_mismatch:laptop` flag (exactly one instance ≥ 0.05 on `d405_0`, ≥ 0.6 on `d405_1`). **Each of the four shares ≥ 90 %, i.e. at least 34 of 37.** The share of frames with both right is reported too.
- **S6:** the peak of `torch.cuda.max_memory_reserved()` in the runner process over the full run ≤ 10 GB (10·10⁹ bytes; allocated reported too). Time per image: wall time from loading the image to the last prompt's masks on the CPU (median, max); model load and total run time reported.

**Tests first (8 Dec), shown failing before any code** (`tests/test_twin_masks.py` S2, `tests/test_twin_sam3_masks.py` S3 with the stand-in runner `tests/fixtures/fake_sam3_runner.py`, S7 at the end of `tests/test_twin_compare.py`):
```text
E   ModuleNotFoundError: No module named 'twin.masks'
E   ModuleNotFoundError: No module named 'twin.masks'
E   ImportError: cannot import name 'silhouette_change' from 'twin.compare'
ERROR tests/test_twin_masks.py
ERROR tests/test_twin_sam3_masks.py
ERROR tests/test_twin_compare.py
3 errors in 0.12s
```
Then `src/twin/masks.py` (`MaskSet`, `.npz` + `index.json`), `scripts/sam3_runner.py` (SAM 3 environment only), `src/twin/sam3_masks.py` (the adapter) and `compare.silhouette_change` / `silhouette_change_distance`: **74 passed** (S2 19, S3 33, compare 22), later 75 with the streaming reader's test. The driver: `scripts/sam3_masks_run.py` (`env`, `s4`, `full`, `overlays`, `figure`, `video`); the video smoke test `scripts/sam3_video_smoke.py` (R4, below).

**Results on the GPU (8 Dec):**

| # | Result | Verdict |
|---|---|---|
| S1 | `import sam3` and CUDA (RTX 4070) in `/data/moro/envs/sam3`: Python 3.12.16, torch 2.10.0+cu128, torchvision 0.25.0+cu128, SAM 3 commit `31cb7e624e4fe95301b1be1d4e809111593d2e45` (clean); `HF_HOME=/data/moro/cache/huggingface`; checkpoint `…/models--facebook--sam3/blobs/9999e234…c8c9e`, the frozen sha256 | **pass** |
| S2 | 19 tests: round trip bit-exact, `bool[480, 640]` only, transposed mask rejected, rendered and SAM 3 sets compare part by part | **pass** |
| S3 | 33 tests against the stand-in runner (34 with the streaming reader) | **pass** |
| S4 | 20 frames (episodes 0-3, 5-10 × `d405_0`, `d405_1`) in two runner processes: all 50 stored parts and all 1,067 raw instances (counts, scores, masks) **bitwise equal**; peak 5.59 GB reserved each | **pass (bitwise)** |
| S5 | `d405_0`: robot 37/37, **laptop 25/37 (67.6 %)**; `d405_1`: robot 37/37, laptop 37/37; both right: 25/37 on `d405_0`, 37/37 on `d405_1` | **FAIL** (`d405_0` laptop); accepted as failed (you, 8 Dec; O44) |
| S6 | peak `max_memory_reserved` 7.08 GB (allocated 5.34 GB) ≤ 10 GB; time per image 0.217 s median (0.201-0.492; 2 prompts, 3 on the side camera), model load 5.05 s, 1,434 images in 367 s | **pass** |
| S7 | 5 tests on synthetic masks | **pass** |

**S5's failure, diagnosed (no rule or threshold changed; sheet local only, `laptop_data/other/sam3_masks/diagnosis/s5_main_laptop_failures.png`, main camera, no person visible):** the 12 failing frames are episodes 0, 1, 5, 15, 20, 28, 29, 30, 31, 32, 34, 37.
- **10 frames have more than one "laptop" instance ≥ 0.05**: the top-scoring one is the whole laptop (45-52k px, like the 40.5-55.5k px of the 25 right frames), and the extra ones are its pieces, 87-100 % inside it: the edge-on lid strip (7-14k px, episodes 0, 1, 5, 15, 20, 28, 29, 30) or the base (31-40k px, episodes 5, 32, 34). The top score is 0.06-0.51. The selection keeps the top instance, so the stored `laptop` mask of these frames is most likely the whole laptop (by eye on the sheet, check frame by frame), but the count rule (exactly one ≥ 0.05) fails.
- **2 frames (episodes 31, 37) have no "laptop" instance at all above the floor** (the runner keeps nothing ≤ 0.05).
- So on this camera 0.05 is both too low (pieces pass) and too high (two laptops are missed). The dev frames (4, 14, 24) had one instance each, at 0.07, 0.11, 0.49, and nothing else above the floor.

**Your decision on S5 (8 Dec; O44): accepted as failed, no run 2.** A new counting rule chosen after seeing these failures and tested on the same frames would be post-hoc tuning. The selection stays as it is: the top instance, with the `count_mismatch:laptop` flag. On record:
- 10 frames return nested laptop parts (the lid strip or the base, 87-100 % inside the top instance), and the kept top instance looks like the whole laptop (contact sheet, not frame by frame) (check);
- 2 frames (episodes 31 and 37) have no laptop on `d405_0`;
- how WP 3.2 treats `count_mismatch` masks and missing main-camera laptops will be fixed in the WP 3.2 spec before its first run.

**Report only (R1-R5):**
- **R1, right / frames** (rule: mode, expected, threshold; the passing counts and scores are in `laptop_data/other/sam3_masks/full/report.json`):
  - laptop: main robot 37/37, laptop 25/37; side robot 37/37, laptop 37/37 (0.957-0.984), lid 37/37 (0.93-0.961); wrist robot 36/37, laptop (expected 0) 35/37 (two frames with a laptop instance at 0.63-0.71).
  - duck: main robot 197/197, duck (4) 190/197 (7 with 3); side robot 197/197, duck (3) 163/197 (28 with 4, 6 with 2); wrist robot 0/197 (nothing ≥ 0.3, as on the dev frames), duck (0) 197/197.
  - Push-T: main robot 147/147, block 146/147; side robot 147/147, block 147/147; wrist robot 140/147, block (0) 147/147.
  - cups: main robot 97/97, cup (4) 97/97; **side robot 97/97, cup (5) 47/97: 50 frames have 6 cups ≥ 0.5** (V33); wrist robot 0/97, cup (0) 1/97 (the desk cup in 96).
  - Robot pieces per frame: 1-7; every union part's highest piece below 0.3 is 0.297-0.299.
- **What the robot pieces at 0.297-0.299 are (report only, 8 Dec, your question; timeboxed to 15 min, about 10 used; nothing changed).** One local sheet, `laptop_data/other/sam3_masks/diagnosis/robot_pieces_0297_0299.png`. It is local only: the side-camera frames show a person. The scores sit on bf16's grid: 0.2969 and 0.2988 are the two largest bf16 values below 0.3. Pieces in [0.29, 0.30) are spread evenly over the grid values (28-42 each), so "0.297-0.299 everywhere" reflects many pieces near 0.3, not a pile-up at the threshold. Pieces at 0.297-0.299, pooled over the four tasks:
  - **main camera, 34 pieces in 34 frames:** robot parts (the base joint, a link, the gripper, the wrist); 97 % of them lie more than half inside the kept union (median 97 % inside): sub-pieces of pieces already kept.
  - **side camera, 38 pieces in 36 frames:** robot parts at the top edge (gripper, wrist); median 99 % inside the kept union; one (Push-T episode 83, 62 % inside) runs along a pole or cable at the top left.
  - **wrist camera, 7 pieces in 7 frames:** the taped fingers and the gripper (robot), 71-100 % inside the kept union in 5 frames. In 2 frames nothing passed 0.3 (`empty:robot`): Push-T episode 27, whose 0.299 piece is the fingers and gripper, so the robot is missed just below the threshold; and duck episode 158, whose 0.297 piece is a thin strip along the top edge (rows 0-16), not identifiable on the sheet (check).
  - **Answer:** on the main and side cameras they are robot parts, almost all already covered by the kept pieces, so the threshold costs little there. On the wrist camera (report only) a robot just under 0.3 is lost in at least one frame.
- **R3:** as S6; 1,434 images, 62 MB of raw instances (every instance > 0.05, about 50 per image).
- **R5, lid vs base (side camera):** the lid is found in 37/37 frames and lies inside the laptop mask (0 px outside at the median, at most 3 px); laptop minus lid is 3,477-6,158 px (median 5,527), the visible base strip; the lid is 32,765-38,927 px. The main camera has no lid prompt (O43).
- **R2, overlays (8 Dec, local only, `laptop_data/other/sam3_masks/overlays/`, 93 MB):** one contact sheet per task and camera (12; a quarter-size tile per frame, flagged frames framed in red) and a gallery of the 408 flagged frames at half size (`failures/`). Flagged frames: laptop main 12, side 0, wrist 3; duck main 7, side 34, wrist 197 (robot empty everywhere); Push-T main 1, side 0, wrist 7; cups main 0, side 50, wrist 97. Not copied anywhere: the side camera shows people, and the other tasks' frames stay local (privacy rule). The overlay named in the book, the main camera of laptop episode 6 (robot 0.82, laptop 0.54, no flag), is `laptop_data/other/sam3_masks/figure/laptop_ep006_d405_0_rgb_overlay.png`, checked by eye: no person visible.
- **R4, the video smoke test (8 Dec; timeboxed to 2 h, about 10 min used):** SAM 3's video predictor (`scripts/sam3_video_smoke.py`, SAM 3's video example settings as is: one GPU, frames on the GPU, no extra autocast) on laptop episode 4's side camera, all 369 frames (decode indices 1490-1858 of `d405_1`'s video, extracted losslessly to PNG), the frozen prompt "laptop lid" on frame 0, propagated forward. **It ran without running out of memory:** model load 56.2 s, session start 4.0 s, prompt 20.1 s, propagation 76.2 s (0.21 s per frame), 156.5 s in all; peak 8.98 GB reserved (8.61 GB allocated) of the 12 GB card (1.7 GB held by the desktop). One object in every frame (reported probability 0.953 throughout). **By eye on the overlay strip (every 10th frame, quarter size; local only, `laptop_data/other/sam3_masks/video/ep004_d405_1_rgb/run/strip.png`, as the side camera shows a person): the lid mask follows the lid as it closes**: the open lid's outer face (frames 0-120), the lid tilting down under the gripper (about 130-220), then the closed lid (from about 250). The mask area falls smoothly from 37,681 px to 21,550 px (frame 219), then settles at about 24,000 px; the largest frame-to-frame change is 691 px. Whether the mask excludes the gripper where it covers the lid cannot be judged at quarter size (check). This supports WP 3.3's plan to read the lid angle per frame from the side camera; no number here is a criterion.

**Deliberate-break checks (8 Dec; scratch script, each break applied, the three test files run, the source restored):**

| Break | Caught by |
|---|---|
| 1 a transposed mask accepted | S2 `test_transposed_mask_is_rejected` |
| 2 selection keeps the lowest scores | S3 `test_selection_keeps_the_top_scores_above_the_threshold` |
| 3 dev frames counted in coverage | the dedicated `test_coverage_counts_right_frames_and_refuses_dev_frames` |
| 4 naming not sorted left to right | S3 `test_kept_instances_are_ordered_left_to_right…`, `test_to_maskset_…` (**not caught at first**: in both tests the score order happened to be the left-to-right order; the tests now use scores in another order, then caught) |
| 5 runner exit code ignored | S3 `test_runner_failures_raise_clear_errors` (no CUDA; exit 1 after valid output) |
| 6 `HF_HOME` under the home folder (the real S1 run with `--hf-home /home/moro/.cache/hf_wp43_break`) | S1: FAIL "hf_home … is under the home folder /home/moro; checkpoint_path is not set"; offline, so nothing was downloaded and the folder was not created |
| 7 silhouette change not from frame 0 (consecutive frames) | S7 `test_silhouette_change_is_measured_from_frame_0`, `…_bounded` |
| 8 a round trip that drops a part | S2 (three round-trip tests) |
| 9 `count_mismatch` only when too many pass | S3 (two tests) |
| 10 the runner may download (`HF_HUB_OFFLINE` not set) | S3 `test_run_makes_the_right_call…` |
| 11 S1's home check removed | S1's unit test (**not caught at first**: the "not under /data/moro" check still failed the path and the test's pattern "home" matched the path itself; the pattern is now the message "under the home folder", then caught) |
| control: IoU by logical sums (same behaviour) | **not caught** (74 passed), as it should be |

**A note on the full run's driver (8 Dec).** The SAM 3 run itself ran once (runner exit 0, `result.json` written at 20:03). The driver then started reading every instance into memory (about 50 masks of 0.3 MB per image, some 23 GB for 1,434 images; 17 GB free), so I stopped it before swapping. The adapter now separates the call (`call_sam3_runner`) from a streaming reader (`iter_sam3_output`), and the masks and report were rebuilt from the same raw files (`full --reuse`). No SAM 3 rerun; nothing in the config changed.

**Docs (8 Dec):**
- Book chapter 04: a new subsection "Masks of the real first frames (WP 4.3)": the format, the environment, what SAM 3 separates, the results table with S5's failure and your decision, the other tasks in numbers, the silhouette fallback, and privacy. No lab image (your decision): it names the local overlay's path instead. The inventory's model-weights row and the status table are updated.
- `docs/code/`: sections for `twin.masks` and `twin.sam3_masks`, the silhouette functions in `twin.compare`, "Running SAM 3", the three scripts, types, a call flow, layout, testing; two API pages; `make_code_deps.py` run.
- `open_items_and_deviations.md`: O12 resolved; O42, O43, O44, V33; the WP 4.3 table.
- The spec: your decisions after Step 0 at the top.

**Checks (8 Dec, after the docs):**
```text
$ python -m pytest tests/test_twin_*.py -q
419 passed in 89.78s (0:01:29)
$ python scripts/make_code_deps.py --check
docs/code/deps.md is up to date
$ python -m pytest tests/test_docs.py -q
24 passed in 0.25s
$ mkdocs build --strict
INFO    -  Documentation built in 2.40 seconds          (exit 0)
$ make -C docs/book                                     (TinyTeX; exit 0)
Overfull \hbox (3.86995pt too wide) in paragraph at lines 6--6   (figures/04_mujoco.tex, also at HEAD)
Output written on main.pdf (89 pages, 673690 bytes).
```
No undefined reference, no overfull vbox.

**The lab's answer to the 1 Dec request (not a WP; docs only, no code changed). Recorded 8 Dec.** Sources: a PDF from Yuheng Qiao (5 Dec) and a message from Sichao (8 Dec), as you passed them on; anything not yet confirmed is marked (check). Per request: `data_inventory.md` §4. Items: `open_items_and_deviations.md`.

| Topic | Lab answer | Where it went |
|---|---|---|
| Files (O24) | Policy checkpoint (iter 500), policy action statistics, Ctrl-World `stat.json` and the reward model **reported available on the lab's cluster, not yet transferred**. **The Ctrl-World 100k checkpoint is reported lost.** The lab offered to retrain it; you asked for the exact original recipe, its config and its episode list. Sichao's later message says the Cosmos checkpoint was not saved, which contradicts the PDF; you asked which one is missing, or both (check) | O24; inventory §4.1 |
| Policy config (F2) | Overwritten when training was resumed to iter 1000; same architecture per the lab (check), not byte-identical. Its sha256 will not match `configs/close.yaml`, and preflight stops on a mismatch (`preflight.py:151`, read, not run) | **new O39** |
| Split (O23) | The policy's held-out episodes are 6, 7, 14, 20, 26, 31, 32, 37, identical to `tasks.py` | O23 stays open for Ctrl-World and the reward model |
| Calibration (O28) | The cameras were never calibrated: no extrinsics, no hand-eye transform. Intrinsics requested on 8 Dec (`rs-enumerate-devices -c`) | O28; the extrinsics come from WP 3.3 fits |
| Sync (V28) | No hardware sync, no timestamps; cameras and robot state read one after another at about 20 Hz, tens of ms apart | V28; **new O40**: the camera-state time offset is an uncertain parameter in WP 3.3 |
| Controller | Recording: `servoJ` following the GELLO leader's joints; deployment: `servoL` | **new O41**: M1 was fitted on `servoJ` data, so M3 holds for the demos only; E4 needs `servoL` data or parameters |
| Ctrl-World retrained? | (follows from the files) | **new deviation** (`open_items_and_deviations.md` §2, "Lab answer"): if Ctrl-World is retrained, the audited model is not the one used in AWYI; pending the lab's confirmation |

**D405 order in the lab code (read 8 Dec): not settled.** The task: find the order in which the recording code opens the two D405s (`218622277783`, `130322272869`), to map them to `d405_0` and `d405_1`. The only code in `data_awyi/` that opens cameras by serial is `CameraManager.init_cameras` (`data_awyi/ur5_controller/get_pos_revised_class_movel.py:40-54`). It opens cameras in the insertion order of `camera_map`. With the map in `get_pos_revised_class.py:13-18`, that order would be `218622277783` (`side_1`), then `819612070593` (`side_2`, D435), then `130322272869` (`wrist_1`). The map in its own file (lines 14-20) has only `218622277783`. **This is not the laptop recorder.** It saves only the first camera (`primary_{i}.jpg`, lines 110-125) and drives with a SpaceMouse and `moveL` (lines 397-467). It also calls the second D405 a wrist camera, while the laptop's wrist camera is the D435. The keys `RealsenseD405-0_rgb` and `RealsenseD405-1_rgb` come from the GELLO recorder (`gello_data_collection_minimal`, named in `duck_0731/conversion_summary.json:3` and the Push-T and cups summaries). That recorder is not in `data_awyi/`. `data_process/convert_merged_duck_lerobot.py:48-52` only maps those keys to dataset names. So the mapping needs the lab (inventory §4.2, follow-ups).

**Report-only check (8 Dec, timeboxed to 20 min, took about 15; nothing changed).** Question: is the share of recorded-waypoint rows in the 30 Hz data consistent with a ~20 Hz loop (about 2/3)? Method, from two scratch scripts (not in the repo): consecutive rows of the joint backup, home rows left out. A row counts as a new recorded value when it differs from the row before. Resampling a 20 Hz loop to 30 Hz by holding values would give about 2/3; linear interpolation would give a period-3 pattern in the second differences.
- **Commanded joints: 11,715 of 11,779 row pairs change (99.5 %;** per episode 97.4-100 %). The few repeats are runs of 2-9 equal commands. The EEF action: 11,714.
- **Measured joints: 11,779 of 11,779 (100 %)**; the EEF state too.
- **No interpolation pattern:** the median \|second difference\| of the measured joints, by `frame_index` mod 3, varies by a factor of 1.14 per episode (median; 1.01-1.34; none above 1.5; the largest phase differs between episodes). The commanded joints give 1.12. Controls: a synthetic 20 Hz signal linearly interpolated to 30 Hz gives 1.96, native 30 Hz samples 1.00.
- **Answer: no, not consistent with 2/3.** Each row is most likely one loop iteration, with rows stamped 1/30 s apart. Then either the loop ran closer to 30 Hz than 20, or the data's time axis runs 1.5× too fast (check with the lab). The lab's duck conversion supports the one-row-per-iteration reading. It parses an ISO time from each raw `.pkl` file name, only checks that the times increase, and writes one row per `.pkl` at `FPS = 30` (`convert_merged_duck_lerobot.py:25, 79-87, 157-165, 244-255`). If the laptop's raw files are named the same way, the real step period can be measured from them (check). Not done here: anything that depends on the answer (the lag in ms, the controller fit, the policy's 15 Hz windows).

**Book:** chapter 04 (`docs/book/chapters/04_twin.tex`), where it states these facts: the inventory table of "The data the twin needs" (statistics, intrinsics, extrinsics, robot and controller, training episodes, the lab's checkpoints), a timing item in the dataset subsection, one paragraph in the controller section (`servoJ` vs `servoL`), and the cameras row of the status table. No people are named in the book. **One layout fix:** with the added text, Figure 5.4 (`twin:fig:theta`, `[h]`) floated onto the page of the `longtable` in "So how is the twin saved?". `longtable` leaves no room for such a float, so the page overflowed by 144 pt and the next figure was cut off at the page bottom. The figure block now sits before the bullet list it illustrates; its content is unchanged. Changing only the float specifier (`[htbp]`, `[tbp]`, `[!htbp]`, `[b]`) did not help.

**Checks (8 Dec):** `python -m pytest tests/test_docs.py -q` 24 passed; `mkdocs build --strict` exit 0, no warning; `make -C docs/book` (TinyTeX) 86 pages, no error, no undefined reference, no overfull vbox. The one overfull hbox (3.9 pt, `figures/04_mujoco.tex`) is also in the build at HEAD. The test suite was not run (no code changed).

 C5 corrected to 64-frame chunks on 4 Dec, `94e70fe`; replaces WP 3.4 in roadmap §4 and item 5 of §7a, now one-line pointers): identifiability of ψ and the controller model. Done (4 Dec): C1-C7 pass; R1-R6 reported. Chosen controller: M1, d = 2 frames, K = 0.2217. Two of the four main ψ parameters are invisible in demos (O37).** Items 1-2 of the spec's prompt (your decisions, Step 0) were committed by you in `806a86a`; items 3-5 are commit `c40a55b` (pushed).

**Your decisions carried in (2 Dec, spec §0; also in `open_items_and_deviations.md`):**
- **O36, servo yield:** kp and kv unchanged; Part B measures the real arm's deviation during contact (R5), you decide afterwards.
- **O35, gripper bake:** keep 229/255; revisit only if WP 3.3's silhouettes show the 6.4 mm gap. The tape in E4 is a lab question.
- **O33, falling shut near closed: a new parameter θ_snap in ψ.** Below θ_snap a closing torque frictionloss + m g l_c (placeholder) acts on the lid; θ_snap = 0 means none. Prior U[0°, 20°] (placeholder); default 0, so WP 2.3's defaults stay. A draw's hold condition applies on [θ_snap, θ₀]. Not a drawn θ_hold,min (that only raises the friction). Lab question: does the T430's lid snap shut?

**Step 0 (before any test of this WP): fitting-half episodes 5, 17, 33, commanded vs measured joints and FK TCP** (joint backup; command home rows hidden). Plots in `outputs/wp34_62/step0/` (gitignored): `ep{005,017,033}_whole.png` (the whole episode, 64-frame chunk starts, the WP 6.3 descent), `ep{…}_zoom.png` (two chunk boundaries and the descent, per joint: the command, the command shifted by 6 frames, the measured joints and the twin's converted command of WP 6.1), `speed_check.png` (wrist-1 speed around its maximum; histograms of measured joint speeds over the fitting half). Numbers from a scratch script (velocity cross-correlation, speeds), not a fit.

1. **How the measured joint approaches the delayed command: smoothly, like a delay plus a first-order lag.** No overshoot or ringing in any joint of the three episodes; after a command step the measured joint closes the gap fast at first, then slower (e.g. w2 in episode 33, frames 112-125). No rate limit: the measured speed is a smoothed copy of a jagged command speed (command 0-60 deg/s with one-frame spikes of 78 and 129 deg/s; measured up to 37 deg/s there), and over the fitting half the measured speeds have a smooth tail with no pile-up (wrist 1 up to 53.4 deg/s, elbow 46.0). No steps: every frame moves. The *command* itself is a staircase (updated every few frames, irregularly) with occasional one-frame spikes of 0.05-0.1° (pan, w2, w3) that the arm filters out.
2. **The delay looks constant, about 4 frames.** Peak of the velocity cross-correlation, per joint (pan, lift, elbow, w1, w2, w3): episode 5: 2.3, 5.0, 4.3, 4.4, 4.1, 2.6; episode 17: 3.4, 3.9, 4.6, 4.6, 4.6, 3.4; episode 33: 4.5, 4.0, 3.9, 4.1, 4.6, 5.2 frames. The joints that move a lot (lift, elbow, w1, w2) give 3.9-5.0; pan and w3 move little (correlation 0.45-0.65) and scatter more. In 64-frame windows (the joint with the most motion): 3.4-6.4 frames, mostly 4.0-5.0. WP 6.1's best plain shift (6 frames) fits about 4 frames of delay plus the smoothing's own lag on ramps ((1 − K)/K frames for the model of §2.1).
3. **Chunk boundaries: nothing in the recorded commands** (the demos are teleoperated; the 64-frame chunks are the twin's). **The twin's converted command steps** on each chunk's first frame (WP 6.1's anchor effect): 0.55-3.3° (largest joint) against the measured anchor, where the recorded command moves 0.35-0.53° per frame (median; p95 0.97-1.31°, max 1.9-4.3°). That step is what the controller meets in deployment (R4).
4. **Nothing visibly changes during the descent or at contact**: the measured joints keep following the delayed command (by eye; R5 measures the residual).

**Verdict: the traces stay within the models of §2.1** (delay + first-order lag; no overshoot, no rate limit, no varying delay beyond the estimator's scatter), so I continued without stopping.

**Your answers of 4 Dec (asked before any test, because the spec contradicted C2):**
1. **The spec contradicted itself:** Part C removes `PhysicsParams.controller_lag_frames`, while §0 and C2 keep every WP 2.3 test unchanged, and `test_controller_lag_is_not_used_by_the_scene` sets that field. Decided: remove the field and that one test. **It is the only WP 2.3 test removed**: it only checked that the removed field was unused; C6 now covers the delay in the session. Every other WP 2.3 test is unchanged and passes (27).
2. **θ_snap enters the prior as an opt-in**: `ParamPrior(cfg)` stays WP 2.3's prior bit for bit; `ParamPrior(cfg, snap=True)` also draws θ_snap (its last draw) with the friction factor and the hold test on [θ_snap, θ₀] when θ_snap > 0. Part A and Step 5.1 use it; **Θ for verdicts (T7, WP 5.1) must use snap=True** (in `ParamPrior`'s docstring and O33). Your addition: a test that Part A's S4 actually runs with snap draws (θ_snap > 10°). Drawing it always would have failed A6 (a draw with θ_snap > 15° snaps shut from 15°) and changed the prior-range test.
3. Geometry ranges: θ₀ ±5°, laptop yaw ±10° (hinge setback and height ±1 cm).
4. Stage only; you commit.

**Fixed before the first fit (4 Dec, my choices, in `open_items_and_deviations.md` §2 as Review):** the controller is fitted and evaluated on frames [11, L − 3] of each episode, the same frames for every model. A look at the start of the 40 demos (not a fit): frame 0's measured TCP sits 3.9 mm (median) off frame 1, the first command (frame 1) lands 25 mm ahead of the arm, and the arm starts moving at frame 2-3, so the first frames answer commands the model cannot see. At θ_snap = 0 the hold range stays WP 2.3's [θ_hold,min, θ₀] (literally [0, θ₀] would change the default prior's friction by 2.6 %).

**Tests written first, shown failing:** `tests/test_twin_scene_snap.py` 10 failed (no `theta_snap`, `snap_torque`, `hold_range_low`, `snap=`); `tests/test_twin_controller.py`, `tests/test_twin_session.py`, `tests/test_twin_sensitivity.py` failed at collection (`ImportError: cannot import name 'controller'` / `'sensitivity' from 'twin'`). The C1 digests (sha256 of qpos/qvel of WP 2.3's default scripted close and of the first seed-4 prior draw's close, and of the 50 seed-3 prior draws) were recorded from WP 2.3's code before any change. No test criterion was changed after a run. One reading of my own was settled while writing (not after a run): the C1 "released at 10°" counts the reset's 0.5 s settle as part of the 2 s.

**Acceptance (spec §4, fixed before the first run):**

| # | Criterion | Result |
|---|---|---|
| C1 | default ψ = WP 2.3 bitwise; θ_snap = 15°: released at 10° ≤ 1° within 2 s; released at 20° holds (1e-6 m) | the three sha256 digests equal; the torque never acts at θ_snap = 0 although the lid reaches −0.0014°; −0.63° at 2 s (snap active in every frame); 0 m in 5 s: **passes** |
| C2 | all WP 2.3 tests pass unchanged | 27 passed (the one removed test above); A1-A10 print the same numbers as on 2 Dec: **passes** |
| C3 | two runs give bitwise-equal matrices and sweeps | test: serial = pool of 2 on a reduced plan; full Part A: digest `9005ee1c…` with 26, 7 and 1 workers: **passes** |
| C4 | synthetic recovery: d exact; K ± 0.05, shared and per joint | real commands of the fitting half, 24 cases (d 0, 3, 6, 10 × K 0.3, 0.6, 1.0 shared; × 3 per-joint vectors), noise 1e-4 rad: d exact in all, largest K error 1.3e-3; on a synthetic staircase 6.9e-4: **passes** |
| C5 | 192 frames in three 64-frame chunks = at once, bitwise | equal for 5 (d, K) settings, and equal to the batch `simulate`: **passes** |
| C6 | no controller or M0 d = 0 = the current session bitwise; d = 6 lags the arm by exactly 6 frames in free space | qpos, qvel equal; the scene's arm vs the commands, max joint error per shift 0..10: 0.0169 … 0.00267, **0.000179** (6), 0.00303 … rad: **passes** |
| C7 | chosen model: calibration median ≤ 1.61 mm and p95 ≤ 5 mm | **M1: median 0.542 mm, p95 2.41 mm** (max 8.84): **passes** |

Also tested: M0 with d = 6 on WP 6.1's frames reproduces WP 6.1's lag errors pair for pair (≤ 1e-12 m; median 1.6108 mm); the split test (calibration joints set to NaN: the fit is unchanged); the stored config equals a fresh fit; the lid-mass column of a lid in free fall matches the analytic d θ / d ln m (−1.032° vs −1.026° at frame 1, −4.040° vs −3.985° at frame 2).

**R1, the identifiability table** (`scripts/twin_sensitivity.py`; `outputs/wp34_62/sensitivity/table.md`, `report.json`, two plots). Largest |Δθ(t)| over the 5-point sweep, degrees; base displacement < 2 mm unless given. S4 stops at S1's frame 70 (146 frames); the default lid ends at −0.001, 0.24, −0.16 and 9.48° in S1-S4.

| Column (range) | S1 | S2 | S3 | S4 | Verdict |
|---|---|---|---|---|---|
| hinge frictionloss (0.53-2.65 N m) | 0.76 | 0.67 | **2.28** | 9.56 | visible in demos (S3 only) |
| hinge damping (0.01-1 N m s/rad) | 0.16 | 0.11 | 0.49 | 0.16 | **invisible** |
| μ finger-lid (0.2-1.0) | **1.07** | 0.09 | **3.61**, base 20.3 mm | 1.07 | visible in demos |
| μ base-table (0.3-0.9) | 0.08 | 0.04 | 0.26, base 1.2 mm | 0.08 | **invisible** |
| lid mass (0.35-0.65 kg) | 0.13 | 0.30 | 0.19 | 0.21 | invisible |
| lid COM fraction (0.4-0.6) | 0.08 | 0.11 | 0.19 | 0.08 | invisible |
| base mass (1.5-3 kg) | 0.05 | 0.03 | 0.15 | 0.05 | invisible |
| θ_snap (0-20°) | **19.8** | **19.1** | **18.6** | 19.8 | visible in demos |
| θ₀ (±5°, geometry) | 5.06 | 5.06 | 6.57, base 74.7 mm | 5.06 | visible |
| hinge setback (±1 cm) | 1.67 | 1.09 | 2.10 | 1.67 | visible |
| hinge height (±1 cm) | 3.52 | 3.06 | 4.05 | 3.52 | visible |
| laptop yaw (±10°) | 0.12 | 0.11 | 0.11 | 0.12 | invisible |

- **No confounded pair** (no |cosine| ≥ 0.95 at the default and in 8 of 10 draws). Local column norms (stacked S1-S3, deg per unit ln p, default / median of the draws): hinge friction 4.96 / 17.3, damping 0.62 / 3.08, μ finger-lid 7.56 / 13.7, μ base-table 0.72 / 1.02, lid mass 4.73 / 17.0, lid COM 3.13 / 19.0, base mass 0.62 / 3.02, θ_snap 0 / 91.2. Condition number: default ∞ (θ_snap's column is exactly 0 at θ_snap = 0), **16.8 without it**; draws median 360 (92-8.0e4).
- Local and global disagree as expected: lid mass and COM have local norms like the hinge friction's, but over their prior ranges they move θ by ≤ 0.3°.
- New O37: hinge damping and μ base-table, two of the proposal's four main parameters, are invisible in demos; the twin relies on the prior and abstention there. The draws' θ_snap: 9.9, 5.6, 14.1, 18.6, 5.4, 5.5, 12.8, 1.1, 8.2, 7.3° (seed 20261204).

**R2, synthetic recovery** of the three visible ψ (hinge friction, μ finger-lid, θ_snap) from θ(t) of S1-S3, 5 targets, 500 random draws plus a pattern-search refine (report only): **2 of 5 within 0.5°** (0.446°, 0.450°); the others stopped at 1.87°, 0.85°, 0.77° with the hinge friction 3.0, 2.9 and 1.4 times the target; θ_snap within 2.5 % and μ finger-lid within 12 % in all five. The refine stopped at its smallest step (about 10 iterations, cap 40): local minima along the weakly visible hinge friction, not identifiability (the true ψ reproduces each target exactly). Not tuned after the run; new O38 for Step 5.1's method.

**R3, the real fit** (`scripts/fit_twin_controller.py --write-config`; `configs/twin_controller.json`; `outputs/wp34_62/controller/report.json`). Fitting half (20 episodes, 5,766 frames), calibration half (20, 5,653 frames), frames [11, L − 3]:

| Model | d | K | Calibration median / p95 / max (mm) | Frame 1 of a chunk / others (median) | Fitting half median / p95 |
|---|---|---|---|---|---|
| M0 | 5 | 1 | 1.757 / 4.53 / 18.8 | 1.645 / 1.760 | 1.816 / 4.46 |
| **M1** | **2** | **0.2217** | **0.542 / 2.41 / 8.84** | 0.573 / 0.542 | 0.567 / 2.51 |
| M2 | 2 | 0.299, 0.2216, 0.2217, 0.2211, 0.2289, 0.3195 | 0.552 / 2.37 / 8.85 | 0.587 / 0.551 | 0.577 / 2.50 |

- **Chosen: M1** (the lowest median; M2 is 0.010 mm worse on the calibration half, and also on the fitting half by TCP median, since the fit minimises the joint error). Not M2, so no deviation item for the form.
- Per joint (M1, calibration, |q̂ − q_meas| median / p95 / max in degrees): pan 0.003 / 0.086 / 0.56, lift 0.036 / 0.20 / 0.94, elbow 0.052 / 0.25 / 0.96, wrist 1 0.069 / 0.37 / 1.50, wrist 2 0.008 / 0.10 / 0.44, wrist 3 0.005 / 0.094 / 0.88.
- M0's best delay by the joint error is 5 frames (WP 6.1's 6 came from the median TCP error); on its own frames M0 with d = 6 gives WP 6.1's 1.61 mm exactly. M1's ramp lag, d + (1 − K)/K = 5.5 frames, is why a plain shift of 5-6 frames was the best shift.
- Step 0's start-up step (first command 25 mm ahead; the arm moves from frame 2-3, closing about a quarter of the gap per frame) already pointed at d ≈ 1-2, K ≈ 0.26.

**R4, end to end** (calibration half; recorded actions → the policy's 10-D windows → `ActionsToJoints`, rollout-aligned 64-frame chunks with the measured anchor → the controller with its state carried → vs the measured joints; 4,984 frames): **M1: median 0.566 mm, p95 1.96, max 5.48** (frame 1 of a chunk 0.567, others 0.566); without the controller stage 11.8 / 24.3 / 40.2 mm; M0 with d = 6: 1.48 / 4.91 / 15.0 mm. This is M3 as the twin meets it in deployment.

**R5 (V29, O36; indicative only: the residual mixes contact with model error).** M1's TCP residual per frame, all 40 episodes, the WP 6.3 descent segment found in 36:
- **The residual does not grow in the descent:** median of the per-episode medians 0.47 mm in the descent vs 0.70 mm in the free frames; only episodes 0 (0.54 vs 0.52) and 4 (0.53 vs 0.44) are higher in the descent. Per-episode maximum: descent median 1.70 mm (max 4.07), free median 4.92 mm. The frame of the largest descent residual is unrelated to the side-camera onset (median 30 frames before it, range −84 to +78). V29 answered: no.
- **Episodes 4, 14, 24, contact by eye → closed lid** (WP 2.3 Step 0b): real residual median 0.46 / 0.51 / 0.51 mm, max 3.41 / 1.13 / 1.49 mm (before contact 0.49 / 0.58 / 0.43 mm). The twin's yield in its replays (recomputed): median 0.15 / 0.12 / 0.14 mm, max 0.63 / 2.26 / 2.94 mm at 23.7 / 31.9 / 60.6 N. Plot: `outputs/wp34_62/controller/r5_residual_eps_4_14_24.png`. **O36 is your decision (kp, kv).**

**R6, Part A wall time** (lab PC, i7-14700): with 26 worker processes 44.7 s in all (scenarios 0.4 s, global sweep 244 runs 3.4 s, local 748 runs 7.8 s, recovery 33.1 s); with one process the sweep and local take 28.9 s and 79.0 s. One scene run (compile 52 ms, settle, 116-146 frames) is about 0.15 s. The fit script takes 6.4 s (R4 included).

**Deliberate-break checks** (each applied to the source, the targeted tests run with `python -B` and `PYTHONDONTWRITEBYTECODE=1` after removing `src/twin/__pycache__`, then restored; sha256 checked; scratch script, not in the repo):

| Break | Caught by |
|---|---|
| delay off by one in `ControllerModel.step` | C5, C6 (6 failed) |
| delay off by one in the fit (`_sse`) | C4 synthetic and real (the data come from the test's own reference) |
| K applied to the command instead of the gap | C4 synthetic and real |
| controller state reset at every chunk | C5 (4 of 5 settings; d = 0 with K = 1 has no state) |
| M0 through the lag formula instead of an exact shift | M0 exact-shift test, C6 (bitwise) |
| calibration half used for fitting | the split test |
| snap torque sign flipped | C1 (released at 10°) |
| snap active at θ_snap = 0 | C1 (never applied at 0; WP 2.3 digests) |
| hold range ignores θ_snap | the hold-range test |
| sensitivity on the wrong output (TCP height instead of the lid) | the analytic lid-mass column |
| global sweep replaced by the local measure in the classification | the threshold test |
| snap prior silently off in Part A's draws (your addition) | the S4 snap-draw test, the draws test |
| **control:** the lag written as q − K (q − u), bitwise the same | **not caught** (18 passed) |

**Checks (4 Dec, final):** twin subset **361 passed** (323 − 1 removed + 39 new: snap 10, controller 16, session 2, sensitivity 11); docs 24 passed; `make_code_deps.py` rerun (`--check` up to date); `mkdocs build --strict` no warning; book 85 pages, no error or undefined reference, the same 10 box warnings; `ruff check` and `ruff format --check` clean on the new and changed files.

Docs: `docs/code/` (`files.md`: `twin.scene` updated, `twin.controller` and `twin.sensitivity` new, `twin.session`, three scripts; `types.md`, `flows.md` (the chunk flow with the controller; a new Part A / fit section), `layout.md`, `testing.md`, `deps.md`, API pages `twin.controller`, `twin.sensitivity`), `mkdocs.yml`; `open_items_and_deviations.md` (O33, O36, V29, V31 updated; new O37, O38; the WP 3.4 + 6.2 table in §2); book chapter 04 (θ_snap, the controller stage, the identifiability table, the session, the status table) and chapter 06 (seven decisions of 2 and 4 Dec); `configs/twin_laptop_scene.json` (`physics.theta_snap`, `prior.theta_snap`), `configs/twin_controller.json` (new, written by the fit script).

**WP 2.3: the laptop scene (milestone T3), `docs/thesis/wp23_scene_spec.md` (replaces the roadmap's WP 2.3). Done (2 Dec): A1-A10 pass, A7 on the frame set you decided; R1-R3 reported. H1 had the laptop turned the wrong way; Step 0b caught it before any test.** Staged as one commit (after the WP 6.3 fix, `90bc362`); not pushed.

Step 0a is the WP 6.3 fix (the next entry, committed by you as `90bc362`). The roadmap's old WP 2.3 section is now a one-line pointer to the spec. Step 0b (before any WP 2.3 test or model code) looked at fitting-half episodes 4, 14 and 24 in the main (`d405_0`), side (`d405_1`) and wrist (`d435`) cameras at four moments: frame 1, the WP 6.3 descent start, the first finger-lid contact by eye, and the closed lid (the WP 6.3 lowest frame). The spec's criteria were not touched. Frames in `outputs/wp23/step0/` (gitignored):
- `ep004_sheet.png`, `ep014_sheet.png`, `ep024_sheet.png`: 3 cameras × 4 moments; the single frames as `ep{e}_{camera}_{moment}_f{frame}.png`;
- `crop_main_ep{004,014,024}.png`: the main camera around the contact, every 2nd frame (the contact evidence); `crop_side_ep004.png`;
- `strip_main_ep004.png` (the lid closing, main camera, frames 120-222) and `strip_side_ep*.png`;
- `scratch_scripts/` (frame extraction by exact decode index, the TCP at the contact frames).

| Episode | Descent start (WP 6.3) | Contact by eye | Closed lid (lowest) | TCP height at contact | Side-camera onset (WP 6.3) |
|---|---|---|---|---|---|
| 4 | frame 75 (TCP 248 mm) | 120 ± 4 | 219 (35 mm) | 183 mm | 142 (22 frames after contact) |
| 14 | 47 (237 mm) | 78 ± 4 | 155 (29 mm) | 180 mm | 104 (26 after) |
| 24 | 126 (154 mm) | 124 ± 4 | 193 (31 mm) | 157 mm | 143 (19 after) |

How the contact was judged: the main camera sees the open lid almost edge-on, as a thin dark line. Contact is the first frame where the taped fingertips meet that line with no gap left. The lid's outer face starts to show above the line 4-8 frames later, as the lid turns. In episode 24 the WP 6.3 descent start *is* the contact: the TCP came down to about 157 mm, paused, then pushed (WP 6.3's "two events" open problem).

**Answers (qualitative; no number read by eye is a measurement):**

- **Q1, does the front face the robot? No. The hinge is on the robot's side; the front (keyboard edge) faces away from the robot, toward the main camera.**
  - Main camera (it looks toward the robot base, which stands behind the laptop): as the lid closes, its dark outer face grows from the far edge, next to the robot, toward the camera (`strip_main_ep004.png`). That far edge stays fixed, so the hinge is there.
  - The T430's rear battery bulge lies along that same edge, at the red tape corner mark on the table (side camera). In the main camera the red mark is at the far, robot-side edge.
  - The side camera stands next to the robot base (bottom left of its image) and sees the lid's outer face, with the logos. The main camera sees under the open lid onto the base.
  - The TCP data agree: after contact the TCP moves 18-42 mm *away* from the robot (distance from the base axis 400 → 430, 387 → 417, 366 → 381 mm). With the hinge on the robot side, the closing lid's surface swings outward; the fingers ride it outward while they slide along the lid toward the hinge.
- **Q2, the lid angle at frame 1: about 45° (35-55°) by eye. Not a measurement; stays a placeholder.** The side view is too oblique to read ±10° directly; I tried reading the corners off a gridded frame, and the closed and open edges gave inconsistent scales. Two indirect cues, each resting on assumptions:
  - the TCP heights at contact (183, 180, 157 mm). If the fingertips meet the lid's top edge (the wrist camera shows the lid's edge just beyond the fingertips at contact), they give 44-47° (episodes 4, 14) and 35-37° (episode 24), with a hinge height of 22-30 mm and a lid length of 222-232 mm (placeholders);
  - the main camera sees the lid nearly edge-on at frame 1 (episodes 4, 14), so the lid's plane is near that camera's line of sight. Its elevation is not known (no calibration, O28). With the D405's nominal field of view (check), the closed laptop's shape in the image suggests 60-70°. **This disagrees with the first cue**, and I cannot resolve it here; WP 3.2 measures it.
  - The start angle differs between episodes: episode 24's contact is about 25 mm lower.
- **Q3, the finger closing direction: along the hinge line.** In the main camera the two taped fingertips sit side by side, left and right of a central seam (`crop_main_ep014.png`), and the 2F-85's two linkages spread left and right, parallel to the edge-on lid, which runs along the hinge. In the wrist camera at contact, the lid's top edge runs parallel to the line joining the two fingers. So `gripper_yaw` puts the finger-closing axis parallel to the hinge line; the two tips meet the lid side by side along it.
- **Q4, what touches the lid: the fingertip ends, wrapped in yellow tape.** The tape covers the ends of the closed fingers, in a few frayed layers (wrist camera in every frame; the main-camera crops). The pad faces (pressed together, taped shut), the outer finger faces, the gripper body, the mount and the wrist camera do not touch the lid in these three episodes. At contact the tool is tilted 1.5-5° from vertical (FK), so the tips touch near the lower edge of their end faces. The contact pair for ψ is tape on the lid's matte outer face (O32).
- **Q5, does the battery raise the rear? The battery is visible; the tilt is not measurable by eye.** A cylindrical bulge runs along the whole rear bottom edge, below the hinge (side camera; a protruding 9-cell battery (check)), so the rear rests on it. No gap under the front is visible from these angles, and a tilt of a few degrees could not be seen. β stays a placeholder (about 2°).
- **Q6, anything that contradicts the spec:**
  1. **H1's orientation (Q1).** The placement rule of spec §1 (forward axis = descent yaw − 180°) does not hold. With the hinge on the robot side, the forward axis (hinge → front) points away from the robot. That is roughly the descent direction (fit-half circular mean 160.3°) or the line from the robot base to the laptop (about 192° at the fit-half median closed-lid point). The two differ by 32°, and by eye I cannot tell which is closer (the operator's descent may have a sideways component).
  2. **Where the fingers end on the closed lid.** If the contact is at the top edge (Q2, first cue), the closed-lid TCP point is 0.17-0.20 m from the hinge (about 80-90 % of the lid length), not at half the lid depth as the spec's placement rule says. If the start angle is larger (second cue), it is nearer the middle. In the main camera at the closed lid the fingertips sit at about 60 % of the lid's image depth from the hinge edge, and perspective makes the true fraction larger.
  3. **The base's top is bright, not a black keyboard.** Under the open lid the main camera sees a pale-blue and white rectangle with a dark border and white patches at the two front corners (check with the lab: a sheet or cover on the keyboard?). It does not change the scene as specified, unless it is a plate of some thickness between lid and base (check). It matters for rendering (WP 3.1).
  4. Not seen in these three episodes: the laptop taped down or on a mat (it stands on the bare wooden table; the red tape marks the outline of its rear-left corner); the base sliding (the battery stays at the red corner mark from frame 1 to the closed lid); a second contact.
  5. The WP 6.3 side-camera onset comes 19-26 frames after the contact by eye, consistent with its region's known lag.

**H1 does not hold.** Its start angle (45-55°) is compatible with what I saw, but its orientation is reversed: the front faces away from the robot and the lid leans away from it. So the fingers move *away* from the hinge horizontally (while they slide toward it along the lid); H1's "the fingers move toward the hinge, so the lid leans toward the robot" is wrong. Fit-half numbers recomputed for H1 (17 descents found): descent start (−364, −95, 239) mm, closed-lid TCP point (−394, −83) mm, `z_lowest` 31.3 mm, horizontal shift 33 mm, 9.8° from vertical, descent yaw circular mean 160.3° (std 13.0°, n = 16).

**Decisions after Step 0b (you, 2 Dec; all placeholders, `source: placeholder` in the config; also in `open_items_and_deviations.md`, O2, O31 and the WP 2.3 table):**
1. Forward axis (hinge → front) = the fit-half circular-mean descent yaw, **160.3°**. The 192° base-to-laptop direction is not used, except for a second, report-only run of the R1 replays; their results must not choose between the two.
2. The closed-lid TCP point (−0.394, −0.083 m) lies on the lid's centre line at **f · L from the hinge, f = cos θ₀ + s/L** (s = 33 mm, the fit-half horizontal shift; ≈ 0.86 with the defaults), computed from the config values, not hard-coded. New test: the scripted path meets the lid's top edge within 5 mm at θ₀.
3. Start lid angle **θ₀ = 45°**. The nominal D405 field of view is not used for anything.
4. Gripper yaw: the fingers close **along the hinge line**.
5. O2 gets a lab question: the bright cover on the base's top. The deviations record that H1 had the orientation reversed and that Step 0b caught it before any test.

**Menagerie (2 Dec).** `external/mujoco_menagerie` (gitignored, sparse) is at commit **`79a68d43c43bf2a2b281495be4c0fe7759506db2`** (27 Nov 2026). Copied unchanged to `src/twin/assets/robotiq_2f85/`: `2f85.xml`, the 8 meshes (`assets/*.stl`, 3.2 MB), `LICENSE` (BSD-2-Clause, ROS-Industrial 2013); sha256 identical to the clone; nothing else. Checked with MuJoCo 4.0.1 on that copy (scratch, before any test):
- ctrl 229 (the measured closed position) gives a driver angle of 0.7203 rad (the spec's 0.8 · 229/255 ≈ 0.72), but the two pads are then **6.4 mm apart**; they touch only at ctrl 255 (−0.03 mm, driver 0.78 rad). The real taped fingers touch at 228-230, so Menagerie's actuator map does not match the real position at closure (the spec's "(check)").
- The lowest collision point of the closed gripper is the pad tip, 173.7 mm from the model's root (173.5 mm at ctrl 255). With the TCP at the fingertip (0.18 m) the mount offset would be about **6 mm**, not the expected ~20 mm (if the root is the mount face; to confirm in the bake).

**Dry-friction creep (spec §4), measured first, before any scene or prior code** (scratch model: a fixed base tilted by β = 2°, the lid as a 0.5 kg box with l_c = 0.111 m on a hinge with `frictionloss` and damping 0.1; `implicitfast`, elliptic cones, timestep 1/480 s; MuJoCo 4.0.1). Hold requirement of the default geometry: max over [15°, 45°] of m g l_c |cos(θ − β)| = **0.5305 N·m** (at 15°). Motion of the lid's top edge over 5 s after a 0.5 s settle (A2 allows 1e-6 m):

| Setting | Creep in 5 s |
|---|---|
| MuJoCo defaults, frictionloss 1.0, 1.2 or 1.5 × the requirement | **59-104 mm** (the same at 1.2 and 1.5 ×: it comes from the soft friction constraint, not from the limit) |
| `solreffriction` 0.004 s | 11-15 mm |
| `solimpfriction` 0.99-0.9999 (dmin) | 0.05-7 mm |
| **`noslip_iterations` 10 or 100** | **0 (bitwise)**, at 45° and at 15° |

So `noslip_iterations` acts on joint `frictionloss` in 4.0.1 (the spec's check). Above the limit, noslip still lets the lid slip, but it holds a little beyond it, and more so at larger angles (gravity torque / frictionloss at which the lid still held for 2 s): up to 1.01 at 15°, 1.05 at 45°, 1.10 at 60°; at 1.2 and above it always fell (e.g. 1.25 at 15°: 56° in 2 s). No measurable cost on this small model (1.4 µs per step with or without). Not yet checked: the full scene with contacts.

**Your answers (2 Dec, after the creep report):**
- **Creep remedy:** `noslip_iterations = 10`, a recorded numerical setting; the scene and `ParamPrior` are built on it. `ParamPrior` keeps the analytic hold test, which is conservative relative to the simulator (the simulator holds 1-10 % beyond it). noslip also acts on contact friction, so the scripted close reports how far the finger contact slides along the lid (the real fingers slide), and A1's base-displacement criterion guards against the lid or the base being dragged. R3 reports the wall time per 32-frame chunk with and without noslip.
- **A6, start angle:** the "moves" half (≤ 0.8 × the requirement, > 1° within 2 s) starts at θ_hold,min = 15°, where the requirement binds; at θ₀ = 45° the gravity torque is only 0.75 × the requirement, so a 0.8 × draw holds there by physics. The "holds" half is A2 from the reset state as written, plus the same 5 s hold check at 15° (stricter).
- **Scripted path:** the spec's §6 path was over-determined (start over the top-edge point, 10° from vertical, and the closed-lid end point together): from over the top edge at 10° it passes 11.4 mm beyond the edge at the edge's height, so the fingers would miss the lid. Now one straight line through the top edge at θ₀ and the closed-lid point (f · L, `z_lowest`), extended up to 238 mm; its angle follows from θ₀, f and `z_lowest` (11.0° from vertical with the defaults; it starts 12.6 mm behind the edge), 3.5 s. Since the path passes through the top edge by construction, the geometric 5 mm test is replaced by a simulated one: in the scripted close, the first finger-lid contact occurs within 5 mm of the lid's top edge, and the lid has not moved before it (A1's causality part).
- **Not asked, kept as the spec says (my reading):** the gripper is baked at ctrl 229 (driver 0.72 rad), so the pads stay 6.4 mm apart; the tape's thickness is not modelled (§1's decision row, not §2.2's "thickened by the tape").

WP 6.1 is closed with one failed threshold, accepted on 1 Dec (V14). Phase 1 (WP 1.1 to WP 1.5), WP D.1, D.2 and WP 2.2 are closed (WP 2.2 committed as `ebdfe82`); the WP 1.1 Windows checks are listed under open problems. The data onboarding (`9d6bfcc`) and WP 6.1 (`86edbd9`) are pushed. The first CI run after the push of D.1 and D.2 was not visible from here (`gh` is not installed): check it in the Actions tab (O15, V18, V19).

**Implementation (2 Dec, after your answers).** `configs/twin_laptop_scene.json` (every leaf: value, unit, source, item; derived values computed in code: base thickness, f, the default hinge friction, the battery height, the timestep, the mount offset); `twin.scene` (config, records, hold condition, placement, `LaptopScene`, `ParamPrior`, `scripted_close`, `replay_measured_joints`); `twin.gripper` and `scripts/make_twin_gripper_mjcf.py` (the bake, `src/twin/assets/robotiq_2f85_closed.xml`); `probe_feasible`/`propose_probes` with `scene` (`TABLE_COLLISION`); `scripts/twin_scripted_close.py`, `scripts/twin_replay_demos.py`.
- Default ψ: hinge frictionloss 1.5 × 0.5305 = 0.796 N·m, damping 0.1 N·m·s/rad, lid 0.5 kg with its COM at 0.5 L, base 2.0 kg, μ finger-lid 0.6, μ base-table 0.6 (all placeholders). Friction by geom priority (gripper 2, laptop 1, table 0; MuJoCo 4.0.1 uses the higher priority's friction and the maximum at equal priority, checked).
- **Numerical settings chosen (recorded in the config, not part of ψ):** 30 Hz × 16 substeps (1/480 s); `implicitfast`; elliptic cones; `impratio` 1; **`noslip_iterations` 10, `noslip_tolerance` 0**; contact solref (0.005 s, 1), solimp (0.9, 0.95, 0.001, 0.5, 2); hinge armature 1e-4 kg·m²; arm: armature 0.5 kg·m², **position servo kp 5000 N·m/rad plus a velocity servo kv 100 N·m·s/rad on the feed-forward velocity**, gravity compensation on the six links and the gripper; settle 0.5 s after a 1 mm drop; `filterparent` disabled, so only the explicit `<exclude>` keeps lid and base apart.
- **Gripper bake:** driver 0.7203 rad at 229/255, pads 6.41 mm apart; Menagerie's root is the mount face (lowest base_mount-mesh point at z = 0.000 mm); lowest fingertip 173.69 mm from it, on the tool axis; **mount offset 6.31 mm**; mass 1.053 kg; gripper yaw 19.0° about the tool axis.

**Tests written first, shown failing:** `tests/test_twin_scene.py` collection failed (`ImportError: cannot import name 'gripper' from 'twin'`). Before implementing, I changed one of my test checks: A8's "lowest fingertip at TCP + tip offset" compared 3D points, but the lowest part is a face; it now compares along the tool axis and checks separately that the face's centroid lies on the axis. First implementation run: 21 passed, 6 failed:
- three bugs in my tests (the path test read frame 1 as the start; A1's causality measured the lid against the requested θ₀ instead of the settled start; the reset test allowed 0.1°, but the reset's 1 mm drop turns the lid 0.35°, V32), and one MuJoCo API slip (`body_gravcomp`); fixed in the tests, no criterion touched;
- A2 (4.7e-6 m) and A6 (8.3e-6 m at 1.2 ×): a lid creep left by noslip. It did not depend on hinge damping, integrator, iterations (10-200) or the friction margin (the same at 3 ×); MuJoCo's default `noslip_tolerance` (1e-6) stopped noslip early: 1e-12 left 4e-10 m, **0 leaves 1.7e-18 m**. Chosen: tolerance 0 (numerical, recorded);
- A7: episode 24 touches the placeholder lid before its descent start; asked; you decided the frame set (below).

**Creep in the full scene, added to the table above** (draw 7 of the A2 seed, frictionloss 1.064 × the requirement; default ψ): `noslip_tolerance` 1e-6 (default): 4.2e-6 rad/s, A2 motion 4.7e-6 m (default ψ 1.9e-7 m); 1e-12: 4.3e-10 m; **0: 1.7e-18 m** (default ψ 3.5e-18 m).

**Acceptance (spec §7, fixed before the first run; twin subset 323 passed):**

| # | Criterion | Result |
|---|---|---|
| A1 | final lid ≤ 2°; base ≤ 5 mm, ≤ 2°; penetration ≤ 2 mm; lid ≤ 0.1° before contact; first contact ≤ 5 mm from the top edge (added 2 Dec) | −0.001°; 0.009 mm, 0.0001°; 0.121 mm; 0 (bitwise); 0.03 mm; lid and base never touch: **passes** |
| A2 | every body ≤ 1e-6 m in 5 s, default ψ + 20 draws | 1.4e-17 m: **passes** |
| A3 | bitwise qpos, qvel in the same and a fresh process | equal: **passes** |
| A4 | 200 draws: no NaN/Inf or instability; penetration ≤ 2 mm; lid ≤ 10 rad/s; base ≤ 1 m/s | none; 0.276 mm; 1.93 rad/s; 0.122 m/s: **passes**. Report only: 200/200 close (≤ 2°) |
| A5 | 1/960 s: final ≤ 0.5°, matched frames ≤ 1° | 0.0068°, 0.22°: **passes** |
| A6 | ≥ 1.2 × passes A2 (and holds 5 s at 15°); ≤ 0.8 × moves > 1° in 2 s from 15° (5 draws × 4 factors) | 1.2 × and 3 ×: 0 at θ₀ and at 15°; 0.5 × and 0.8 ×: 15.1-15.3° (to closed): **passes** |
| A7 | episodes 4, 14, 24, frames before the descent start and before the twin's first contact: median ≤ 0.5 mm, max ≤ 2 mm | n 225: median 0.078 mm, max 1.01 mm (ep 4: 74 frames, 0.086 / 0.41; ep 14: 46, 0.109 / 0.78; ep 24: 105, 0.066 / 1.01): **passes** |
| A8 | baked = Menagerie at rest ≤ 0.1 mm; lowest fingertip at TCP + tip offset ≤ 0.1 mm | 6.1e-7 mm; 3.3e-7 mm along the axis (1.4e-14 mm off it): **passes** |
| A9 | 1 cm below the table → `TABLE_COLLISION`; 1 cm above → feasible; only the lid → feasible | as stated (the lid path does penetrate the lid): **passes** |
| A10 | flag on exactly the frames outside the band; rollout bitwise equal | frames 5, 6, 7, 9, 20 (228/255 inside, 227/255 outside); qpos, qvel and the gripper geoms equal: **passes** |

**Your decision on A7 (2 Dec):** the frames before the descent start and before the twin's first laptop contact, as the spec's "no laptop contact" intended. All frames before the descent start would fail (n 245, max 2.94 mm in episode 24's contact frames). Report only, as you asked: those 20 contact frames have a TCP error median 0.30 mm, max 2.94 mm, with a finger-lid force up to 60.6 N; kp and kv unchanged (O36).

**Scripted close (default ψ, `scripts/twin_scripted_close.py`):** 116 frames (101 moving, 15 held), 11.96° from vertical; settled start 44.647°. The finger contact slides 43.3 mm along the lid (222.0 → 178.7 mm from the hinge) while the TCP moves 32.6 mm horizontally, so noslip does not glue the fingers. Report only, servo under load (80 contact frames): TCP error median 0.074 mm, max 0.83 mm; finger-lid force median 2.6 N, max 41.8 N; free frames ≤ 0.041 mm. 26 PNG frames in `outputs/wp23/scripted_close/` (cameras `overview`, `side_approx`, hand-placed).

**R1 (report only, `scripts/twin_replay_demos.py`; measured joints, each laptop placed from its own WP 6.3 descent, default ψ, θ₀ 45°):**

| Episode | Final lid (min) | Twin's first contact / by eye / side-camera onset | TCP at the lowest frame: twin / `z_lowest` | Base | Penetration | In contact: TCP error max; force max; slide |
|---|---|---|---|---|---|---|
| 4 (173.1°) | 0.74° (0.74°) | 119 / 120 / 142 | 35.5 / 35.3 mm | 0.00 mm | 0.054 mm | 0.63 mm; 23.7 N; 45.7 mm |
| 14 (148.1°) | −0.40° (−0.64°) | 75 / 78 / 104 | 30.7 / 28.8 mm | 0.01 mm | 0.072 mm | 2.26 mm; 31.9 N; 48.6 mm |
| 24 (177.2°) | −0.40° (−0.65°) | **107** / 124 / 143 | 31.2 / 30.5 mm | 0.03 mm | 0.113 mm | 2.94 mm; 60.6 N; 42.4 mm |

- The lid closes in all three. Episode 24's early contact is a placeholder-geometry finding (O31): the placeholder top edge sits at 186.9 mm, the real contact was at 157 mm (frame 124), so that lid started lower than 45°.
- Episode 14's real TCP goes 1.9 mm below the twin's closed lid (28.8 vs 30.7 mm): the servo is blocked there (O36). Negative lid angles: the joint limit is soft under 30-60 N (V31).
- **Second run, forward axis 192° (report only; not used to choose):** episodes 4 and 14 change little (final 0.76° and −0.40°; contact frames unchanged). Episode 24: the base is dragged **44.8 mm** and turned 0.50°, the contact slides only 3.9 mm, the force reaches 82.6 N, TCP error up to 3.76 mm.
- 140 PNG frames in `outputs/wp23/replay/`.

**R2:** prior rejection rate 0 of 1000 draws: the hinge friction is drawn as a factor ≥ 1 of each draw's own requirement, so the analytic test never rejects (it does when the factor range goes below 1; tested).

**R3 (lab PC CPU, Intel i7-14700, one thread; 32-frame chunks of the scripted close, 3 runs, 9 chunks):** with noslip (10, tolerance 0) **27.4 ms** per chunk (21.3-33.1); without noslip 24.4 ms (19.9-27.5): noslip costs about 12 %. Θ needs K · M runs per chunk. **Note (4 Dec, WP 3.4 + 6.2): 32 frames is half a policy chunk** (32 actions at 15 Hz = 64 frames at 30 Hz). Timed to confirm (`scripts/twin_scripted_close.py --chunk 64 --repeats 9`, frames 0-63 of the scripted close, 9 runs): **48.7 ms per 64-frame chunk** with noslip (48.2-49.0), 45.1 ms without; the same day 32-frame chunks gave 27.0 ms (21.0-32.5), as on 2 Dec. Frames 0-63 hold 28 contact frames; a 64-frame chunk in contact throughout would be about 2 × 33 ms ≈ 66 ms (estimated from the 32-frame maximum, not timed). The script's default is now 64.

**Deliberate-break checks** (each applied to `src/twin/scene.py`, the targeted tests run with `python -B` and `PYTHONDONTWRITEBYTECODE=1` after removing `src/twin/__pycache__`, then restored; sha256 checked):

| Break | Caught by |
|---|---|
| no gravcomp (arm and gripper) | A7 |
| hinge frictionloss 0.5 × the requirement | A2 |
| hinge axis sign flipped | A1 |
| lid-base exclude removed | A1, **only through the added "lid and base never touch" check**: without it, A1's numbers and A4 still pass (the lid then rests on the base by contact) |
| tip offset +1 cm in the mount | A8 |
| servo targets zero-order hold | A7 |
| table filter that also counts the lid | A9 |
| gripper flag off by one frame | A10 |
| a commanded opening that moves the pads 1 mm | A10 (through the added gripper-geometry comparison; the pads are massless) |
| noslip off (added) | A2 |
| noslip tolerance back to 1e-6 (added) | A2 |
| no velocity feed-forward (added) | A7 |
| **control:** the same zeros spelled out | **not caught** (28 passed) |

**Checks (2 Dec, final):** twin subset 323 passed (292 + 6 for the WP 6.3 fix + 28 for WP 2.3 − 3 placeholder tests replaced); docs 24 passed; `mkdocs build --strict` no warning; `make_code_deps.py --check` up to date; book 83 pages, no error or undefined reference, the same 10 box warnings; `ruff check` and `ruff format --check` clean on the new and changed files.

Docs: `docs/code/` (`files.md`: `twin.scene` rewritten, `twin.gripper` new, `twin.probes`, three scripts; `types.md`, `flows.md`, `layout.md`, `testing.md`, `deps.md`, API page `twin.gripper`), `mkdocs.yml`; `open_items_and_deviations.md` (O2, O27, O31, O32 updated; new O33-O36, V30-V32; the WP 2.3 table in §2); roadmap §3 (WP 2.3 replaced by a pointer to the spec); book chapters 04 (the scene, rewritten) and 06 (six decisions of 2 Dec).

**WP 6.3 fix: circular statistics of the descent yaw (`wp23_scene_spec.md` Step 0a). Done (2 Dec).** Committed as `90bc362` (by you), before WP 2.3's commit.
- `twin.lid_descent.circular_stats` (new): mean = atan2(mean sin, mean cos) in (−180°, 180°], std = sqrt(−2 ln R), R the length of the average unit vector; median, min and max of the yaws unwrapped to the mean ± 180° (my choice: the spec fixes only the mean and std; the keys stay the same). `group_stats` (new, the pooling that was inline in `run_lid_geometry`) uses it for `CIRCULAR_KEYS` = {`descent_yaw_deg`}; every other quantity stays linear.
- Test first: yaws (179, −179, 177, −177) must give 180° ± 0.01° and std ≈ 2° (exactly 2.24°). Shown failing twice: first on the missing names; then, with the old linear pooling moved unchanged into `group_stats`, on the linear mean (`assert 180.0 <= 0.01`: the mean was 0.0). Six tests added (30 in the file), including the wiring through `run_lid_geometry` and `--restat`.
- `scripts/laptop_geometry_from_demos.py --restat` recomputed `outputs/wp63/geometry.json`'s statistics from `episodes.csv`, without re-running the detection; it refuses if any linear statistic differs from the stored one. Result (the rest of the file identical apart from a note):

  | Group | n | Mean, linear → circular | Std, linear → circular | R |
  |---|---|---|---|---|
  | all | 34 | 137.35° → **158.66°** | 81.78° → **15.17°** | 0.966 |
  | fit | 16 | 137.82° → **160.34°** | 85.63° → **12.97°** | 0.975 |
  | calibration | 18 | 136.93° → **157.14°** | 80.70° → **16.75°** | 0.958 |

  These match the values computed by hand after run 2 (159°, std 15°; fit 13°, calibration 17°). The old file is not kept in the repo (outputs are gitignored).
- Checks: `tests/test_twin_lid_descent.py` 30 passed; twin subset 298 passed (292 + 6); ruff clean.

**WP 6.3: laptop placement from the robot's descent onto the lid (roadmap §7a; O2, O31, O32). Closed (1 Dec) after run 2, as timeboxed: run 1 failed both criteria; run 2 passes the one criterion left (the descent found in 36 of 40). No hinge estimate.** One commit with Step 0, not pushed.

History in one line: the spec fitted an arc around the hinge (fixed contact point); the real paths showed the fingers sliding, so you re-scoped to option 1 (no arc); run 1 failed both criteria; your decisions after run 1 dropped the hinge model and made the camera report only; run 2 closes the WP.

Step 0 recorded your V14 decision (no code). Before writing the tests I looked at the measured TCP paths (FK of the joint backup, home rows out) to check that the contact segment is identifiable, as you asked: the TCP path is not an arc around the hinge, because the fingers slide along the lid (Decisions, the WP 6.3 entry). You chose option 1. The exploration (all 40 episodes, scratch scripts, before any criterion was set):
- The contact segment is clear in time: after a near-horizontal approach (TCP height about 235-260 mm) the TCP descends from a median 219 mm (145-260) to a lowest point of median 31 mm (24-49), then rises. Taken from the frame of maximum x to the lowest point: 120-255 mm of path, frames 54-247.
- That descent is close to a straight line: 0.9-8.2 mm RMS from the best line (median about 3 mm), 5-22° from vertical (median 11°). Its direction changes by a median of 7° (p90 15°, max 26°) between the first and last third. With a contact point fixed at 232 mm from the hinge, the same 188 mm drop would sweep about 54° of lid angle and turn the path by about 36°.
- An unconstrained circle fit gives radii from 55 to 1,176 mm, and centres and axes that scatter by hundreds of mm between episodes: no consistent hinge.
- The main and side cameras (episodes 0 and 22, frames sampled during the push) show why: the closed fingers touch the lid's top edge when the descent starts and end near the middle of the closed lid. The fingers slide along the lid, so the TCP-to-hinge distance shrinks during the push; the operator's command sets the path, not the hinge.
- Consequence: the hinge axis, the radius and the start angle cannot be fitted from the TCP path alone. What the path does give: the contact timing, the TCP point at the start of the push (on the open lid, near its top edge by eye), and the TCP height with the lid closed (lid top + finger geometry).

**WP 6.3 re-scoped (you, 1 Dec: option 1).** Pass criteria and assumptions, **fixed on 1 Dec before the first run on the real data** (only the exploration above had looked at the real paths; nothing on the heights already seen):

| Criterion | Value |
|---|---|
| Synthetic recovery (`tests/test_twin_lid_push.py`, renamed `test_twin_lid_descent.py` for run 2) | contact start and end within 3 frames, closed TCP height within 0.5 mm, push direction within 1° (noise-free, tool tilted 3°); with 1 mm noise per coordinate: 4 frames, 1 mm, 3°. Model from the true contact points: exact (1e-9). From the detected segment: start lid angle within 1.5°, hinge position along the push within 5 mm, axis within 1° (noise-free); 3°, 8 mm, 3° with noise. Side-camera onset within 0-2 frames of the first lid motion, none from a brightness step |
| Real data: contact segment found | in ≥ 35 of 40 episodes |
| Real data: side-camera offset | onset found and within ±10 frames (±0.33 s) of the path's contact start in ≥ 35 of 40 episodes |
| Everything else (heights, model estimates, spreads) | report only |

Rules and assumptions, also fixed before the run (`twin.lid_push`, renamed `twin.lid_descent` for run 2):
- **Contact segment:** the TCP path (FK of the measured joints, home rows out) smoothed over 5 frames; velocity over ±3 frames. A frame is *descending* if it moves at ≥ 15 mm/s within 45° of straight down, *paused* below 15 mm/s. The segment ends at the lowest smoothed point and reaches back over descending and paused frames (leading pauses trimmed). Its end is the first frame within 2 mm of the lowest smoothed height; the closed TCP height is the median over that plateau. Found if the drop is ≥ 50 mm over ≥ 10 frames.
- **Push direction:** the horizontal part of the TCP chord from contact start to end, between 5-frame means (the first 5 frames of the segment, 5 frames centred on its end); the hinge axis is horizontal and perpendicular to it (your rule).
- **Model (labelled as a model estimate, not a measurement):** the lid's outer surface turns about the hinge axis; the push starts at its top edge; hinge-to-edge length = PSREF depth 232.0 mm; closed thickness 29.85 mm (PSREF 29.8-29.9); hinge axis 20 mm above the table (base thickness, assumed (check)); table top at z = 0 in B (the robot base stands on the table top without a plate, assumed (check), O2); TCP at the fingertips (tip offset 0; the lab note gives only the 0.18 m setting (check)). Sensitivity: depth, hinge height, table height and tip offset each ±1 cm; plus the start taken at the side-camera onset.
- **Side camera:** `d405_1`, region x 200-360, y 220-340 px (the lower half of the open lid, away from the top edge where the gripper arrives and from the background where people walk). The video is streamed once (system ffmpeg, gray crop, one number per frame kept): mean absolute change against a reference frame 30 frames before the path's contact start, brightness mean removed. Threshold = max(3 × the largest change of the 10 frames after the reference, 2 gray levels); onset = first frame above it for 3 frames.
- **Plots** (fixed): episodes 0 (calibration), 2 (fit), 7 (fit, eval).
- **Changed before the real run, after the first synthetic test run** (the criteria above unchanged):
  - the push direction first joined two single frames; with 1 mm noise it was 3.7° off (criterion 3°). It now joins 5-frame means;
  - my first synthetic push drove the lid angle linearly from 65°, so its first frames moved mostly sideways along the arc and the 45° rule found the start 9 frames late. The default synthetic push is now operator-driven, as the cameras show for the lab data: the fingertip moves on a straight line from the lid's top edge to its end point on the closed lid, and the lid follows. The lid-driven push stays as a test of the rule's known limit (a shallow start is cut where the descent steepens; the side camera measures it);
  - two test assumptions of mine were wrong: the end-to-end camera offset ignored that the path start may be off by up to 3 frames, and a flat path is rejected as "no descending frame", not by the drop rule (a separate 3 cm dip now tests that).

Tests: written first, collection **failed** (`ImportError: cannot import name 'lid_push'`); now **38 passed**; twin subset **306 passed** (268 + 38); ruff clean. Sensitivity check (each break reverted): 10 breaks; three were first **missed** (the tip-offset sign, the camera offset's sign, leading pauses kept) and now each has its own test (a 1 cm tip offset, an episode with 3 cm of descent in the air, a pause before the push). A stale-bytecode effect first made the check look better than it was (a restored file with the same size and second kept its compiled break); the check now runs without bytecode.

**First real run (1 Dec), `scripts/laptop_geometry_from_demos.py`, 5 s, exit 1. Both criteria FAILED; reported, nothing changed:**

| Criterion | Result |
|---|---|
| Contact segment found in ≥ 35 of 40 | **11 of 40: FAILED.** 28 episodes: "no descending frame before the lowest point"; episode 2: drop 45 mm < 50 mm |
| Side-camera onset within ±10 frames of the path start in ≥ 35 of 40 | **0 of 40: FAILED.** On the 11 found: onset 17-86 frames after the path start, median 65 (2.2 s) |

Diagnosis after the run (episodes 0, 4, 6, 22; no rule changed):
- **The bottom of the push is a sharp V, without a dwell.** The TCP reaches its lowest point and rises at once. There the ±3-frame velocity points sideways or up (76-124° from vertical, 22-29 mm/s), so those frames are neither descending nor paused and the backward walk stops at the lowest point. My synthetic push always dwelt 20 frames on the closed lid, so the tests never saw this: a design error of mine, not a property of the data.
- **The descent starts in the air.** Side camera, episode 4: at frame 75 (the path's start, TCP 248 mm) the gripper is above the lid; it reaches the lid's top edge at about frame 120-125 (TCP about 190 mm); the lid has visibly moved by frame 140. The TCP path shows no kink at contact (the height falls almost linearly from frame 80 to 215). So the path's push start is not the contact, and the model's "push starts at the top edge" does not hold at the path start (episode 3 even starts above the lid's reach).
- **My camera region lags the lid.** It covers the lower half of the lid, which is uniformly dark, so it changes little until the lid has turned: the onset in episode 4 (frame 142) is about 15-20 frames after the contact seen by eye.
- On the 11 episodes found (not representative): closed TCP height median 31.1 mm (26.3-38.8); closed-lid gap +1.3 mm median under the stated assumptions; push 10° from vertical, 3.0 mm RMS from a straight line. The model numbers rest on a start point in the air and are not meaningful.

Outputs of run 1 were overwritten by run 2 (run 1's console output is kept in this entry).

**Changes for run 2, your decisions after run 1 (recorded here before run 2):**
- **End rule:** the segment now reaches back from the *last descending frame before the lowest point*, not from the lowest point. A synthetic close without a hold at the bottom (the lab data's V) was added first and **failed** under the run-1 rule ("no descending frame before the lowest point", the real data's reason).
- **Name:** the path cannot show contact, so the segment is the **descent segment** in code, outputs and docs. The module was renamed `twin.lid_push` → `twin.lid_descent` (`detect_descent`, `DescentSegment`, `tests/test_twin_lid_descent.py`; plots `descent_ep*.png`).
- **Dropped:** the start lid angle and the hinge estimate (and their ±1 cm sensitivity). Kept: descent start and end points, the closed-lid TCP height and position, the consistency check against the T430 thickness, the spread over episodes and split halves.
- **Side camera:** report only. The criterion is now only "descent found in ≥ 35 of 40" (unchanged).
- **Closed-lid height:** on a V-shaped bottom the plateau median (`z_closed`, as fixed) sits up to the 2 mm band high, since the plateau takes in both sides of the V (seen on the new synthetic test: +1.7 to +2.4 mm, also +2.3 mm without noise). Added `z_lowest`, the lowest raw TCP height on the plateau (exact on noise-free joints), and the closed-lid check uses it; both are reported. The check's sensitivity is now: table height ±1 cm, tip offset ±1 cm, thickness 29.8 / 29.9 mm.
- Tests: 24 (the hinge-model tests removed, the V test added). Sensitivity check: 10 breaks, all caught, including the run-1 end rule; the control (a change with the same behaviour) is not caught.

**Run 2 (1 Dec), the last run, `scripts/laptop_geometry_from_demos.py`, 5 s, exit 0:**

| Criterion | Result |
|---|---|
| Descent found in ≥ 35 of 40 | **36 of 40: passes.** Not found: episode 2 (drop 45 mm < 50 mm); episodes 7, 9, 34 (drops of 8-11 mm: the backward walk stopped part-way down, at a frame moving more than 45° from vertical) |
| Side camera (report only) | onset in all 36; onset − descent start: median 56 frames (1.9 s), range −6 to 86; 33 of 36 above 38 frames |

Measured on the 36 episodes (mm, B frame; fit half n = 17, calibration half n = 19):

| Quantity | Median | Spread | Fit / calibration median |
|---|---|---|---|
| Lowest TCP height, lid closed (`z_lowest`) | 30.9 | 23.6-49.1, std 5.8 | 31.3 / 30.0 |
| Plateau median height (`z_closed`) | 31.6 | 24.1-49.8 | 32.1 / 30.8 |
| **Closed-lid gap**, fingertip − (table + T430 thickness) | **+1.0** | −6.2 to +19.3 | +1.4 / +0.1 |
| TCP with the lid closed, x / y | −400 / −82 | std 27 / 16; range 102 / 72 | −394 / −83; −403 / −78 |
| Descent start x / y / z | −366 / −92 / 238 | std 21 / 19 / 31 | |
| Drop; duration | 204; 3.5 s | 87-231; 1.4-5.2 s | |
| From vertical; RMS from a straight line | 9.7°; 2.9 | 1.3-19°; 1.4-5.7 | |
| Horizontal direction (yaw) | circular mean 159° | circular std 15° (fit 13°, calibration 17°) | |

Reading the numbers:
- **Closed-lid check (consistency, not a measurement):** with the table top at z = 0 in B (robot base on the table, no plate) and the TCP at the fingertips, the fingertip on the closed lid sits 1.0 mm (median) above the T430's 29.85 mm. Each assumption moves the gap 1:1: ±1 cm of table height or tip offset gives ∓10 mm; the PSREF thickness range only ±0.05 mm. So the median is consistent with the assumptions, and also with any combination of table height and tip offset that sums to about +1 mm (they cannot be separated from this check). Five episodes sit above 38 mm (0: 41.4, 1: 39.3, 6: 49.1, 19: 38.9, 21: 39.3): the lowest point is not always on a fully closed, flat lid (pressed at the raised rear? the battery tilt? (check)).
- **Placement variability (upper bound):** the closed-lid TCP point varies by std 27 mm in x and 16 mm in y. That mixes where the laptop stood with where on the lid the fingers ended, so the laptop's own placement varies by less (check with the camera, WP 3.3).
- **The descent start is not one physical event.** In most episodes it is the start of the descent through the air (TCP about 238 mm); in some it is a sideways jog part-way down (episode 0: 148 mm, frame 150, where the walk back stopped). Episode 0's camera onset is 4 frames later, so that jog may be the contact, but the data cannot confirm it.
- **Side camera (report only):** the gap reflects mostly the descent through the air (1.5-2 s), plus the region's lag: it covers the lid's uniformly dark lower half, which changes little until the lid has turned (about 15-20 frames late in episode 4 by eye).
- **Known reporting issue, fixed on 2 Dec (WP 6.3 fix, entry above):** `geometry.json`'s statistics of `descent_yaw_deg` were linear and wrapped at ±180° (mean 137°, std 82° were artefacts). The circular values above were computed from `episodes.csv` after the run; `geometry.json` now holds them. Two episodes (22, 25) have a horizontal shift below 10 mm, so their direction is noisy.
- Plots: `outputs/wp63/descent_ep000.png` (episodes 2 and 7, fixed before run 1, were not found), `placement_top_view.png`, `camera_offsets.png`; `geometry.json`, `episodes.csv`.

Final checks (1 Dec, after run 2): `tests/test_twin_lid_descent.py` **24 passed**; twin subset **292 passed** (268 + 24); docs **24 passed**; `mkdocs build --strict` no warning; `make_code_deps.py --check` up to date; book 82 pages, no error or undefined reference, the same 10 box warnings as before; `ruff check` and `ruff format --check` clean on the new and changed files.

Docs: `docs/code/` (`files.md`, `flows.md`, `types.md`, `layout.md`, `testing.md`, `deps.md`, API page `twin.lid_descent`), `mkdocs.yml`; `open_items_and_deviations.md` (O2, new O31, O32, V29, G2, the WP 6.3 table); `data_inventory.md` (§2.7 table); roadmap §7a (WP 6.3, the rule below); book chapters 04 and 06.

**Lesson for the method (you, 1 Dec).** The synthetic tests encoded the same assumptions as the spec: a fixed contact point (first the arc), a hold at the bottom, and "the push starts where the path starts". So they passed while the real data broke all three. This is the G2 risk named in the 26 Nov review ("the tests make their own inputs"). **From now on, every WP that runs on real data starts with a look at 2-3 real episodes before the synthetic tests are written** (roadmap §7a).

**WP 6.1: data checker and T2 demo check on the real data (roadmap §7a items 2-3; G2, V14, V24, V25). Done (1 Dec), with one threshold failed: the round-trip rotation max (V14; decided 1 Dec: accepted as production's float32 limit near π, see Decisions).** Committed as `86edbd9`.

Step 0 (no code), recorded in `open_items_and_deviations.md` and `data_inventory.md`:
- the gripper is a Robotiq 2F series, most likely a 2F-85 (O27, corrected: my 30 Nov reading of OnRobot lettering on the gripper body was wrong; the OnRobot sticker is on the arm);
- the laptop is most likely a ThinkPad T430 with the 9-cell battery (O2; PSREF dimensions). Its dimensions come from the spec sheet plus a fit, a minor deviation;
- your decisions: O25 (a) stratified, O26 (a), V4 W = B;
- the lab request of 1 Dec: O2, O23, O24 (with the base models), O27, O28, V26 and V28 are marked "requested 1 Dec". Question 8 (depth) was not in your list (check).

Pass thresholds, **fixed on 1 Dec before the first run on the real data** (`twin.demo_check.THRESHOLDS`; the tests and the sensitivity check had run on the synthetic dataset only). If one fails, it is reported as failed, not changed afterwards.

| Check | Threshold | Why this value |
|---|---|---|
| Layout (`twin.demo_data.check_layout`, with the ffprobe/ffmpeg checks) | every check passes | The layout as found on 30 Nov (`data_inventory.md` §2); tolerances are margins above the values found then |
| Round trip, 10-D → 15 Hz waypoints, every policy window, home targets excluded: position | max ≤ 1e-5 m | float32: 32 chained steps on coordinates below 1 m stay below about 4e-6 m |
| Round trip: rotation (geodesic) | max ≤ 1e-3 rad, median ≤ 1e-5 rad | about 1e-6 rad away from π; near π, production's float32 rotation-vector extraction (`sqrt(1 + trace)`, clamped at 1e-8) loses up to about 5e-4 rad |
| Round trip: gripper | max ≤ 1e-6 | float32 passthrough |
| Tracking: twin joints vs commanded joints, 30 Hz, home rows excluded | median EEF position error < 1 mm | your proposal |
| Commanded vs measured joints at the fitted lag; twin vs measured; IK flags | report only | WP 6.2 fits the controller |

Each threshold is evaluated on the fitting half, the calibration half and all 40 episodes.


| Item | Where | Result |
|---|---|---|
| Data checker | `src/twin/demo_data.py` | `load_demo_data`, `check_layout`, `home_target_mask`, `rotvec_branches`, `FfmpegVideo` (system ffmpeg, frames by decode index). Real data: **every check passes**, including ffprobe of the three AV1 files (640×480, 30/1, 11,939 frames each) and RGB order (frame 0 of episode 0 against the lab's PNG: MSE 0.0; channels swapped: 1,838). The 30 Nov facts are reproduced: \|r\| of the states in [2.929, 3.304], of the actions in [2.934, 3.230], 6,142 state and action rows above π; 120 home rows, exactly frame 0 and the last two frames of each episode; FK(joint action) against the EEF action 3.2e-8 m and 6.1e-6 rad; FK(joint state) against the EEF state median 1.50 mm, max 4.11 mm, 0.63°; other-branch episodes 0, 14, 15, 16, 23, 26, 31, 39 (2,333 rows; home rows excluded) |
| Policy windows | `twin.repo_import.load_policy_window_methods`, `twin.demo_check.policy_windows` | The dataset module needs `lerobot` (not installed), so `_build_index`, `_select_observation_rows` and `_build_relative_eef_action` are compiled from the vendored source with `ast` (no copy; its sha256 is in the report). 9,379 windows: every start the policy indexes. The window tolerance (2e-4 s) and stride (1) are the class defaults; the production policy config (F2) may set others (check) |
| Round trip | `round_trip` | 300,048 targets (80 home targets masked: 2 windows per episode end on one). Position max **5.7e-7 m**; rotation median **5.6e-6 rad**, max **4.5e-3 rad: FAILED** (threshold 1e-3; 3 targets in episode 15, calibration half; the next worst is 9.7e-4, in the fitting half); gripper error 0 |
| Tracking | `track_episode` | 165 rollout-aligned chunks, all IK-feasible (no speed, limit or branch flag). Median of all frames **9.2e-7 m: passes**, but trivially (below). Recorded waypoints (even frames): median 7.6e-5 mm, max 1.2e-3 mm. Interpolated frames: median 0.90 mm, p95 2.3, max 12.0 mm. Frame 1 of each chunk: median 6.0 mm, p95 16.6, max 40.8 mm. Joint error median 0.008°, p95 0.35°, max 5.0° |
| Lag | `fit_lag` on the fitting half (median EEF position error) | **6 frames (200 ms).** Median error for lags 0..10, fitting half: 12.5, 10.2, 7.9, 5.7, 3.7, 1.82, **1.67**, 3.75, 6.0, 8.2, 10.4 mm; the calibration half has the same minimum (1.61 mm at 6, 1.78 at 5). At lag 6: commanded vs measured median 1.64 mm, p95 5.8, max 25.4; twin vs measured median 1.51 mm, p95 5.2, max 23 |
| Ctrl-World conditioning (V24) | `conditioning_branches` | 4,187 of the 9,379 windows (45 %) give Ctrl-World a rotation-vector sequence with a jump of more than π. 24.03 % of the recorded targets have \|r\| > π, and exactly those (24.03 %) come out on the other branch (\|r\| ≤ π; max π). The anchor is passed through unchanged, so in the 8 other-branch episodes the first conditioning state has rx > 0. Episodes 1 and 35 have no jump (new O30) |
| Split (O25, V15) | `configs/close_twin_split.json`; `twin.conformal.split_fit_calibration_stratified` | Seed 20261201 (the decision's date), numpy 2.4.6. Fit: 2, 4, 5, 7, 8, 11, 12, 14, 17, 19, 23, 24, 25, 26, 29, 31, 33, 34, 38, 39 (eval 7, 14, 26, 31). Calibration: 0, 1, 3, 6, 9, 10, 13, 15, 16, 18, 20, 21, 22, 27, 28, 30, 32, 35, 36, 37 (eval 6, 20, 32, 37) |
| Script and outputs | `scripts/check_laptop_demos.py`; `outputs/wp61/` (gitignored) | 11 s on CPU, read-only on the data. `report.json`, `episodes.csv` (one row per episode), `eef_position_two_episodes.png` (episodes 2 and 0), `tracking_error_by_frame.png`, `lag_curve.png`, `rotvec_branches.png` (episode 0). Run twice: the second run only added the waypoint/interpolated split of the tracking error (report only); every other number is identical. Exit code 1 (one threshold failed) |
| Tests | `tests/test_twin_demo_check.py` (26 with parametrisation) | Written first: collection **failed** (`ImportError: cannot import name 'demo_check'`). Two of my test assumptions were wrong and were corrected before the real run: the branch test counted home rows (now excluded in `rotvec_branches`, documented), and "a jump in every window" ignored that targets with \|r\| > π come out on the anchor's branch (now the exact rule). Now **26 passed**; twin subset **268 passed** (242 + 26); `ruff check` and `ruff format --check` clean on the new and changed files |
| Docs | `docs/code/` (`files.md`, `flows.md`, `types.md`, `layout.md`, `testing.md`, `deps.md`, two API pages), `mkdocs.yml`; book chapters 04 and 06 | `make_code_deps.py` rerun (`--check`: up to date); docs **24 passed**; `mkdocs build --strict`: no warning; book: 82 pages, no error or undefined reference, the same box warnings as on 27 Nov (1 overfull, 9 underfull). Chapter 06 lists the four decisions of 1 Dec |

**The failed threshold: round-trip rotation max, 4.5e-3 rad against 1e-3.** Not changed. The cause, found after the run:
- 3 of the 300,048 targets fail, all in episode 15. Each has a rotation within 1e-4 rad of π (\|r\| − π = +9.3e-5).
- Near π, production's float32 `_rotation_matrix_to_quat` takes the sign of each quaternion component from an off-diagonal difference. For z that is r10 − r01 ≈ 2 sin θ n_z ≈ 2e-7, which is below float32 noise.
- So the small z component (n_z ≈ 0.001) gets the wrong sign. The recorded r_z −0.00347 should map to +0.00347 on the other branch; it came out −0.00353.
- My a-priori bound covered the loss of magnitude near π, not this sign flip.

The error grows towards π: median 8.5e-5 rad within 1e-4 of π (684 targets), 2.2e-4 within 1e-3 (3,492), 2.9e-5 within 1e-2, 4.8e-6 beyond. The twin gets the same targets as Ctrl-World bit for bit, so this cannot make the two disagree; it limits how exactly the shared conversion reproduces a demo near π (0.26° at worst). Decision for you (V14).

**The tracking threshold passes trivially.** Half of the 30 Hz targets are the recorded 15 Hz waypoints themselves, which IK reaches to 1e-6 m. So the median over all frames sits at the waypoint level (9e-7 m) whatever happens on the other half.
- On the interpolated frames the median is 0.90 mm (fitting half 0.94, calibration half 0.86): the 15 → 30 Hz slerp misses the recorded 30 Hz commands by about 1 mm.
- Frame 1 of each chunk lies halfway between the measured anchor and a command, so it carries half the command-to-state gap (median 6.0 mm). This measures V27's (check).

Not re-specified; a suggestion is in V14.

Sensitivity check (each break reverted; 6 breaks, all caught after the synthetic dataset got a boundary episode length):
- rotations compared as vectors instead of by geodesic angle (round-trip test);
- the lag applied with the wrong sign (lag test);
- the gripper k/255 check dropped (checker test, gripper case);
- chunks allowed to end on the home rows: first **missed**, because no synthetic episode length put a chunk's end on frame L − 2. Episode 0 now has 194 frames (tracking test);
- the policy windows built at 30 Hz instead of 15 Hz (window test);
- home targets left in the round-trip statistics (round-trip test).

**Data onboarding: the AWYI lab data (not a WP). Done (30 Nov).** The lab data arrived in `data_awyi/` (40 GB, local, gitignored). Nothing in it was modified. Full facts, evidence and the data-to-plan map: `docs/thesis/data_inventory.md`. No WP was implemented.

| Item | Where | Result |
|---|---|---|
| Inventory | `data_inventory.md` §1 | The laptop dataset (40 episodes, 11,939 frames, 3 AV1 cameras at 30 Hz) with two backups: the joint version, and the EEF before the rotation-vector unwrap. 1,859 decoded PNGs of episodes 0-4 (`d405_0`). The lab's TCP note, the robot control code, the duck / Push-T / cups datasets. **None of the six production files** of `configs/close.yaml` (no sha256 match anywhere under `/data/moro`); **no camera calibration** |
| `laptop_data/` | gitignored; `laptop_data/MANIFEST.md` | Relative symlinks to the dataset and the lab notes; empty `stats/`, `checkpoints/`, `calibration/` (MISSING); 1,470 first-frame PNGs (frame 0 of every episode × 3 cameras, four tasks, 625.9 MiB) and 4 previews. 634 MB on `/data`; home quota unchanged (446 MB) |
| `scripts/inspect_laptop_data.py` | new, read-only, CPU | Prints every fact of the inventory in about 10 s. `--frames` extracts by decode index with system ffmpeg 4.4.2 / libdav1d (no new package). The final, ruff-clean version ran in both modes (exit 0, same numbers as the first runs) |
| O1 | resolved | The delivered file holds EEF `[x, y, z, rotvec, gripper]` in m and rad; the joints are in the backup. UR5 FK of the joint actions = the EEF actions to 3e-5 mm; joint states vs EEF states 1.5 mm / 0.6°; UR5e 62 mm |
| Other facts | `data_inventory.md` §2 | gripper = k/255, closed in every episode; lag commanded → measured ≈ 5 frames (167 ms); RGB; cameras aligned on one 30 Hz grid; frame extraction checked exact (pts and pixels, MSE 0 against the lab's PNGs); split 32/8 from `tasks.py` only; demos covering chunks 1-5: 40/40/40/35/9; 8 episodes with the state rotvec on the other branch; 120 home-target rows with a 4° artefact; the laptop is a Lenovo ThinkPad; the gripper model is unclear |
| Plan documents | `data_free_roadmap.md` §7a (new), `open_items_and_deviations.md` | Phase 6 re-ordered with NEW WP 6.1 (data checker + V14 on real data) and WP 6.2 (controller model on real demos); O1 resolved; O2, O20, O22, V3-V5, V14, V23, G2 updated; new O23-O29, V24-V28; a data table in §2; four rows in §3 |

Not run: the test suite. No code under `src/` or `tests/` changed; the docs checks are below (see "Exact next step").

**WP 2.2: probe generator and null action (Step 6.2, Proposition 7, Assumption M6). Done (28 Nov).** Not committed: staged for your commit.

| Item | Where | Result |
|---|---|---|
| Probes ã: `smooth_basis` (b_j(s) = (1 − cos jπs)/2 at t = 1..32, peak 1), `axis_directions` (18 signed axis directions, the default candidates), `probe_displacement` (δ = ε B C / max_t ‖(B C)_t‖ in W), `make_probe` (dp̃_i = dp_i + M_i⁻¹(δ_{i+1} − δ_i)/(g s), with the rotation path built from the repo's own functions) | `src/twin/probes.py` (numpy; torch lazily, through `repo_import`) | Round trip through the repo function in float64: **8.4e-16 m** at most (40 cases), rotation and gripper bit-identical, for five adapter settings (production; `world`; `initial_body`; gain 0.15 with sign −1; rotation gain 0.5). Production float32 path at 15 and 30 Hz: **4.6e-7 m** at most, 2.1e-7 median (acceptance 1e-6). Largest displacement = ε to 1e-12 (relative). ε = 0 returns a bit for bit; the change is linear in ε. `make_probe` takes 2 ms |
| Null action: zero deltas, identity rot6d, the current gripper as Ctrl-World reads it | `null_action` | All 32 converted states are bitwise equal: position and gripper the start's, rotation the repo's own float32 round trip of the start rotation (`rot6d(identity)` decodes to I exactly). An 8-D state gives mean(\|g6\|, \|g7\|). Joints still within 1e-4 |
| Admissibility: `probe_feasible` (IK flags → reasons), `in_demo_range` (the policy's action box and/or Ctrl-World's state box, closed) | | A ramp of +0.6 m radially (TCP 0.64 → 1.24 m from the shoulder) gives `unreachable`; 1 cm is feasible. Each IK flag gives its own reason. Proposition 7, demo box 2 mm wider than the action's own range (position channels), 30 directions: admissible 0/30 at 32 and 16 cm, 3/30 at 8, 13/30 at 4, 24/30 at 2, **30/30 at 1, 0.5 and 0.25 cm** (IK alone: 22/30 at 32 cm, 30/30 from 16 cm down) |
| Step 6.2 in one call: `propose_probes` → `ProbePlan` (`Probe`, `NoProbeReason`); `select_directions` (Definition 1); `candidate_s_w` (O8) | | Reason codes for an invalid, an infeasible, an out-of-range and a boundary action; the twin's effect function runs on admissible probes only; one admissible probe is returned alone. 0.6 s per candidate with 18 directions (V21) |
| Docs | `docs/code/` (`files.md`, `flows.md` with a new call tree, `types.md`, `layout.md`, `testing.md`, `deps.md`, `reference/twin.probes.md`), `mkdocs.yml`; `open_items_and_deviations.md` | `make_code_deps.py` rerun; docs **24 passed**; `mkdocs build --strict`: no warning, the API page shows the new docstrings. The book is unchanged (no decision is approved yet) |
| Tests | `tests/test_twin_probes.py` (54 with parametrisation) | Written first against a stub with the final signatures: **47 failed** (NotImplementedError; the 7 added later are the flag mapping and the rotation-gain case). Now **54 passed** in 8 s; twin subset **242 passed** (28 Nov); `ruff check` and `ruff format --check` clean on both new files |

Read in the code for the roadmap's three "check" items:
- **Translation frame:** `body`, with `rotation_mode: body` and both gains 1.0 (`ctrl_world_close_laptop_grpo_cosmos_native_unipc_large.yaml`, lines 155-157 and 407-409).
- **Raw or normalised:** `chunk_step` receives raw actions. The policy clamps its sample to [-1, 1] in normalised space and de-normalises with q01/q99 (`action_normalization: qnorm`, `cosmos_backend.py:4449-4456`), so every raw channel lies in [q01, q99]. The env normalises only the converted EEF states, for Ctrl-World (`_normalize_action`, line 1291: `state_01`/`state_99`, clipped to [-1, 1]).
- **Units:** `pos_delta = R_iᵀ(p_{i+1} − p_i)` (`pose_abs_to_rel`, `backward_framewise`: ΔT = T_i⁻¹ T_{i+1}), in the units of the recorded xyz: metres if the dataset matches the repo FK (check with the data).
- **Finding:** the gripper clip uses `state_01[-1]`, `state_99[-1]` of Ctrl-World's `data_stat_path`, not the policy's `action_stats_path` (V3 corrected; the `AdapterConfig` docstring is O19).

Sensitivity check (each break reverted; 22 breaks, all caught after one test was added):
- probe construction: M_i taken after the step (R_{i+1}), M_i instead of M_i⁻¹, gain and sign ignored, the rotation-gain step dropped, `world` or `initial_body` treated as `body`, the displacement not normalised to ε, the basis sampled at t = 0..H−1, the unit check removed;
- null action: gripper 0, gripper from channel 6 only (8-D states);
- admissibility: the joint-speed flag ignored, the reach flag ignored, an open demo box, the state box ignored. The joint-speed break was first **missed**: no real probe trips only the speed limit. A test with a stand-in `ActionsToJoints` now maps each IK flag to its reason;
- selection and plan: an effect score that ignores the sign, c_none equal to c_effect, the twin run on rejected probes, a's own demo range not checked, an infeasible a reported as out of range, a single probe labelled `none`;
- O8: always the max.

**WP D.2 (`wp_docs_system.md`): the notes ported into the book. Done (27 Nov).** Decisions taken before starting (you, 27 Nov): TinyTeX for a local compile; `twin_code_map.tex` stays out of the book; O17 option (a); chapter 03 holds the proposal's Sections 1-14, its Notation is Appendix A, its references close the book.

| Item | Where | Result |
|---|---|---|
| Chapters 01-04 | `docs/book/chapters/01_paper_loop.tex` (from `awyi_optimisation.tex`), `02_rl_to_fpo.tex` (`fpo_from_zero.tex`), `03_method.tex` (`thesis_proposal_final.tex`), `04_twin.tex` (`twin_walkthrough.tex`) | Ported by a script that only cuts and moves text, and asserts that each cut finds its exact text once: body copied; title block and contents removed (subtitle, byline and date kept under the heading); labels prefixed per chapter (`loop:`, `fpo:`, `method:`, `twin:`; seven labels were reused across the notes); `\appendix` dropped inside chapters (the appendices are their last sections) |
| Appendix A and references | `chapters/A_notation.tex`, `bibliography.tex`, `main.tex` | The proposal's Notation (`\section` became `\chapter`) and its 16 references. "The proposal in brief" box is at the start of chapter 03 |
| Numbering | `preamble.tex`, `03_method.tex` | Chapter 03 prints the proposal's section, Step, equation and theorem numbers: 58 of its 60 labels print what the proposal printed (`.aux` compared); the two others are its figures (4.1, 4.2). Every equation label of the four notes keeps its number |
| Preamble | `preamble.tex` | All macros, boxes and theorem styles of the five notes, one definition each. One rename: awyi's `\Lh` (`\hat L^{a}`, 19 uses) → `\Lha`. An `abstract` environment for chapters 01-02; `\sourcenote` |
| Figures | `docs/book/figures/` (13 TikZ files, `README.md`) | One file per TikZ picture, named after its label. The four images: `scripts/make_book_figures.py` now writes to `docs/book/figures/` by default (from `__file__`; run from `docs/`, it wrote there) |
| Chapter 05 | `05_trust_weighting.tex` | O17 (a): a paragraph linking to Step 8 (`\cref{method:sec:trust}`), then `notes/d1_scale_policy.md` in LaTeX. Its "Eq. (20)", "eq. (4)", "P14" are links that print those numbers. The Markdown note stays, with a line pointing to the chapter |
| Chapter 06 | `06_decisions.tex` | The 15 decisions marked Approved in `open_items_and_deviations.md` (10 before D.2, 5 in D.2), with a pointer to that file for the rest |
| Code map | deleted with `import/` | Not in the book (your decision). Each of its sections has a page in `docs/code/`; 265 of the 268 file and identifier names it mentions are there. The other three are its commit hash, a LaTeX artefact, and an abbreviated path that `files.md` writes out in full |
| TeX and matplotlib | `/data/moro/tinytex` (not in the repo); `.venv` | TinyTeX v2026.11 (TeX Live 2026, pdfTeX 1.40.29, latexmk 4.88), packages added with `tlmgr` from CTAN (`tlmgr update --self` first). matplotlib 3.11.2 (as CI), dry run first: only new packages. `CLAUDE.md` has the `PATH` line |
| Compile | `latexmk -pdf main.tex` | **82 pages, no error, no undefined reference or citation, no duplicate destination.** The D.1 title page made a duplicate `page.i` anchor; its page anchor is now off. `make -C docs/book` was not run (a scratch-copy run was declined); its grouped target needs GNU make ≥ 4.3 (here 4.3) (check) |
| Tests (27 Nov) | `tests/test_docs.py` | Written first: **8 failed, 16 passed** on the D.1 skeleton (3 of the new tests hold trivially there). Now docs **24 passed**; twin subset **188 passed**; trust subset **46 passed**; `make_code_deps.py --check` up to date; `mkdocs build --strict` no warning |

Remaining warnings of the book (all cosmetic; none is an error or an undefined reference):
- 6 × hyperref "Token not allowed in a PDF string": chapter 02, two section titles with math. The same 6 are in `fpo_from_zero.pdf`.
- 1 × hyperref "The anchor of a bookmark and its parent's must not be the same": chapter 03, the unnumbered "Overview" of Section 6. The same one is in the proposal.
- 3 × "`h' float specifier changed to `ht'": figures placed `[h]` in the notes. The originals had 7.
- Chapter 04: 1 overfull box (3.9 pt, a long `\code` name) and 5 underfull boxes. The same lines and the same values are in `twin_walkthrough.pdf`.
- Chapter 01: 3 underfull boxes (badness 4967, 1478, 1325), new. Palatino replaces Latin Modern in chapters 01-02, so lines break differently.
- Chapter 03: 1 underfull box (badness 1137), the M7 paragraph. In the proposal that line was 0.8 pt too wide; the book's `\emergencystretch` loosens it instead.
- New warnings of my own (an overfull source note, two underfull lines in chapter 06's table) were fixed.

Page-by-page check against the originals (each compiled once from a scratch copy; text by `pdftotext`, words of two or more letters, matched in order against the chapter, then against the book's unmatched words for moved floats; all 17 figures also compared by eye, side by side):

| Original | Pages | Words | In order | Moved | Not found | What "not found" is |
|---|---|---|---|---|---|---|
| `awyi_optimisation` | 13 | 4015 | 3730 | 101 | 184 | the contents (pages 1-2, 140); math tokens that Palatino and Latin Modern extract differently (`la`, `laold`, `zbik`) |
| `fpo_from_zero` | 24 | 7876 | 7432 | 117 | 327 | the contents (253); math tokens (`zj`, `ra`, `vs`); two pieces of figure text read in another order |
| `thesis_proposal_final` | 21 | 8433 | 8187 | 8 | 238 | the contents (pages 1-3); the title (now the book's title page); "KTH Supervisor Sichao Liu" (left out on purpose); two math tokens |
| `twin_walkthrough` | 17 | 5544 | 5030 | 316 | 198 | the contents (160); TikZ node labels that `pdftotext` reads in another order (the figures are identical by eye) |

No sentence of body text is missing: every unmatched run outside the contents pages is math, figure text, or the title block. All 13 TikZ figures and the 4 images are present and identical apart from their numbers ("Figure 5.8" instead of "Figure 8") and the font.

Sensitivity check (each break reverted; 10 breaks, all caught, each by its own test): a label defined twice (also caught by the references test); a reference without a label; a citation without a `\bibitem`; a figure file not input; a TikZ picture back in a chapter; the old `figs/` image path; a macro defined in a chapter; a skeleton heading left; Step 8 repeated in chapter 05; chapter 03 numbered with the chapter prefix. Restored: 24 passed.

**WP D.1 (`wp_docs_system.md`): docs system skeleton, code docs, dependency-graph generator, CI. Done (26 Nov), except the first CI run, which needs your push and the GitHub setup (O15).**

| Item | Where | Result |
|---|---|---|
| `docs` extra: `mkdocs==1.6.1`, `mkdocs-material==9.8.2`, `mkdocstrings[python]==1.0.8` | `pyproject.toml`; installed into `/data/moro/imagine-to-achieve/.venv` | dry run first: only new packages, nothing installed changed |
| MkDocs site: Material, Mermaid through `pymdownx.superfences`, mkdocstrings with `paths: [src]`, nav in the WP's order, strict link, anchor and nav validation | `mkdocs.yml`; `docs/code/` (7 pages and 15 API pages) | `mkdocs build --strict`: **0 warnings**, 1.0 s. Builds with imports of torch, mujoco, numpy, twin, rlinf_modified and rlinf blocked: **no attempt** recorded. The API pages show every public docstring of `twin.ik` (13), `twin.actions` (10), `twin.compare` (5) and `trust` (6) (and `verdict`, `conformal`) |
| `docstring_style` | `mkdocs.yml` | **google**: built with google, numpy, sphinx, auto and none (0 warnings each); only google renders the four `Args:`/`Returns:` docstrings as tables, and prose renders as with no parsing. Two docstrings render badly under every style (O16) |
| Code docs ported from `twin_code_map.tex`, updated to the current commit | `index.md`, `layout.md`, `deps.md`, `files.md`, `flows.md`, `types.md`, `testing.md` | compare, verdict, conformal added everywhere. The integration sequence (from the walkthrough) is a `sequenceDiagram`, with line numbers re-checked: only the env worker range changed. Call trees are `flowchart TD/LR`, the folder tree a code block |
| Generator | `scripts/make_code_deps.py` (stdlib, `ast`) | Mermaid graph and name table between the markers of `deps.md`; lazy edges dotted, torch, mujoco and `eef_pose_adapter.py` (by path) dashed; deterministic (a rerun writes nothing); `--check`. The generated name table equals the code map's hand-made one, plus `compare → cameras` |
| Drift tests | `tests/test_docs.py` (13, stdlib only) | **failing first: 11 failed, 1 passed** (the link-regex self-test) before any docs existed; now **13 passed** in 0.08 s |
| Book skeleton | `docs/book/main.tex`, `preamble.tex`, `chapters/00-06`, `figures/README.md`, `Makefile` | not compiled: no TeX on this machine (`latexmk: command not found`, no `pdflatex`). Braces and environments balance; the chapter structure is tested (V18) |
| CI | `.github/workflows/docs.yml` | YAML parsed; the install step run locally prints the expected pins. Not run (V18, V19) |
| Definition of done | `CLAUDE.md` | added verbatim, with the docs commands |
| Tests (26 Nov) | | docs **13 passed**; twin subset **188 passed**; `PYTHONPATH=third_party/rlinf_runtime`, `test_trust_weighting.py` + `test_algorithms_contracts_rewards.py`: **46 passed** |
| Zoomable diagrams (your request, after D.1) | `docs/code/javascripts/diagram-zoom.js`, `docs/code/stylesheets/diagram-zoom.css`, `mkdocs.yml` | Zoom buttons, Ctrl/Cmd + wheel at the pointer, drag to pan, double-click to reset, full screen (shrinks a diagram taller than the screen). Headless Firefox 160 driven through Marionette on the built site: **21 checks passed** (all 10 diagrams of `flows` and `deps` wrapped; the point under the pointer stays fixed; plain wheel still scrolls the page; Esc leaves full screen and resets; dark mode). Not tested: the toolbar showing only on hover, because headless Firefox reports `(hover: none)` and shows it always (check on a desktop). A new docs test checks that the two files exist: docs **14 passed** |

Acceptance "changing an import without rerunning the generator fails". One added import in `compare.py` (`from twin.transforms import skew`) gave `test_deps_block_equals_a_fresh_run` FAILED (1 failed, 12 passed), and `make_code_deps.py --check` exited 1. After `git checkout` the file equals HEAD and the tests give 13 passed.

Sensitivity check (each break reverted; 10 breaks, all caught):
- `test_docs.py`, eight breaks, each caught by its own test:
  - a `files.md` heading renamed;
  - a reference page emptied;
  - a link broken;
  - a nav entry removed;
  - chapter 04 dropped from `main.tex`;
  - the generator counting lazy imports as eager (3 tests);
  - a new undocumented module (5 tests);
  - a lazy import cycle `robot → ik` (2 tests).
- `mkdocs build --strict`: a broken anchor and a page missing from the nav each abort the build.

**WP 1.5: conformal threshold and divergence chunk (Step 7.3-7.4, eq. (17), P12; eq. (18) and the Step 8.1 soft ablation; calibration rules of Steps 5, 5.3, 7.3). Done (26 Nov). Phase 1 is complete.**

| Item | Where | Result |
|---|---|---|
| Rank and threshold: `conformal_rank` (⌈(n+1)(1−α)⌉, 1-based, in exact rationals), `conformal_threshold` (raises for n < (1−α)/α, i.e. n < 9 at α = 0.1) | `src/twin/conformal.py` (numpy, math, fractions) | Coverage, 20,000 seeded calibration sets each. The flag rate on a fresh score is 0.0933 at n = 20, α = 0.1, against the exact 2/21 = 0.0952 and the lower limit 0.0524. It is 0.0959 at n = 9 (exact 0.1) and 0.1983 at n = 49, α = 0.2 (exact 0.2). |
| Abstention and divergence: `abstains` (κ > κ_max, or outside the phases), `trajectory_score` (eq. (17); −inf if every chunk abstains), `divergence_chunk` (first non-abstaining chunk with S/m > q_α; None = ∞) | | End-to-end coverage of the whole pipeline (m on a fitting set, q on a calibration set, a fresh rollout): at most α. "Flagged iff T > q_α" (P12) holds on 2000 random rollouts, and k* is the first flag. Abstaining chunks never flag. |
| Weights: `grounded_weights` (hard step; soft = logistic around q_α on the running max), `combined_weights` (eq. (18): w_0 = p_0·g_0, w_k = g_k; no clip) | | Hard g is 1 before k* and w_min from k* on. Soft g stays in [w_min, 1], never increases with k, matches the formula, and tends to the hard step as scale → 0. w ∈ [w_min², 1], with w_min² reached. |
| Calibration: `split_fit_calibration`, `per_chunk_scale` (median per chunk, fitting half), `calibrate` → `Calibration(m, q_alpha, T_calib)`, `appearance_floor` (η0 = 95th percentile of \|ΔQ_S\|, η = 2η0), `RefereeDefaults(s0=2.0, alpha=0.1)` | | m comes only from the fitting ids and q_α only from the calibration ids. Changing calibration demos leaves m unchanged. Changing a fitting demo without moving a median leaves q unchanged. Ids outside both halves are ignored. Overlapping halves are rejected. |
| Tests | `tests/test_twin_conformal.py` (36 with parametrisation) | **36 passed** in 1.9 s; twin subset **188 passed**; `test_trust_weighting.py` + `test_algorithms_contracts_rewards.py` **46 passed** (26 Nov) |

Sensitivity check (each break reverted; 28 breaks, all caught):
- Order statistic: rank with n instead of n + 1, the rank used 0-based, rank in floats (caught only by the case n = 9, α = 0.7, where 1 − 0.7 = 0.30000000000000004 makes the ceiling 4 instead of 3; that case was added for this), the too-few check removed.
- Eq. (17), abstention, divergence: abstaining chunks entering T, T as a mean, T not normalised by m, κ ≥ κ_max abstaining, the phase map ignored, the last flagged chunk instead of the first, a flag at S/m = q.
- Eq. (18):
  - the hard step one chunk late, or only chunk k* distrusted;
  - soft: per chunk without the running max, abstaining chunks counted, k* consistency unchecked, the logistic's sign flipped;
  - p_0 applied to every chunk, w clipped.
- Calibration: mean instead of median, m or q from both halves, overlapping halves accepted, a split that depends on input order or ignores the seed, the appearance floor without abs, η = η0, default α = 0.05.

**WP 1.4: chunk-0 verdict logic (Step 6.3-6.4: Definition 1, eqs. (14)-(15), the verdict table, eq. (19) at chunk 0; P6, P8, P9, P11). Done (26 Nov).**

| Item | Where | Result |
|---|---|---|
| `Label` (the five labels), `twin_decision` (Definition 1; η ≥ η0 ≥ 0 enforced; undecided outside the twin's phases), `common_seed_effect` (P6), `pooled_sigma` (eq. (15), n(R−1) dof), `significance` (s_W ≥ s0), `verdict` (table of Step 6.4), `combine_probes`, `null_action_label` (P8), `probe_weight` (eq. (19), the no-verdict case floored at w_min), `candidate_pair_deltas` and `ranking_agreement` (Step 6.2, audit only) | `src/twin/verdict.py` (numpy and math) | Partition (P11): 4000 random inputs with boundary values mixed in. In every case exactly one of the six table cells holds, and it is the returned label; every cell is hit at least 50 times. The table, case by case. Undecided outside the phases. Sign-error rate ≤ Var(d)/(Rτ²) in 8 settings (Gaussian and two-point noise, 20,000 simulations each). τ̂ unbiased with variance Var(d)/R. Pooled σ² unbiased at R = 2. p ∈ [w_min, 1] on 3000 random inputs, 1 when not probed, monotone in s_W, and equal to eq. (19) above the floor. |
| Tests | `tests/test_twin_verdict.py` (66 with parametrisation) | **66 passed** in 1.4 s; twin subset **152 passed** (26 Nov) |

Sensitivity check (each break reverted; 21 breaks, all caught):
- Definition 1: non-strict "no effect", η ≥ η0 not enforced, the sign allowed to differ across ϑ, the phase map ignored.
- The table: "no effect" row swapped, sign comparison reversed, effect without a significant response labelled no verdict.
- Eq. (15) and P6: strict s_W > s0, σ = 0 with τ̂ = 0 giving s_W = ∞, the estimate from the first seed only (6 of the 8 sign-error settings fail), n·R dof, a global mean instead of per-candidate means.
- Combination: consistent checked before failures, first failing probe instead of the fixed order, the null action ignoring Ctrl-World.
- Eq. (19): no floor (the literal formula), weight decreasing in s_W, an unprobed candidate weighted w_min.
- Candidate pairs: Δ transposed, the decisive mask ignored, asymmetric masks accepted.

One test line was found vacuous and removed. It claimed that reordering the seeds of one action changes τ̂, but mean(a − b) = mean(a) − mean(b). The seed pairing acts only through Var(d).

**WP 1.3: change features and the distance D-tilde (Step 4, eqs. (11)-(12), P4; Step 7.2, eq. (16)). Done (25 Nov).**

| Item | Where | Result |
|---|---|---|
| `change_features` (eq. (11), unit norm checked per view), `average_views` (keyed by physical camera name, fixed summation order), `d_tilde` (eq. (12)), `grounded_scores` (S = min over twin samples of eq. (16), kappa = max pairwise D-tilde) | `src/twin/compare.py` (numpy, no encoder) | pseudometric (300 random triples + a collinear triple where the triangle inequality is tight), D-tilde <= 4 and 4 attained, P4 (c) on unit features under a constant offset, S = min_theta d(theta), kappa = max pair and 0 for coincident samples, windows outside the chunk ignored, view averaging commutes with eq. (11) |
| Tests | `tests/test_twin_compare.py` (17) | **17 passed** in 0.16 s; twin subset **86 passed** (25 Nov) |

Sensitivity check (each break reverted; 10 breaks, all caught after two test fixes): squared norm in eq. (12) (pseudometric, bound, formula), all windows instead of the chunk's (formula, locality), sum instead of mean (bound, formula), no reference subtraction (P4 (c), bound, commutation), no unit-norm check, S as max, kappa against the first sample only, unknown camera names accepted, duplicate windows accepted, boolean masks accepted. Two gaps found and closed: the random pseudometric test alone did not catch the squared norm (random 32-D vectors are nearly orthogonal; a collinear triple now does), and the boolean-mask case was rejected by the duplicate check rather than by its own check (now a 2-entry mask, which has no duplicates).

**WP 1.2: trust-weighted advantages (Step 8.2, eq. (20) into eq. (4), P14; T8; D1). Done (25 Nov).**

| Item | Where | Result |
|---|---|---|
| Eq. (20) imputation with an explicit group index; suffix returns; D1 scale `"weighted"` (A, default) or `"unweighted"` (B); `TrustStats` (share of w < 1, mean w, std ratio per group and chunk, max \|A\|) | `src/rlinf_modified/algorithms/trust.py` | w = 1: **bit-identical** to `grpo_action_suffix_advantages` (float32 and float64, random dones and masks) and to the cross-rank production formula `validate_and_compute_group_suffix_advantages` (float32, groups scattered over the batch); any w: equal to an independent numpy implementation of eqs. (20) and (4) within 2e-6 |
| Optional `weights=None, std_source="weighted"` | `src/rlinf_modified/algorithms/advantages.py` | `weights=None` equals a verbatim copy of the pre-WP function bit for bit; no old line changed |
| D1 derivations (tests 5 and 6, counterexamples) | `docs/thesis/notes/d1_scale_policy.md` | |
| Tests | `tests/test_trust_weighting.py` (37) | **37 passed**; `test_algorithms_contracts_rewards.py` **9 passed**; twin subset **69 passed** (25 Nov) |

Acceptance covered: (1) w = 1 parity, (2-4) P14 (a), (b), (c) with a test-only w = 0 through the private building blocks, (d); (5) Lemma 1 with shifts per group and chunk, A and B; (6) A: sum of squared advantages = G - 1 for any weights; B (provable version, decided 25 Nov): the scale is independent of the weights, and the last-chunk advantage energy never grows; the per-member counterexample is pinned; (7) other groups bit-identical, and permutation equivariance of the group index.

Sensitivity check (each break reverted; 12 breaks, all caught): plain group mean instead of m_k (P14 (b), (c), reference), down-weighting without imputation (P14, Lemma 1, D1-B), biased std for A (G - 1 identity, parity), eps inside a square root (parity), B using the imputed std (scale test), groups assumed contiguous (cross-rank parity, permutation), masked members left out of m_k (parity), no done cut (parity), zero weights accepted (validation), std ratio inverted (stats), `std_source` dropped by the `advantages.py` option (option test), old path changed to a biased std (frozen-copy test). The last two checks were added during the sensitivity planning, because with w = 1 the two scales coincide and could not reveal a dropped argument.

**WP 1.1: housekeeping, T0 render, viewer script. Done on Linux (25 Nov); the Windows items are (check).**

| Item | Where | Result |
|---|---|---|
| 1-ulp MJCF mismatch fixed: `Rx(0)`, `Rx(+-pi/2)` written exactly as `(1,0,0,0)`, `(sqrt(0.5), +-sqrt(0.5), 0, 0)` | `_rx_quat` in `src/twin/robot.py` | regenerated `ur5.xml` is **byte-identical** to the committed (Windows) file, so both asset tests now pass on Linux |
| T0: off-screen render from a named MJCF camera, 192x320 | `TwinRenderer.render` / `close` / context manager in `src/twin/render.py` | shape, uint8, not one colour, arm in view (3.9 % of pixels), identical for two renders, changes with `q`, unknown camera = `KeyError` |
| Render time (EGL, RTX 4070, i7-14700) | `MUJOCO_GL=egl python tests/test_twin_render.py` | **0.09-0.10 ms/frame** (3 runs, 100 frames, after one warm-up; `update_scene` + render + read-back). Lower bound: 7 untextured geoms (base + 6 capsules), one view |
| EGL default for pytest on Linux | `tests/conftest.py` | `MUJOCO_GL=egl` unless already set; Windows/macOS untouched |
| Viewer | `scripts/twin_view.py` (`--model ur5`, `--replay q.json/.npz`, `--demo-chunk [--chunks N]`, `--loop`) | headless parts tested; the window itself is (check) on the Windows laptop |
| Tests | `test_twin_render.py` (4), `test_twin_view_script.py` (9), `test_twin_mujoco_fk.py` (+3) | twin subset: **69 passed** (Linux, 25 Nov), was 51 passed + 2 failed |

Sensitivity check (each break reverted afterwards): a libm `sin/cos` for the -pi/2 twist (5 asset tests fail), swapped height/width (shape test), a reused output buffer (identity and state tests), a scene built only once (state test), no camera-name check (unknown-camera test), no finite check on replay files, a demo chunk that does not close (closed-loop test), `fps` of `.npz` files ignored (option wiring test). Not caught, by design: a top-level `import mujoco.viewer` (importing it needs no display, so `--help` still works headless). With `conftest.py` disabled and neither `DISPLAY` nor `MUJOCO_GL` set, the render tests skip with "no OpenGL context" (listed by `-ra`), they do not fail.

**T1: UR5 kinematics. Done, all acceptance criteria met.**

| Item | Where | Result |
|---|---|---|
| numpy standard-DH forward kinematics | `src/twin/robot.py` (`fk`) | equals the repo FK |
| Rotation helpers (axis-angle to matrix, geodesic angle, `make_T`) | `src/twin/transforms.py` | unit-tested |
| Load the repo's `eef_pose_adapter.py` by file path | `src/twin/repo_import.py` | used by the generator, reused in T2 |
| Reference table: 1000 random joint vectors in ±2π, seed 0, repo FK in float64 | `scripts/make_twin_fk_reference.py` writes `tests/fixtures/twin_fk_reference_ur5.json` | 261 KiB, metadata records source hash and commit |
| MuJoCo UR5 model generated from the DH constants | `ur5_mjcf_xml()` in `robot.py`; `scripts/make_twin_ur5_mjcf.py` writes `src/twin/assets/ur5.xml` | compiles in mujoco 4.0.1 |
| Tests | `tests/test_twin_fk.py` (11), `tests/test_twin_mujoco_fk.py` (7) | 18 passed |

Measured parity over the 1000 reference vectors (acceptance: < 1e-5 m and < 1e-5 rad):

| Comparison | Position max | Rotation max |
|---|---|---|
| numpy FK vs repo FK | 3.4e-16 m | 8.2e-14 rad |
| MuJoCo `tcp` site vs repo FK | 7.2e-16 m | 8.2e-14 rad |

The tests were checked for sensitivity: a flipped wrist-3 twist (0.53 m error) and a TCP 1 mm short (1.0e-3 m) fail parity; a missing `angle="radian"` fails the joint-range test.

Other: mujoco 4.0.1 installed in the local `.venv`; added to `pyproject.toml` as the optional extra `twin`. Branch `twin` pushed to the fork (`origin`), not to `upstream`.

**T2 synthetic part: done. Demo part (real `observation.state` check) still open, needs the dataset.**

| Item | Where | Result |
|---|---|---|
| Geometric Jacobian at the TCP, closed-form IK (8 branches), damped least squares with warm start, path tracking with feasibility flags | `src/twin/ik.py` | Jacobian equals finite differences and MuJoCo `mj_jacSite` (1e-12) |
| 10-D action checks (shape, non-finite, degenerate rot6d = hard errors; large steps, non-orthonormal rot6d, gripper range = warnings) | `src/twin/actions.py` (`check_actions`) | unit-tested |
| Action chunk to EEF targets, through the repo functions in float32 | `actions_to_eef_targets` | **bit-exact** with production `CtrlWorldEnv._convert_via_analytic_ur5_rot6d` (called on a stand-in `self`) |
| Chunk to 64 joint targets at 30 Hz, frame W to B via `T_WB` | `ActionsToJoints` | FK(IK) within 1e-6 m / 1e-6 rad over 5 chunks, also with an offset `T_WB` |
| `so3_log`, `invert_T` | `src/twin/transforms.py` | log map checked up to pi - 1e-9 |
| Skeleton for T3-T7 | `scene.py`, `cameras.py`, `render.py`, `init_fit.py`, `session.py` | interfaces + `NotImplementedError`; `TwinSession` runs in kinematics-only mode |
| Tests | `tests/test_twin_ik.py` (14), `test_twin_actions.py` (13), `test_twin_action_to_joints.py` (4), `test_twin_skeleton.py` (4) | 35 passed (Linux, 17 Nov) |

Acceptance (1 mm / 0.1 deg): met by a wide margin; the solver tolerance is 1e-6. The tests were checked for sensitivity: world-frame translation, world-frame rotation, a missing gripper clip, the wrong next state, `T_WB` instead of its inverse, a flipped Jacobian sign and constant damping each make at least one test fail.

## Decisions and why

- **WP 6.3 (1 Dec), yours:** option 1 (no arc fit: the fingers slide); after run 1: the end rule fixed as proposed, the segment called the "descent segment", the start lid angle and the hinge estimate dropped (the hinge from the calibrated side camera, WP 3.3), the side camera report only, the WP closed after run 2 whatever the outcome; the method rule: every WP on real data starts with a look at 2-3 real episodes before the synthetic tests.
- **WP 6.3, mine (review):** the side-camera region (lower half of the lid) and the onset rule (fixed before run 1; the region lags); the horizontal direction between 5-frame means (before run 1); the operator-driven synthetic close (before run 1); `z_lowest` for the closed-lid check, with `z_closed` reported (before run 2); the table at z = 0 in B, the TCP at the fingertips, the thickness 29.85 mm as the check's assumptions; the whole side video streamed once (4.7 s) instead of sampling frames, keeping one number per frame.
- **WP 6.3 Step 0 (1 Dec), yours (V14):** (a) the round-trip rotation failure of WP 6.1 (4.5e-3 rad, 3 targets within 1e-4 rad of π) is accepted as production's float32 limit near π: the twin and Ctrl-World share it bit for bit, and the thesis states it as a known limitation (book chapter 04). The threshold is not changed; it stays failed. From now on tracking errors are reported per frame type (recorded waypoint, interpolated frame, first frame of a chunk), not only as the overall median.
- **WP 6.1 (1 Dec), yours:** the 20/20 split over all 40 demos, stratified with 4 eval episodes per half (O25 (a)); chunk 5 pooled with chunk 4 (O26 (a)); W = B (V4); the laptop's dimensions from the spec sheet plus a fit, not a measurement (O2, a minor deviation); the thresholds' proposal (10-D → waypoints to float32 precision; tracking median < 1 mm).
- **WP 6.1, mine (review):**
  - the policy's window methods are compiled from the vendored source, so that no `lerobot` is needed;
  - tracking uses rollout-aligned chunks (0, 64, ...) with the measured state as anchor, as the policy is trained, and the IK seed carried from chunk to chunk;
  - the lag is fitted by the median EEF position error, which gives 6 frames (the inventory's 5 came from the mean joint error);
  - home rows are left out of the branch report;
  - the numbers of the thresholds and the split seed 20261201.

- **The DH constants are read from the repo function, not from a UR datasheet.** That function produced Ctrl-World's conditioning states, so the twin must reproduce it. Reading it also confirms the twist angles (π/2, 0, 0, π/2, −π/2, 0), which the guide had left as "(check)".
- **Reference table in float64.** In float32 the repo function is off by up to 5.9e-5 rad (4 of 1000 samples above 1e-5), which is over the T1 tolerance.
- **Fixture is JSON.** `.npz` is gitignored and `scripts/verify_no_weights.py` rejects it. JSON float repr round-trips float64 exactly.
- **Guard on small quaternion components (5e-5).** The repo's matrix-to-quaternion step clamps at eps = 1e-8. This alters a component only when it is below 5e-5, and then costs up to about 1e-4 rad. The generator refuses a table that hits this case; the seed-0 minimum is 9.25e-5.
- **Geodesic angle via `atan2(sin, cos)`, not `arccos`.** `arccos` has a floor around 1e-8 near 0 and loses accuracy near π.
- **A staleness test regenerates the table from the live repo function** (needs torch, skipped without it). It fails if `eef_pose_adapter.py` changes.
- **MJCF body frames sit on their own joint axes.** Each hinge is +z at its body origin, and `qpos = q` with no offsets. This avoids the DH-vs-MuJoCo joint-axis pitfall from the guide.
- **MJCF is generated, never hand-edited.** A test checks that the committed `ur5.xml` equals the generator output.
- **`compiler angle="radian"` is explicit.** MJCF defaults to degrees, which would silently make the ±2π ranges ±0.11 rad.
- **Geoms are visual-only capsules with nominal UR5 masses.** They have no contact; contact is decided in T3, and the masses and radii are placeholders (check).
- **mujoco is an optional extra, pinned at 4.0.1.** This keeps the cluster environment unchanged until the aarch64 wheel is checked.

- **IK in numpy, not `mj_jacSite`.** The guide suggested MuJoCo's Jacobian; the numpy geometric Jacobian is identical (tested) and keeps T2 runnable without mujoco.
- **Closed-form IK as well as DLS.** DLS tracks paths (stays on the seed branch); the closed form picks the initial branch when only an EEF pose is known, and defines the branch label used to flag branch flips.
- **Damping scaled by the pose error.** Fixed damping near the elbow singularity (sin q3 = 0.06) stalled above the 1e-6 tolerance; the damping now fades as the error goes to zero.
- **The twin carries the EEF state open loop like Ctrl-World** (`next_state` of the adapter), not FK of its own joints, so both follow the same commanded path and IK problems show as flags, not drift.
- **Production conversion runs in float32** (`_convert_via_analytic_ur5_rot6d` disables autocast and casts to float32). This settles the float32 open problem: the twin uses float32 too, so it matches bit for bit.
- **Resampling 15 to 30 Hz uses quaternion slerp for rotation**, not linear axis-angle as the guide said. The twin calls the repo function, so this needs no code, only a guide correction.
- **Joint speed limit 180 deg/s on all joints** (UR5 CB3 value, check). Action step plausibility limits (5 cm, 0.35 rad per 1/15 s step) are guesses until the demo action statistics are read (check).

- **Camera naming resolved by reading (17 Nov): main = `d405_0_rgb`, wrist = `d435_rgb`, side/extra = `d405_1_rgb`.** Source: `CLOSE_DESKTOP_DROID_LAYOUT` / `CLOSE_DESKTOP_VERTICAL_LAYOUT` in `third_party/cosmos_framework/data/vfm/action/camera_layout.py:136`, consistent with the production config comment (main = D405_0, wrist = D435, extra = D405_1). The plan (`twin_implementation_plan.md`, item 9) and guide (section 1) say main = `d435_rgb`; that is wrong and should be corrected there. The terminal-goal reward remaps names again (`ctrl_world_source_mapping`), so the twin still keys views by physical camera name.

- **WP 1.1: exact `sqrt(0.5)` for the quarter-turn twists, not a tolerance in the test.** The intended rotation is exactly pi/2. glibc's `sin(float(pi)/4)` is correctly rounded (`...475`); the Windows libm returned `...476`, which happens to equal `sqrt(0.5)`. IEEE `sqrt` is correctly rounded everywhere, so the generator output is now the same on every platform. A test fakes a libm that is off by 1 ulp in either direction and checks that the MJCF is unchanged, so the property is tested on any single machine.
- **WP 1.1: the render tests add their camera with `MjSpec`**, so the committed `ur5.xml` (pure kinematics) stays unchanged. The real cameras come with T4 (WP 3.1).
- **WP 1.1: `TwinRenderer.render` does not call `mj_forward`.** The caller keeps `data` up to date, and rendering never changes the simulation state. It returns a new array each call.
- **WP 1.1: `tests/conftest.py` sets `MUJOCO_GL=egl` on every Linux run, not only when `DISPLAY` is unset.** This machine has `DISPLAY=:1` even over SSH, so a "headless only" rule would not have triggered here. An explicit `MUJOCO_GL` still wins.
- **WP 1.1: the render tests skip, rather than fail, when no OpenGL context can be created.** The check is a bare `mujoco.Renderer`, separate from `TwinRenderer`, so a bug in the twin code still fails. The skip reason is printed by `-ra`; on this machine the tests run (no skip).
- **WP 1.1: the timing is a `__main__` block in the test file**, so the recorded number comes from the same scene as the tests, without a separate script.

- **WP 1.2: roadmap acceptance 6 for option B replaced (decided with you, 25 Nov).** "Trusted members' advantages do not grow when others are distrusted" is false under A and B (counterexample: 0.97 -> 1.66 under B, 3.47 under A). Tested instead: B's scale does not depend on the weights, and at the last chunk sum_i A_B^2 cannot exceed its full-trust value; the counterexample is pinned. Derivation in `notes/d1_scale_policy.md`.
- **WP 1.2: weights are validated in (0, 1], or in [w_min, 1] when `w_min` is passed.** Strictly positive weights are what make m_k defined (eq. (20)). The floor itself belongs where the weights are built (WP 1.4, 1.5), so WP 1.5's open question (clip p*g at w_min or not) stays open instead of being decided here.
- **WP 1.2: all groups must have the same size >= 2**, as in both existing functions (fixed `group_size`). This lets the code gather groups into a `[T, groups, G]` tensor laid out exactly like the old reshape, which is what makes the w = 1 parity bit-exact.
- **WP 1.2: all members enter m_k, the mean and the std, whatever their loss mask**, as in the existing functions; the mask multiplies the output only. Dtype: computed in the input dtype, returned as float32 times the mask, as before.
- **WP 1.2: the private `_impute` and `_normalise` are the test-only path for w = 0.** The public functions reject w = 0; tests import the building blocks instead of a bypass flag.
- **WP 1.2: under B, a distrusted reward still sets the scale.** With w = 0 it leaves the centred returns (P14 (c)) and, under A, the advantages unchanged; under B it still changes them through s_k. Exact neutrality of the advantages is a property of A only (tested, and in the note).

- **WP 1.3: change features are formed per view, then averaged.** The proposal averages the unit-normalised features over cameras before eq. (11); the roadmap asserts unit norm in `change_features`. Both hold in the order per-view `change_features` -> `average_views` -> `d_tilde`, because eq. (11) is linear (tested). The P4 (b) bound still holds after averaging: an average of vectors of norm <= 2 has norm <= 2 (tested).
- **WP 1.3: the P4 (c) test uses offsets that keep the features unit-normalised.** A generic offset b would be rejected by the unit-norm check. Unit features stay unit under a constant b exactly when they lie in a slice phi . u = beta of the sphere and b = -2 beta u (a reflection); the test builds such features.
- **WP 1.3: `window_index` takes distinct integer positions only** (the windows T_k of chunk k within the video measured from frame 0, as eq. (16) needs). Boolean masks are rejected, since a short mask would silently be read as indices.
- **WP 1.3: `grounded_scores` loops over the K twin samples (K^2/2 pairs for kappa)**, calling the same distance as `d_tilde`, so S equals the minimum of `d_tilde` exactly. Cost at production size is (check) once K and the feature size are known (WP 4.2).

- **WP 1.4: the no-verdict probe weight is floored at w_min (decided with you, 26 Nov).** Eq. (19) gives σ(α_w(log s_W − log s0)), which goes to 0 as s_W → 0. The roadmap (WP 1.4 test 5, WP 1.5 test 4) and Step 8.2 ("since w_min > 0, Σ w > 0") assume p ≥ w_min, and `trust.py` rejects w = 0. `probe_weight` returns max(w_min, σ(...)): a candidate without a verdict never weighs less than a proven failure. Equal to eq. (19) wherever σ(...) ≥ w_min.
- **WP 1.4: `probe_weight` takes one scalar s_W (decided with you, 26 Nov).** The proposal defines s_W per probe, but eq. (19) uses one per candidate. How to choose it from J probes is open until WP 2.2 (see open problems).
- **WP 1.4: when a candidate's probes fail in different ways, `combine_probes` reports them in a fixed order:** wrong reaction, then invents an effect, then ignores the action. The result does not depend on the order of the probes. Every failure gets w_min, so this only affects the E1 tables.
- **WP 1.4: `common_seed_effect(q_a[R], q_alt[R])` was added (P6)**, which is not in the roadmap's list. The P9 sign-error test then runs package code on simulated common-seed runs (a shared seed effect plus independent noise), not only numpy.
- **WP 1.4: σ_W = 0 is allowed.** s_W = ∞ for τ̂ ≠ 0 and 0 for τ̂ = 0, the limits of |τ̂|/σ. s0 > 0 is required, so a significant response always has a sign; `verdict` rejects "significant with sign 0".
- **WP 1.4: strict wiring checks.**
  - `probe_weight` needs a label exactly when the candidate is probed.
  - `phase_ok`, `probed` and `w_significant` must be bools.
  - η0 ≥ 0.

  A wiring error then fails loudly instead of producing a plausible weight.
- **WP 1.4: `null_action_label` has no phase argument.** By P8 the twin's state does not move under the null action, so the twin is sure of no effect whatever the phase map; this needs η0 > 0. The label is reported for RQ1 and never enters the weights.
- **WP 1.4: ranking agreement conventions.**
  - Each unordered pair i < m counts once.
  - The decisive mask must be symmetric and boolean.
  - A decisive pair with Δ_S = 0 is rejected.
  - NaN when no pair is decisive.

  The rule that makes a pair decisive is left to the audit (WP 5.3).

- **WP 1.5: w = p·g is not clipped at w_min (decided with you, 26 Nov; the roadmap's "ask").** As in eq. (18), w ∈ [w_min², 1]. It goes below w_min only at chunk 0, when the probes failed and the rollout diverged at chunk 0. It is always > 0, so m_k of eq. (20) is defined.
- **WP 1.5: soft grounded term = logistic around q_α on the running max (decided with you, 26 Nov).** g_k = w_min + (1 − w_min)·σ((q_α − R_k)/scale), where R_k is the running max of S_j/m_j over the non-abstaining chunks j ≤ k, and g_k = 1 while there is none. It keeps "from k* on, distrusted" and tends to the hard step as scale → 0. It needs `q_alpha` and `abstain` in addition to the roadmap's `S, m, scale`. A `k_star` that disagrees with those inputs is rejected, so the hard and soft arms agree on which candidates diverged.
- **WP 1.5: the conformal rank is computed in exact rationals,** with α read as the decimal it prints as (0.1 is 1/10). Plain floats give ⌈10·(1 − 0.7)⌉ = 4 instead of 3.
- **WP 1.5: a rollout on which the twin abstains at every chunk has T = −inf and is never flagged.** The same rule applies to calibration demonstrations, so −inf is accepted in `conformal_threshold` (it keeps T exchangeable). Many such demonstrations would lower q_α.
- **WP 1.5: added beyond the roadmap's list**, so that each rule exists once:
  - `abstains`: the same abstention rule for calibration and test;
  - `conformal_rank`;
  - `calibrate`/`Calibration`: acceptance 5 needs a function that sees the ids;
  - `combined_weights`: acceptance 4 needs w = p·g as code;
  - `RefereeDefaults`/`DEFAULTS`: frozen, s0 = 2, α = 0.1.
- **WP 1.5: split rule.** The ids are sorted, then permuted with `numpy.random.default_rng(seed)`; with an odd count the calibration half gets the extra one; each half is returned sorted. numpy does not promise the same stream across versions, so the split that was used must be recorded with the calibration.
- **WP 1.5: `per_chunk_scale` takes the median over all fitting demonstrations per chunk**, including chunks where a demonstration abstains, since the proposal does not exclude them (check against Step 7.3's intent). A zero median raises.
- **WP 1.5: chunks are 0-based (k = 0..N−1); `k* = None` stands for ∞.** `appearance_floor` uses numpy's default (linear) percentile.

- **WP D.1: the site is built from `docs/code/` only** (`docs_dir`), not from `docs/`, which also holds the thesis notes, the `.tex` sources and a run output. Repo files outside `docs/code/` are named as code paths, not linked, because MkDocs cannot serve them. `book.pdf` is linked with raw HTML, since it exists only on the deployed site.
- **WP D.1: CI does not install the project.** Its dependencies include torch, and the docs need none of it. The pins come from `pyproject.toml` (docs extra, pytest, numpy); matplotlib is pinned in the workflow (O18). A build in CI therefore also proves that the API pages need neither torch nor MuJoCo.
- **WP D.1: the generator documents `src/twin/*.py` without `__init__.py`**, and it also writes a table of the imported names, so that the graph's edges can be read without opening the code.
- **WP D.1: source docstrings were not edited.** The two rendering defects found (O16) are listed with their one-line fixes.
- **WP D.1: the chapter skeletons carry their sources' section headings**, so that the PDF shows the structure and D.2 sees where each body goes. The macro clashes D.2 must resolve are listed in `open_items_and_deviations.md` (§2, WP D.1).

- **WP 2.2: ε is exactly the largest displacement, for every unit c.** The displacement is defined on the 15 Hz EEF path in frame W (t = 1..H; t = 0 is the current state) and normalised per direction, δ = ε B C / max_t ‖(B C)_t‖. A linear ε B c has a peak that depends on c, so it would not meet the proposal's "ε is the largest displacement" or acceptance 2. In metres, not centimetres.
- **WP 2.2: the patterns are b_j(s) = (1 − cos jπs)/2**, j = 1..3: zero displacement and zero velocity at t = 0, so the first step changes little; j = 1 ends displaced (the last frames enter the score), j = 2 returns to zero. c is laid out as C = c.reshape(n_basis, 3), row j the W-vector of pattern j.
- **WP 2.2: the rotation path comes from the repo's own functions, step by step**, in float64 (`_axis_angle_to_matrix`, `_rot6d_to_matrix`, the rotation-gain step), and the position change uses `solve`, not a transpose: `_rot6d_to_matrix` works in float32, so its output is orthonormal only to about 1e-7. The float64 round trip is then exact to 1e-15.
- **WP 2.2: admissibility is tested at the probe scale (O21, confirm).** a must be admissible itself; each candidate probe that leaves A_feas ∩ A_demo is dropped and logged; no probe only when none is left.
- **WP 2.2: the twin's two directions follow Definition 1.** Effect: the largest sign-consistent min_ϑ |τ_S| (0 if the samples disagree in sign). None: the smallest max_ϑ |τ_S|, among the other candidates. The twin's effect function is called on admissible probes only. J = 2, as in the proposal's budget.
- **WP 2.2: A_demo can be the policy's action box, Ctrl-World's state box, or both (O20).** `in_demo_range` checks what `stats` holds; the state box is checked on the converted 30 Hz states.
- **WP 2.2: the null action's gripper is read as Ctrl-World reads the state** (the repo's `state_to_ctrl_world_eef_state`, float32), so its converted states are bitwise constant. `rotation_mode="absolute"` is rejected.
- **WP 2.2: `probe_feasible` takes `eef_state0`** (the conversion needs it) and raises `NotImplementedError` when a scene is passed, until WP 2.3 adds the table-collision check.
- **WP 2.2: O8's default rule is implemented** (`candidate_s_w`): the effect probe's s_W, else the max. To confirm.
- **Data onboarding (30 Nov), yours:** stats and checkpoints are requested separately; V3 and O20 stay blocked on the production files. The dataset's `meta/stats.json` is **not** a substitute; its q01/q99 are recorded for comparison only. Symlink the whole dataset folder. Extract frame 0 of every episode per camera for the four tasks. Use the system ffmpeg via subprocess, frame-accurate by decode index.
- **Data onboarding, mine (review):**
  - O1 was settled from the values (FK check), not from names; the name hint (`*_joint_3cam` vs Ctrl-World's `*_eef_state_3cam`) is recorded as a hint.
  - The script uses only numpy, pyarrow, the twin's own FK and rotation helpers, and ffmpeg for all image I/O (Pillow is installed but not declared, so it is not used).
  - Relative symlinks, so the repo can move.
  - The first frames take 626 MiB, more than the "few MB" estimated in Stage 1, because all 1,470 frames are full-size PNGs.

## In progress

**WP 3.3 (`docs/thesis/wp33_camera_fit_spec.md`, 10 Dec; replaces WP 3.3 in roadmap §4, now a one-line pointer): the main and side cameras from robot silhouettes. Run to the end (10 Dec), and neither camera is accepted: the side camera fails Part A (A1, A2); the main camera passes Part A, B1 and B3 but fails B2. Both keep their placeholders and the config is unchanged. Your decision: "Exact next step".** Step 0b stopped at first (0 frames kept) and ran again after your decision.

**Step 0a, which links each camera sees (10 Dec, before Step 0b).** Looked at: the 37 WP 4.3 overlays per camera (frame 0), and 5 mid-episode frames per camera: fitting-half episodes 5, 12, 19, 29, 38 at frame ⌊L/2⌋ (153, 149, 146, 144, 130). These 10 frames had no mask yet, so SAM 3 ran on them with the frozen config. By eye, next to link-coloured renders of the same joints at the placeholder cameras. Local only, `laptop_data/other/camera_fit/step0a/` (the side camera shows people). "Reliably" is read as: covered in (nearly) every frame in which the link is in view, at frame 0 and mid-episode.

| Link | `d405_0` (main): frame 0; mid-episode | `d405_1` (side): frame 0; mid-episode |
|---|---|---|
| `base`, `shoulder_link`, `upper_arm_link` | covered 37/37; **1/5** | **0/37**; covered 5/5 |
| `forearm_link` | out of view; covered 5/5 | out of view; covered 5/5 |
| `wrist_1_link` | out of view; covered 5/5 | out of view; **missed in 3 of 5** (it stands behind the forearm) |
| `wrist_2_link` | out of view; covered 5/5 | out of view; covered where in view |
| `wrist_3_link`, `gripper` | covered; covered 5/5 | covered; covered 5/5 |

- **`robot_links` of `d405_0`: `forearm_link`, `wrist_1_link`, `wrist_2_link`, `wrist_3_link`, `gripper`.** Excluded: `base`, `shoulder_link`, `upper_arm_link`.
- **`robot_links` of `d405_1`: `forearm_link`, `wrist_2_link`, `wrist_3_link`, `gripper`.** Excluded: `base`, `shoulder_link`, `upper_arm_link`, `wrist_1_link`.
- The shoulder rows are measured: the share of a fixed image box on the static shoulder housing that the mask covers is 0.94-0.97 (main, frame 0), 0.00-0.08 in four and 0.95 in one (main, mid-episode), 0.00 (side, frame 0), 0.89-0.93 (side, mid-episode). Which mesh link each real part is: by eye (check).
- **Two things the spec does not foresee:**
  - **The shoulder's coverage flips within an episode, in opposite directions on the two cameras.** Excluding a link takes it out of the rendered mask only. Where SAM 3 does find it, its pixels stay in the observed mask as a fixed error.
  - **SAM 3 counts the white wrist bracket as robot**, on both cameras, and at frame 0 of the side camera the robot cable too. Neither is in the twin.

**Step 0b, the frames (10 Dec, run once, as the spec says): 0 frames kept on both cameras, against at least 20 (fit) and 10 (held-out). Both cameras stop.** Speed = distance between the TCP at frames f − 2 and f + 2 over 4/30 s; border share = border pixels over the robot mask's boundary pixels; gap = smallest distance between the two masks. SAM 3: the frozen config's robot and laptop prompts, 60 images, 20.7 s, commit `31cb7e62`, the frozen checkpoint. Local: `laptop_data/other/camera_fit/step0b/` (script, masks, `report.json`).

| | Fitting half | Calibration half |
|---|---|---|
| Wanted per camera | 120 | 60 |
| Frames at ≤ 20 mm/s (home rows out), all taken | **19** | **11** |
| `d405_0`: robot found / gap ≥ 10 px / border ≤ 5 % / **kept** | 19 / 9 / 3 / **0** | 11 / 1 / 4 / **0** |
| `d405_1`: robot found / gap ≥ 10 px / border ≤ 5 % / **kept** | 19 / 12 / 0 / **0** | 11 / 6 / 0 / **0** |
| Border share, min / median / max: `d405_0` | 4.2 / 12.6 / 22.9 % | 3.2 / 17.0 / 28.8 % |
| Border share, min / median / max: `d405_1` | 8.3 / 17.8 / 24.3 % | 7.3 / 18.4 / 25.3 % |

Why, rule by rule:
1. **Speed.** The arm almost never moves at ≤ 20 mm/s: the median speed per episode is 46-85 mm/s. With fewer than 20 fitting-half frames, both cameras stop before any mask is looked at. Frames available (fit / calibration): 30 mm/s 77 / 68; 40 mm/s 455 / 560; **50 mm/s 1,368 / 1,521**; 60 mm/s 2,279 / 2,510. (A window cut short at the episode's ends gives 31 / 21 at 20 mm/s, but the extra frames look like frame 0, where all 37 masks per camera fail the border rule.)
2. **Border.** The arm always leaves the image, so the image border always cuts its mask. The renderer cuts the twin's arm at the same border, so the cut by itself costs no IoU.
3. **Gap.** It passes 10 of 30 frames on `d405_0` and 18 of 30 on `d405_1`: usable, but it shrinks the sample.

**For your decision (nothing changed yet; a new Step 0b would be run 2):**
- **(a) Speed limit 50 mm/s.** A one-frame offset (33 ms) then moves the TCP by at most 1.7 mm; R4 measures the effect of the offset.
- **(b) Drop the border rule.**
- **(c) The main camera's link list: all eight links**, instead of Step 0a's five. The gap rule turns out to select the frames in which the shoulder's coverage is constant: on `d405_0` the mask covers the housing in all 10 frames that pass it (and in all 37 first frames), on `d405_1` in none of the 18. The side list can stay. Few frames, so run 2 must check it again before the fit (check).
- **(d) A frame with no laptop found is dropped**, instead of counting as apart. Of Step 0a's four main-camera frames that lose the shoulder, the gap rule drops two (the masks touch); in the other two (episodes 5 and 29) SAM 3 finds no laptop although the gripper is at the lid, so the rule as written keeps them.
- **A risk for B1 on `d405_1`:** the wrist bracket is a visible part of the observed mask and is not in the twin, so 0.85 may be out of reach even for the true camera (by eye, not measured (check)).

**Your decision (10 Dec, before run 2): (a)-(d) approved, as run 2 of Step 0b.** Speed ≤ 50 mm/s; no border rule; all eight links counted on `d405_0`, the side list as in Step 0a; a frame with no laptop found is dropped. The gap rule and the rest of Step 0b stay as in the spec. B1 stays as written: if `d405_1` fails it because of the wrist bracket, that is reported. **Fixed before run 2:** a camera left with fewer than 20 fit or 10 held-out frames gets 80 mm/s instead; if that is still too few, report and stop for that camera. **Standing permission** for rules that only select frames, episodes or samples: in `CLAUDE.md`, method rules.

**Step 0b, run 2 (10 Dec), and one more frame rule.** Local: `laptop_data/other/camera_fit/step0b_run2/`. Candidates at ≤ 50 mm/s: 1,368 (fitting half), 1,521 (calibration half); 120 and 60 picked; SAM 3 on the 360 images with the frozen config.

| | `d405_0`: fit / held-out | `d405_1`: fit / held-out |
|---|---|---|
| Frames picked | 120 / 60 | 120 / 60 |
| Robot found; laptop found | 120, 114 / 60, 52 | 120, 119 / 60, 60 |
| Kept by run 2's rules (laptop found, gap ≥ 10 px) | 55 / 24 | 48 / 27 |
| **Kept with the link rule (below)** | **32 / 16** | **46 / 27** |
| **Final sets (first 40 / 20)** | **32 / 16** | **40 / 20** |

- **The added rule (under the standing permission; before any fit or criterion):** a frame is kept only if its mask agrees with the camera's link list about the shoulder housing: the mask covers ≥ 90 % of a fixed image box on the housing on `d405_0` (counted), ≤ 10 % on `d405_1` (not counted).
- **Reason:** (c) above was wrong. In 23 of `d405_0`'s 55 fit frames and 8 of its 24 held-out frames the mask misses the housing, although the gap rule keeps the frame; counting the link there would be a fixed error. On `d405_1` the rule drops 2 frames. No frame lies near the limits except 3 + 1.
- **By eye (contact sheets of the first 40 fit frames):** on `d405_1` the kept frames show only the gripper and wrist at the top edge, with the bracket and the cable in the mask; the forearm is out of view in almost all of them.

**How the criteria are evaluated (fixed 10 Dec, before any fit on these sets; my reading where the spec leaves a detail open):**
- **Links:** `d405_0` all eight; `d405_1` `forearm_link`, `wrist_2_link`, `wrist_3_link`, `gripper`.
- **Synthetic masks (Part A):** the true camera's mask of the counted links; with probability 0.1 one counted link that shows in that frame is removed; then the boundary is eroded or dilated (equal chance) by 0, 1 or 2 px (equal chance, Euclidean distance; the image border is not a boundary). Fit and held-out masks alike. Doubled (R1): 0.2 and 0-4 px. Seed 20261210.
- **Initial guesses:** 10 per camera, seed 20261211: each position axis ± 5 cm, a rotation within ± 5° about a random axis, f ± 10 %, cx and cy ± 20 px, all uniform. A1 has the same poses with the true intrinsics.
- **The 5 starts of a fit:** the initial guess itself, and 4 guesses drawn around it with the same ranges (pose only in A1), seed 20261212. Nelder-Mead: each start at quarter resolution, the best two then at full resolution; the lowest full-resolution loss wins. The optimiser is developed on other frames and seeds.
- **Errors:** position = distance between the camera centres; rotation = geodesic angle; workspace reprojection over the 27 points: x from 10 cm behind the base's rear edge to 10 cm in front of its front edge, y ± (half the width + 10 cm), z = 0, 15, 30 cm, in the placeholder laptop's frame (yaw 160.3°).
- **A1, A2:** every one of the 10 inits. **A3:** on each of A2's 10 fits.
- **Part B:** the fit starts from the placeholder; B1 and B3 judge that fit. B2 adds 10 fits from perturbed placeholders (the ranges above); "the best one" is the lowest fit-set loss among the 11.
- **B3, the side of the robot:** `d405_0`: the camera centre lies in front of the laptop's front edge (placeholder pose); `d405_1`: beside the laptop, on the placeholder's side (+y of B), outside the base's width. Both above the table, with the laptop's middle in front of the camera.

**Tests first (10 Dec), shown failing before the module:**
```text
$ python -m pytest tests/test_twin_camera_fit.py -q
E   ImportError: cannot import name 'camera_fit' from 'twin'
1 error in 0.19s
```
Then `src/twin/camera_fit.py` and `scripts/camera_fit_run.py`: 34 passed in 26 s. Before that, one of the first-run failures was real: the coarse stage moved a start that was already at the truth by up to 0.06 px (limit 0.05), so the full-resolution stage now begins at the better of the guess and the coarse result. The optimiser was developed on other frames (rejected ones) and other seeds, then frozen. SciPy 1.17.0 imports in the main environment.

**Part A (10 Dec, run once per camera): `d405_0` passes A1-A3; `d405_1` FAILS A1 and A2 and stops: it keeps its placeholder, and Part B is not run on it.** Worst value over the 10 initial guesses:

| # | Quantity | Limit | `d405_0` (main) | `d405_1` (side) |
|---|---|---|---|---|
| A1 | position | 3 mm | 0.13 mm | 2.55 mm |
| | rotation | 0.1° | 0.012° | **0.132°** |
| | workspace reprojection, median | 0.5 px | 0.04 px | **0.54 px** |
| | **verdict** | | **pass** | **FAIL** (1 of 10 inits out) |
| A2 | workspace reprojection, median | 1.0 px | 0.10 px | **2.10 px** |
| | workspace reprojection, max | 3.0 px | 0.53 px | **6.87 px** |
| | f | 1.5 % | 0.15 % | **2.72 %** |
| | cx; cy | 5 px | 1.81; 0.65 px | **15.4; 37.0 px** |
| | position | 15 mm | 1.2 mm | **20.3 mm** |
| | rotation | 0.3° | 0.18° | **3.8°** |
| | **verdict** | | **pass** | **FAIL** (10 of 10 inits out; every one on rotation) |
| A3 | held-out IoU change | 0.01 | 0.0000 | 0.0044 |
| | **verdict** | | **pass** | **pass** |

- **Why the side camera fails: the data, not the optimiser.** 9 of its 10 A2 fits end at a lower loss than the true camera (0.0796-0.0799 against 0.0800), so the noisy masks do not pin the camera down. They are small (the real ones: median 9,236 px, against 46,918 px on `d405_0`) and lie in one place at the top edge, where a turn of the camera and a shift of cx, cy look the same.
- **R2, time per fit** (6 at a time on the RTX 4070): `d405_0` 235 s (152-291), `d405_1` 275 s (234-385).
- **What Part A does not show:** the observed masks come from the same renderer as the fit and the noise has no systematic part, so errors like the bracket's are not in it. `d405_0`'s very small errors measure how well the poses determine the camera, not how accurate the real fit is. B2 is closer to that, but a systematic error moves all its fits alike, so it does not show there either.

**Part B on `d405_0` (10 Dec, run once, 11 fits on 32 frames): B1 and B3 pass, B2 FAILS. By the rule the placeholder stays; `configs/twin_cameras.json` is unchanged, and no camera is fitted.**

| # | Result | Verdict |
|---|---|---|
| B1 | median IoU 0.891 on the held-out set (≥ 0.85), 0.906 on the fit set, difference 0.015 (≤ 0.03) | **pass** |
| B2 | workspace reprojection to the best fit, median per fit: 0.36, 0.57, 0.39, 0.52, 0.68, 0.40, 0.73, **1.06**, **1.51**, **1.61** px (≤ 1.0); 1.06 is the fit from the placeholder itself | **FAIL** (3 of 10) |
| B3 | f 393 px; cx and cy 19 and 46 px from the centre; in front of the laptop, above the table, looking at it | **pass** |

- **What B2's failure looks like.** The 11 fits lie close together: f 389.8-394.4 px, cx 299-306, cy 283-287, positions within 6 mm, rotations within 0.8°. Their losses differ by 0.0001 (0.0983-0.0984), about 5 px of mask per frame. So the masks hardly tell cameras apart that differ by 1-2 px over the laptop. Whether a longer search would bring the fits together is not known (check): that is a change after seeing the result, so it was not tried.
- **cy is 46 px from the image centre**, inside B3's wide bound but large for a real camera (check). The fit may be using cy to absorb something the twin does not model.
- **R3, distortion: cannot be judged.** The IoU falls with the centroid's x (correlation −0.59) and y (−0.66), but all 48 centroids lie in one area, 148-201 px from the image centre, so this is as likely the bracket and tape coming into view as distortion (O47).
- **R4, time offset (O40): no sign of one at the ±2-frame level.** Held-out median IoU with the joints shifted by −2, −1, 0, +1, +2 frames: 0.8905, 0.8915, 0.8911, 0.8874, 0.8845. Flat within 0.001 from −2 to 0, lower after; slow frames give this test little power.
- **R5, by eye (5 held-out overlays, local):** the base and shoulder match to the pixel. Near the camera the gripper does not: the real tape reaches about 20 px further than the twin's block, SAM 3 fills the holes between the linkages, the bracket is missing in the twin, and in the frame with the gripper closest (episode 21, frame 13, IoU 0.79) the whole gripper is 10-15 px off. For the midterm: `laptop_data/other/camera_fit/midterm/main_ep003_f86_fit_not_accepted.png`, no person visible (by eye). **It shows a fit that failed B2, so say so if you use it.**
- **R6, fitted against placeholder:** f 393.2 / 600 px; cx 300.9 / 319.5; cy 285.8 / 239.5; position (−0.665, 0.015, 0.452) / (−0.95, 0.11, 0.65) m; 0.36 m and 14° apart.

**R1, `d405_0` only (10 Dec, report only; not run on `d405_1`, which had stopped).** A2 again (10 inits each): median (worst):

| Frames, noise | Reprojection, median | max | f | cx | cy | Position | Rotation |
|---|---|---|---|---|---|---|---|
| 5 | 0.31 (0.53) px | 0.95 (2.24) px | 0.42 (1.33) % | 2.1 (4.1) px | 3.4 (11.2) px | 2.2 (9.7) mm | 0.38 (1.02)° |
| 10 | 1.51 (1.97) px | 7.50 (8.97) px | 3.87 (4.45) % | 22 (28) px | 4.6 (13.3) px | 26 (31) mm | 2.2 (2.8)° |
| 20 | 0.04 (0.09) px | 0.14 (0.37) px | 0.05 (0.13) % | 0.3 (1.6) px | 0.1 (0.6) px | 0.4 (1.2) mm | 0.05 (0.15)° |
| 32 (A2 itself) | 0.09 (0.10) px | 0.43 (0.53) px | 0.13 (0.15) % | 1.7 (1.8) px | 0.5 (0.6) px | 1.0 (1.2) mm | 0.16 (0.18)° |
| 32, **doubled noise** | 1.33 (1.69) px | 4.84 (5.27) px | 0.27 (0.44) % | 4.9 (6.8) px | 6.4 (7.6) px | 6.6 (7.8) mm | 0.82 (0.99)° |

- **`d405_0`'s pass is not robust: with the noise doubled it would fail A2** (reprojection, cx, cy and rotation).
- **The numbers do not fall steadily with the frames** (10 frames are worse than 5). All ten inits of a row share one draw of the noise, so a row says how well the optimiser agrees with itself on that draw, and little about other draws. The same holds for A1-A3 as the spec defines them.

**Deliberate breaks (10 Dec; in a copy of the repo, `tests/test_twin_camera_fit.py` run for each):**

| Break | Caught by |
|---|---|
| 1 excluded links counted in the loss | `test_the_loss_counts_only_the_counted_links`; also 3 renderer tests |
| 2 cx and cy swapped in the vector | `test_wrong_intrinsics_are_recovered` (A2 in small); also the round trip and 3 fits |
| 3 calibration-half frames in the fit set | `test_the_sets_keep_the_halves_apart`, also with the check's own line removed (3b) |
| 4 held-out set equal to the fit set | `test_the_sets_keep_the_halves_apart` |
| 5 the reprojection with the same camera on both sides | `test_a_one_degree_error_moves_the_workspace`; also the behind-the-camera test |
| 6 the synthetic noise not applied | `test_noise_changes_the_masks_by_the_expected_amount`; also 2 more |
| 7 the laptop-separation rule ignored | `test_a_frame_is_kept_only_if_it_is_usable` (both overlap cases) |
| 8 an optimiser that returns its start | `test_a_wrong_pose_is_recovered_with_known_intrinsics` (A1 in small); also A2 in small |
| 9 the principal point's sign | the renderer tests at an off-centre camera; also A2 in small |
| 10 the config's up vector flipped | `test_a_fit_goes_into_the_config_and_comes_back` |
| control: the union by `\|` instead of by counting | **not caught** (34 passed), as it should be |

**Docs (10 Dec):** `docs/code/` (files, flows, types, testing, layout, deps, a page for `twin.camera_fit`); book chapter 04, "Measuring a camera with the robot"; `open_items_and_deviations.md` (O28, O40, O42, new O47, the WP 3.3 table); `CLAUDE.md` (the standing permission). After the runs, two long lines of `scripts/camera_fit_run.py` were wrapped for the linter.

**Checks (10 Dec):**
```text
$ python -m pytest tests/test_twin_*.py -q
500 passed in 132.02s (0:02:12)          (466 + 34)
$ python scripts/make_code_deps.py --check
docs/code/deps.md is up to date
$ python -m pytest tests/test_docs.py -q
24 passed in 0.30s
$ mkdocs build --strict
INFO    -  Documentation built in 2.74 seconds          (exit 0)
$ make -C docs/book                                     (TinyTeX; exit 0; 90 pages)
Overfull \hbox (3.86995pt too wide) in paragraph at lines 6--6   (as before)
$ ruff check; ruff format --check                       (the new and changed files)
All checks passed!   4 files already formatted
```

## Open problems

- **WP 4.3 (8 Dec, done), open problems:**
  - **S5 failed on the main camera's laptop** (25 of 37), accepted as failed (O44): nested laptop parts pass the frozen 0.05 in 10 frames (the kept top instance looks like the whole laptop, check), and 2 frames (episodes 31, 37) have no laptop. **The WP 3.2 spec must fix, before its first run, how the initialiser treats `count_mismatch` masks and missing main-camera laptops.**
  - **For WP 3.2 and 3.3:** compare `laptop` with the rendered union of lid and base, `lid` with the rendered lid (O43); render only the robot links SAM 3 sees on the side camera (O42); the cups TaskConfig excludes the desk cup (V33).
  - **The wrist camera's robot** is missed just under 0.3 in at least one frame (Push-T episode 27; report only).
  - **The video mask under the gripper** cannot be judged at the strip's quarter size (check, WP 3.3).
  - **Report only, noted:** the side camera finds 6 cups ≥ 0.5 in 50 of 97 cups frames (5 expected, V33); the wrist camera finds a laptop at 0.63-0.71 in 2 laptop frames (0 expected); robot pieces sit right at 0.3 (the highest below is 0.297-0.299 everywhere).
  - **Assumed, not verified:** the other tasks' `d405_rgb` is the same physical camera as the laptop's `d405_0_rgb` (check).
- **Lab answer (8 Dec), open problems** (details in `open_items_and_deviations.md`):
  - **Which checkpoint is missing** (O24): the PDF reports the policy at iter 500 as available and Ctrl-World as lost. Sichao's message says the Cosmos checkpoint was not saved. Asked (check).
  - **Ctrl-World may be retrained:** the audited model would then not be AWYI's (new deviation, pending). Asked for the original recipe, its config and its episode list. It also decides O23 and O30 for the retrained model.
  - **F2 will fail the hash check** (O39): it was overwritten at the resume to iter 1000. Your call on arrival.
  - **No calibration exists** (O28): the extrinsics come from WP 3.3, with the camera-state offset as an extra parameter (O40). The intrinsics are requested (8 Dec). The D405 serial → key mapping is still open, and the lab code does not settle it.
  - **The frame period is in question** (V28, report only): the rows look like one loop iteration each, not a 20 Hz loop resampled to 30 Hz. Either the loop ran near 30 Hz, or the time axis is 1.5× too fast (check with the lab). If it is too fast, every lag in ms (V27, M1's 67 ms delay) and the policy's 15 Hz windows describe a faster world than the real one. Nothing was changed.
  - **`servoJ` in the demos, `servoL` in deployment** (O41): M1 holds for the demos only; E4 needs `servoL` data or parameters. Which controller stage the twin runs in E1-E3 is open.
  - **No answer recorded yet** on the base models, the gripper (O27), the laptop, joint limits, table height, the EEF-state offset (V26) and depth.
- **WP 3.4 + 6.2 (4 Dec, done), open problems:**
  - **Your decisions:** O36 (kp, kv; the R5 numbers are in); O38 (how Step 5.1 fits p(ψ): the random search plus refine reached 0.5° in 2 of 5 synthetic targets).
  - **Two main ψ parameters are invisible in demos** (hinge damping, μ base-table; O37); the hinge friction is visible only from the 55° start. Step 5.1 will leave them near the prior; verdicts that hinge on them must hold over it.
  - **The 1° / 2 mm visibility thresholds are provisional** until WP 3.3 gives the side camera's precision; the table should be re-read then.
  - **θ_snap is visible in demos**, but only through the lid angle per frame (WP 3.3); the lab question (does the T430 snap shut?) stays open (O33).
  - **The session has run with a scene and a controller only in C6** (two free-space chunks); running it with the samples of Θ is T7.
  - **Not checked:** the controller's fit on the other three tasks (duck, Push-T, cups: EEF states only, no joint backup); whether the lab's controller differs between datasets (check).
- **WP 2.3 (2 Dec, done), open problems:**
  - **The spec file in the repo is still the 15:44 version** (no "Step 0 outcome", the old §1 placement and lid-angle rows): your updated copy did not reach `docs/thesis/wp23_scene_spec.md`. The decisions are recorded here, in the config and in `open_items_and_deviations.md`; copy the updated spec before the commit.
  - **Your decisions pending:** the servo yields under load (O36; kp, kv unchanged); bake at 229 or 255 (O35); θ_hold,min (O33); the tape during E4 (O35, lab).
  - **Placeholder geometry:** episode 24's lid started lower than 45° (O31): the per-episode lid angle comes from WP 3.2; the mount offset implied by the TCP is 6.31 mm (O34, lab); the soft joint limit (V31); the reset drop turns the lid 0.35° (V32); noslip's over-hold band (V30).
  - **The session has not been run with a scene** (`TwinSession` with `LaptopScene`): the call path exists (`docs/code/flows.md`), the integration with Θ is T7.
- **WP 6.3 (1 Dec, closed), open problems:**
  - **The hinge is not measured** (O31): it needs the lid angle per frame from the calibrated side camera (WP 3.3, after O28). Until then the twin's laptop uses the PSREF dimensions (O2).
  - **The closed-lid check cannot separate the table height from the TCP-to-fingertip offset** (both move the gap 1:1). The table height is requested from the lab (O2); the fingertip offset needs the 2F-85 drawing and the mount (O27).
  - **Five closed-lid heights above 38 mm** (episodes 0, 1, 6, 19, 21; max 49 mm): why the lowest point is not on a flat closed lid is open (check by eye in the side camera).
  - **The descent start mixes two events** (the start through the air, or a sideways jog part-way down); four episodes not found (2, 7, 9, 34).
  - ~~`geometry.json`'s yaw statistics wrap at ±180°~~: fixed on 2 Dec (WP 6.3 fix).
  - **Report-only idea for WP 6.2 (V29):** the fitted controller's tracking residual may grow when the fingers meet the lid, which would mark the contact the path does not show (check).
  - **Finger-lid friction** (taped fingers) is a candidate parameter of ψ for Step 5.1, next to hinge friction and damping (O32).
- **Data onboarding (30 Nov), open problems** (details in `open_items_and_deviations.md`):
  - **The six production files are missing** (O24; paths and what each blocks: `data_inventory.md` §4.1). Blocked: WP 4.1, V3, O20, O22, T6 and Step 5 replays, the cluster smoke run.
  - **No camera calibration** (O28): ask the lab to read the intrinsics from the serials; extrinsics and the wrist `T_EC` may have to come from WP 3.3.
  - **Decided 1 Dec:** O25 (a) stratified, O26 (a), V4 W = B; the split is stored (V15).
  - **Requested from the lab on 1 Dec:** the six files and the base models (O24), calibration (O28), the gripper (O27: Robotiq 2F-85 or 2F-140, mount), the laptop (O2: T430?), joint limits and table height, training data (O23), the EEF-state offset (V26), timing (V28).
  - **Checks for WP 6.1:** done on 1 Dec (V24, V25, V27 measured; V26 stays with the lab).
- **WP 6.1 (1 Dec), open problems:**
  - **The round-trip rotation max failed** (4.5e-3 rad > 1e-3; 3 targets within 1e-4 rad of π): **accepted on 1 Dec** as production's float32 limit near π (V14 (a)).
  - **The tracking threshold is weak:** the median over all frames is set by the recorded waypoints. On the interpolated frames it is 0.90 mm. **Decided 1 Dec:** tracking errors are reported per frame type from now on (V14).
  - **Ctrl-World's rotation conditioning jumps between branches** in 45 % of the policy windows, and 24 % of its targets sit on the other branch from the dataset (new O30). Whether this is off-distribution depends on what Ctrl-World was trained on (O23); F5's rx range will show it.
  - 80 of the policy's 9,379 windows end on a home target (V25). Whether the policy trained on them depends on the production config (F2) (check).
  - The window tolerance and stride are the dataset class's defaults (check against F2).
  - **`data_awyi/` is not write-protected** (O29).
  - **`scripts/verify_no_weights.py` scans the working tree, not git.** It ignores `.gitignore` and already failed locally before this task (symlinks and `datasets`/`logs` folders inside `.venv`). The `laptop_data/` symlinks add four more lines. Nothing of `laptop_data/` or `data_awyi/` is tracked (checked with `git status` / `git ls-files` at the commit). Option: make the guard check `git ls-files` only (your call; not changed here).
- **Resolved 30 Nov (O1), kept for the record:** the delivered file holds EEF poses; the joints are in `file-000.parquet.bak_joint_to_eef_20260606`; FK check in `data_inventory.md` §2.1. The text below is the reasoning of 17 Nov, before the data.
- **Which representation is `observation.state` in `close_desktop_lerobot_joint_3cam`? (check, important; the repo cannot settle it, 17 Nov).** Two close-desktop dataset formats exist in the code with the same 7-D layout: EEF `[x, y, z, rotvec(3), gripper]` (`UR5EEFLeRobotDataset`) and joints `[q0..q5, gripper]` (`UR5JointLeRobotDataset`, both in `third_party/cosmos_framework/data/vfm/action/datasets/`). Evidence read:
  - For EEF: the resolved production config has `joint_action_adapter: none`, so `initial_image_state_representation: auto` resolves to `eef` and the first-frame `observation.state` seeds Ctrl-World raw as an EEF pose. The production policy (`ur5_eef_rel10d`, close_desktop) was trained by `UR5EEFLeRobotDataset`, which says the source `observation.state` is an absolute EEF pose and anchors the 10-D actions on it; the Ctrl-World stats are `..._eef_state_3cam`. The Push-T demo-chain script treats `observation.state` as EEF too (a different dataset).
  - For joints: the dataset name; the comment at `world_model_ctrl_world_env.py:2214` ("This dataset's observation.state is raw joint angles"); the older pi05 config reads the same path as joints through FK; production still sets `initial_joint_state_path` to the same path.
  - Which dataset root the policy was trained on is not recorded in the repo, and the dataset is not on this machine.
  - If it holds joints, production seeds Ctrl-World with joint angles as an EEF pose (the saturation bug described in the 2214 comment). It also decides how the twin gets `q0` and `T_WB`: from joints, `T_WB` follows from FK; from EEF only, `q0` comes from `initial_configuration`.
  - One-minute check where the data lives: `python -c "import json;f=json.load(open('<dataset>/meta/info.json'))['features'];print(f['observation.state'],f['action'])"` (LeRobot usually stores per-channel `names`). Without names: joints look like `-1.57, -1.9, ...`; an EEF pose has xyz within about +-1 m and a 3-value rotvec of norm <= pi.
- **WP 1.1 on Windows (check).** Run `python -m pytest tests/test_twin_*.py -q` (expect 188 passed after WP 1.5; the asset tests should pass since the file is unchanged) and the viewer by hand: `python scripts/twin_view.py`, `--demo-chunk`, `--replay <file>`. MuJoCo's own viewer also works: `python -m mujoco.viewer --mjcf=src/twin/assets/ur5.xml` (flag read from `--help` in 4.0.1; the window was not opened here).
- **Roadmap references checked on 25 Nov (Phase 1 Step 0), not fixed:**
  - the proposal PDF is now at `docs/thesis/thesis_proposal_final.pdf` (local only: `*.pdf` is gitignored). WP 1.2 citations (eq. (4), eqs. (18)-(20), Lemmas 1-2, P14, Step 8.3) were checked against it;
  - `grpo_action_suffix_advantages` takes `(rewards, loss_mask, dones, *, group_size, gamma)`, with contiguous groups, ε = 1e-6 hard-coded, and a float32 cast before the mask. The cross-rank `validate_and_compute_group_suffix_advantages` (`cross_rank_grpo.py:801`) keeps the input dtype and gathers groups with `index_select`. WP 1.2 verified that both agree bit for bit with the trust-weighted function at w = 1 (float32; member ids in column order within each group);
  - **Lemma 1 after imputation needs the done boundaries shared within a group** (fixed horizon). Whether production dones always are is (check, WP 5.1);
  - a third suffix-advantage function, `compute_grpo_action_suffix_advantages` (`third_party/rlinf_runtime/rlinf/algorithms/advantages.py:139`, success anchoring and dynamic gammas), is not mentioned in the roadmap; which one production uses for the close config matters for WP 5.1 (check).
- **Pre-existing ruff findings in `src/twin/robot.py`** (two lines over 100 characters, `zip` without `strict=`) and a missing blank line after two module docstrings; present at `f4f669e`, not touched in WP 1.1.
- **Gripper clip range** = `state_01[-1]`, `state_99[-1]` of Ctrl-World's `data_stat_path` (not in the repo); corrected in WP 2.2, it said the policy's `action_stats_path` (V3; the `AdapterConfig` docstring still says so, O19). Needed for exact parity on the gripper channel. 30 Nov: the file was not in the lab delivery (F5, O24).

- **Lab requests (critical path), not sent yet.** Updated list: `data_inventory.md` §4 (UR5 and the 0.18 m TCP are now settled by the data). The list of 17 Nov:
  - UR5 vs UR5e, the 0.18 m TCP and the real joint limits (±2π assumed).
  - Camera intrinsics and extrinsics.
  - Laptop dimensions.
  - Gripper geometry.
  - Which episodes Ctrl-World was fine-tuned on.
- **`T_WB` is unknown.** The robot base currently sits at the world origin; it is estimated from demos (T2/section 8) or given by the lab.
- **float32 in production: verified by reading** (see decisions). The repo FK reference stays float64; the action conversion is float32 on both sides.
- **mujoco aarch64 wheel on the GH200 nodes (check).**
- **The full test suite does not run on Windows.** There are 10 failures and 5 collection errors, all already present before T1: Linux-only calls (`os.getuid`, `fcntl`, `resource`) and missing `rlinf`/`omegaconf`/`scipy`. They are not related to the twin.
- **Link masses, radii and meshes are placeholders.** UR5 meshes (ROS-Industrial `universal_robot`, check) are needed later for silhouette-based camera fitting (T4).

- **Proposal wording, P4 (b) proof:** it writes ||phi_t|| = 1, but after averaging over cameras ||phi_t|| <= 1. The bound D-tilde <= 4 is unaffected; change "= 2" to "<= 2" in the thesis.

- **s_W of a candidate with several probes (O8, implemented in WP 2.2, confirm).** `candidate_s_w`: the s_W of the probe in the twin's large-effect direction; the max over probes when no probe has that role.
- **WP 2.2, three decisions for you:** which statistics define A_demo (O20; proposal: both boxes); whether the boundary rule at the probe scale is right (O21); how ε is set (O22; no value or rule in the proposal).
- **WP 2.2, to check later:** the cost of `propose_probes`, 0.6 s per candidate (V21, WP 5.1); the float32 margin of the round trip once T_WB is known (V22); a current gripper outside the clip range makes an exact null action impossible (V23).
- **Which runs enter σ_W, eq. (15) (check, WP 2.2 / 4.1).** The proposal pools "over the n probed candidates of the group, each repeated with R seeds". It is not said whether the probes' runs are pooled as well as the policy action's. `pooled_sigma` takes whatever rows it is given.
- **s_W is not a t-statistic.** σ_W is the per-seed std of Q, while the std of τ̂ is sqrt(Var(d)/R). Simulated false-significance rate under a zero effect (Gaussian, n = 8 candidates, σ_W estimated, s0 = 2; 20,000 runs per setting, 26 Nov):

  | R | ρ = 0 | ρ = 0.5 | ρ = 0.9 |
  |---|---|---|---|
  | 2 | 7.9 % | 2.1 % | 0.03 % |
  | 4 | 0.97 % | 0.07 % | 0 % |

  ρ is the correlation of Q(a) and Q(ã) under one seed. The proposal's "two seeds per action suffice" holds when ρ is high. Measure ρ in WP 4.1 (check).
- **The rule that makes a candidate pair decisive** for the ranking agreement is not in the proposal. Decide it in WP 5.3, e.g. Definition 1 applied to Δ_S over Θ.
- **Proposal wording, eq. (19):** write the no-verdict case as max(w_min, σ(α_w(log s_W − log s0))), as decided on 26 Nov. Step 8.2's "since w_min > 0, Σ w > 0" relies on this.

- **κ_max has no calibration rule in the proposal** (Step 7.3 uses it; Step 5 does not fix it). `divergence_chunk` takes it as an input.
- **The abstention rule must be fixed without the calibration half.** κ_max and the phase map (Step 5.2) decide which chunks enter T (eq. (17)). If either is tuned on the calibration demonstrations, the calibration scores are no longer exchangeable with a test rollout's, and P12's guarantee is lost. The proposal does not say which demonstrations Step 5.2 uses. Fitting both on the fitting half keeps P12 (check with you).
- **The soft term's `scale` has no value yet**; it is an ablation parameter (Step 8.1).

- **WP D.1, before your push (O15):** enable Actions on the fork; set Pages → Source: GitHub Actions; use a token with *Workflows: Read and write*; and, if `twin` is not the default branch, allow it in the `github-pages` environment (check).
- **WP D.1, not verified here:** the book compile and `make_book_figures.py` (no TeX, no matplotlib on this machine; V18), and the Mermaid drawings and the deployment (V19). All first happen in CI.
- **WP D.1, two docstrings render badly** (`verdict.verdict`'s table, the `Returns:` of `trust_weighted_suffix_advantages`; O16), and **Step 8 would appear in chapters 03 and 05** (O17, decide before D.2).
- **The trust subset needs `PYTHONPATH=third_party/rlinf_runtime`:** `test_algorithms_contracts_rewards.py` imports `rlinf.rewards` (O14).

## Exact next step

**After WP 3.3 (`b7b67c6`), your decisions (11 Dec):**
1. **Main camera: wait for the lab's intrinsics, then a new pose-only spec.** The command already requested on 8 Dec (`rs-enumerate-devices -c`) also gives the distortion coefficients (O28, O47).
2. **Side camera: later, in a new spec**, after WP 3.2 can place the laptop: with the frames where the gripper touches the laptop, and the intrinsics.
3. **WP 3.2, synthetic part: after the midterm.** Its spec must fix, before its first run, how `count_mismatch` masks and missing main-camera laptops are treated (O44), with O43's comparison rules.

**After the O46 and video commits are pushed (10 Dec):**
1. You, for the midterm: copy `outputs/videos/` to your laptop (`docs/code/visualise.md`; episode 4's side-by-side is the best one), and try the viewer there once (the Windows steps are unverified (check)). Move `docs/thesis/midterm_visuals_howto.md` out of the repo.
2. Next WP (CPU): **WP 3.2**, the initialiser. Its spec must fix before its first run how `count_mismatch` masks and missing main-camera laptops are treated (O44), with O43's comparison rules. O46 no longer blocks it.
3. Then **WP 3.3**, which also decides which robot links to exclude per camera (O42) and can use the per-episode laptop pose of WP 3.2 in place of the noisy descent direction.

**After WP 3.1 (10 Dec):**
1. ~~You: review the staged changes and commit them (message in the chat); push.~~ Done: `9011105`, pushed.
2. ~~You: decide **O46**.~~ Done: fixed (above).
3. Next WP (CPU): **WP 3.2**, then **WP 3.3**, as listed below. WP 3.3 must also decide which robot links to exclude per camera (O42).

**After WP 4.3 (8 Dec):**
1. ~~You: review the staged changes and commit them (message in the chat); push.~~ Done: `e2f6f98`, pushed. `/data/moro/env.sh` (outside the repo) now sets `HF_HOME=/data/moro/cache/huggingface`.
2. Next WP (CPU): ~~**WP 3.1** (cameras; `render_masks` returns a `MaskSet` with `source="render"`)~~ (done, 10 Dec), then **WP 3.2**, whose spec must fix before its first run how `count_mismatch` masks and missing main-camera laptops are treated (O44), with O43's comparison rules and V33's desk cup; then **WP 3.3** with O42 (only the links SAM 3 sees on the side camera) and the video predictor for the lid per frame (R4).
3. Unchanged: the lab follow-ups (below).

**After the lab's answer (8 Dec):**
1. You: review the staged docs changes and commit them (message in the chat); push.
2. Lab (follow-ups in `data_inventory.md` §4.2): which checkpoint is missing; the Ctrl-World recipe, config and episode list if it is retrained; the transfer of F1, F3, F5, F6; the intrinsics; which D405 serial is mounted where; whether the raw `.pkl` names hold step times (the frame period); the deployed `servoL` settings (O41).
3. On arrival of files: put them in `laptop_data/`, run `python scripts/inspect_laptop_data.py` (F2 will print DIFFERS, O39), then V3, V23, O20, O22, O30 and WP 4.1 (with a retrained Ctrl-World only after the deviation is settled).
4. ~~Unchanged: WP 4.3 waits for your "go" (In progress).~~ Given on 8 Dec; WP 4.3 done (Done).

**After WP 3.4 + 6.2 (4 Dec):**
1. ~~You: review the staged changes and commit them; push.~~ Done: `c40a55b`, pushed.
2. Your decisions: O36 (kp, kv) with R5; O38 (Step 5.1's fitting method); O37 needs no decision now, but it shapes Step 5.1 and the abstention rule.
3. Next WP (CPU): **WP 3.1** (cameras, masks), then **WP 3.2** (the initialiser: the per-episode lid angle, O31) and **WP 3.3** (side-camera calibration: the lid angle per frame, the hinge, the real precision behind the 1° threshold, and θ_snap from the data). The scene, the controller and the identifiability table are in place for Step 5.1 once the lid angle exists.

**After WP 2.3 (2 Dec):**
1. You: copy the updated `wp23_scene_spec.md` into `docs/thesis/` (the repo still has the 15:44 version) and `git add` it; commit the staged WP 2.3 (message in the chat); push.
2. Your decisions: O36 (the servo yields under load: kp, kv), O35 (bake at 229 or 255; the tape during E4), O33 (θ_hold,min).
3. Next WP (CPU): **WP 3.4 + WP 6.2**, the controller stage before the scene (lag range 0-10 frames from the fitted 6; V29 as report only). The scene now provides τ_S for `propose_probes` and the table part of A_feas; WP 3.1 (cameras, masks) and WP 3.2 (initialiser: the per-episode lid angle, O31) follow.

**After WP 6.3 (1 Dec):**
1. You: review and push the WP 6.3 commit (Step 0 included).
2. Next WP (CPU): **WP 2.3** with `mode="fixed_closed"`: the laptop from the T430 spec sheet (the hinge position stays a placeholder until WP 3.3, O31), the Robotiq 2F-85 (MuJoCo Menagerie `robotiq_2f85` is a download: ask first), finger-lid friction in ψ (O32). Start with a look at 2-3 real episodes (the new rule). Then **WP 3.4 + WP 6.2** (lag range 0-10 frames from the fitted 6; V29 as report only).
3. On arrival of the lab answers: the table height and the gripper mount settle the closed-lid check (O2, O27); calibration (O28) unblocks WP 3.3 and the hinge (O31).

**After WP 6.1 (1 Dec)** (item 1 done: pushed, and V14 decided on 1 Dec):
1. You: review and push `9d6bfcc` (data onboarding) and the WP 6.1 commit. Decide V14: accept the round-trip failure near π as production's float32 limit, or not; and whether to re-specify the tracking threshold on the interpolated frames.
2. Next WP (CPU): **WP 2.3** with `mode="fixed_closed"`. The gripper from the Robotiq 2F-85 model (MuJoCo Menagerie `robotiq_2f85` is a download: ask first), the laptop from the T430 spec sheet, then a fit on the data. After that, **WP 3.4 + WP 6.2**: lag range 0-10 frames, starting from the fitted 6.
3. On arrival of F3-F5: `python scripts/inspect_laptop_data.py` (FOUND and sha256), then V3, V23, O20, O22 and O30 (F5's rx range), then WP 4.1.

**After the data onboarding (30 Nov)** (items 1-2 done on 1 Dec, except the push):
1. You: review and push the data-onboarding commit. Send the lab the missing files list and questions (`data_inventory.md` §4; O24, O28, O27, O23). Decide O25, O26 and V4. Optionally run `chmod -R a-w data_awyi` (O29).
2. Next WP (CPU, needs nothing missing): **NEW WP 6.1**, the data checker and the T2 demo check on the real data (roadmap §7a item 2; G2, V14 re-specified, V24-V26). Then **WP 2.3** with `mode="fixed_closed"` (§7a item 4), and **WP 3.4 + NEW WP 6.2** (controller lag ≈ 5 frames, V27).
3. On arrival of F3-F5: `python scripts/inspect_laptop_data.py` (FOUND + sha256), then V3, V23, O20, O22 (§7a item 11), then WP 4.1.

The text below is the plan of 28 Nov; its "dataset is needed" items are now covered by §7a.

**Commit WP 2.2** (done: `ebdfe82`), push, and look at the CI run (O15, V18, V19), which was not visible from here. D.3 (the editorial pass over the book) is for Claude in chat.

Then, per the roadmap calendar (29 Nov - 3 Dec), **WP 4.1, then WP 4.2**; both are blocked on this machine (28 Nov):
- **WP 4.1, Ctrl-World save/restore and probe re-run (M4):** needs the close-laptop Ctrl-World checkpoint (`ctrl_world_close_laptop_state_3cam_nojump_finetune_100k/checkpoint-100000.pt`), which is not under `/data/moro`, and a GPU (here an RTX 4070, 12 GB; whether it fits is (check)). `scripts/ctrl_world_restore_check.py` builds the env as the close config does, then:
  - runs `chunk_step(a)`, `get_state()`, `chunk_step(x)` → V1, then `load_state()`, `chunk_step(x)` → V2, and asserts V1 == V2 bitwise;
  - checks that a different `_common_noise_call_index` changes the output;
  - adds `probe_rollout(env, actions, seed_index)` on the frames-only path, fed with `propose_probes`' probes and `null_action`.

  The seed correlation ρ for V12 can be measured there.
- **WP 4.2, V-JEPA 2 encoder:** needs your OK for the dependency and the weights (O11).

If both are still blocked: **WP 2.3, the laptop scene with placeholder geometry (T3, CPU, no data).** It gives the twin's τ_S that `propose_probes` needs (`twin_probe_effect`) and the table-collision part of A_feas (`probe_feasible(..., scene=...)`). After it, gap G1 (the end-to-end test) has every piece.

Still pending once the dataset is available: the **T2 demo check** (convert the recorded actions of the 8 held-out episodes with `actions_to_eef_targets`, run `ActionsToJoints`, compare with the recorded `observation.state` of the following frames, report the error distribution). Settle the `observation.state` question first. With the statistics: the A_demo boxes (O20) and ε (O22).
