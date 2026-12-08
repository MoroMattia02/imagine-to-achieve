# Data inventory: the AWYI lab data (30 Nov 2026)

What arrived in `data_awyi/` on 30 Nov 2026, what it says about the laptop-closing task, and what it unblocks in the plan. Data onboarding only: no WP was implemented. Branch `twin`.

**Updated 1 Dec 2026 (WP 6.1, Step 0):** the gripper and laptop facts in §2.5 (gripper corrected: Robotiq, not OnRobot); your decisions on the split (O25), chunk 5 (O26) and the world frame (V4, W = B); the request sent to the lab on 1 Dec (§4). **WP 6.1** then checked the layout with a tested checker (`twin.demo_data.check_layout`: every check passes) and ran the T2 demo check (`scripts/check_laptop_demos.py`; results in `progress.md`): §2.1 lag, §2.2 split, §3.2 item 2 and §3.3. Later on 1 Dec, WP 6.3 Step 0: your V14 decision (§3.2 item 2, §3.3). **WP 6.3** then measured the laptop placement from the robot's descent onto the lid (§2.7; `scripts/laptop_geometry_from_demos.py`): no hinge from the path (O31).

**Updated 8 Dec 2026 (the lab's answer, docs only):** the answer to the 1 Dec request (a PDF from Yuheng Qiao, 5 Dec; a message from Sichao, 8 Dec) in §4, and the facts it changes in §2.2, §2.3 and §3.1. Also in §2.3, both run or read on 8 Dec: the order in which the lab code in `data_awyi/` opens the two D405s (not settled), and a report-only check of the 30 Hz rows against the lab's ~20 Hz loop.

- **Reproduce:** `python scripts/inspect_laptop_data.py` prints every fact in §2 (CPU, about 10 s); `--frames` also writes the first frames and previews (§2.6). The script is read-only and is not the G2 data checker.
- **Local layout:** `laptop_data/` (gitignored) holds symlinks into `data_awyi/` and the extracted frames; `laptop_data/MANIFEST.md` lists the source, size, method and sha256 of each item.
- Anything not verified by running it is marked **(check)**. "Evidence" names the file and key, or the script section whose output is quoted.

---

## 1. Inventory

### 1.1 What arrived

`data_awyi/`: 40 GB, 2,591 files, no archives. Disk on 30 Nov: `/data` 454 GB, 217 GB free; home quota 446 MB used of 1,954 MB.

| Item | Path (under `data_awyi/`) | Size | Format | Laptop task |
|---|---|---|---|---|
| Laptop dataset, current version | `close_desktop_lerobot_joint_3cam/data/chunk-000/file-000.parquet` | 1.0 MB | LeRobot v3 parquet, 11,939 rows | yes |
| Same rows, joint version (backup of 6 Jun 2026) | `…/data/chunk-000/file-000.parquet.bak_joint_to_eef_20260606` | 0.9 MB | parquet; state and action = 6 joints + gripper | yes (FK check, `q0`, controller fit) |
| Same rows, EEF before the rotation-vector unwrap | `…/data/chunk-000/file-000.parquet.bak_rotvec_unwrap_20260606` | 1.0 MB | parquet | yes (history) |
| `meta/info.json` (+ joint backup) | `…/meta/` | 4 KB | json | yes |
| `meta/stats.json` (+ 2 backups) | `…/meta/` | 17 KB | LeRobot stats: min, max, mean, std, q01, q10, q50, q90, q99 | yes; **not** a production stats file (§2.4) |
| Episodes table | `…/meta/episodes/chunk-000/file-000.parquet` | 0.2 MB | 40 rows: length, per-camera video file and time range, per-episode stats | yes |
| Task table | `…/meta/tasks.parquet` | 2 KB | one task, "Close the laptop" | yes |
| Conversion record (+ 2 backups) | `…/meta_from_pkl.json` | 27 KB | conversion `eef_pose_3cam`, camera name map (`RealsenseD405-0_rgb` → `observation.images.d405_0_rgb`, …), 40/40 episodes converted, source root `/mnt/disk2/close_desktop_lerobot_joint_3cam` | yes |
| Videos, 3 cameras | `…/videos/observation.images.{d405_0,d405_1,d435}_rgb/chunk-000/file-000.mp4` | 158 + 205 + 120 MB | AV1, 640×480, 30 fps, 11,939 frames each | yes |
| Decoded frames | `…/images/observation.images.d405_0_rgb/episode-00000{0..4}/frame-*.png` | 497 MB | 1,859 PNG, 640×480 RGB = every frame of episodes 0-4 of `d405_0_rgb` | yes (matches the reward model's name `…_ep0_4_d405_0_rgb`, check) |
| Lab note on the TCP offset (Chinese, 31 Aug 2026) | `docs/tcp_offset_audit.md` | 7 KB | md | yes |
| Robot control code | `ur5_controller/` | 112 KB | Python: `ur_rtde` control, a Robotiq 2F-85 / Hand-E socket driver named `VacuumGripper`, RealSense serials | unclear (generic collection code of an earlier project) |
| Data-processing code and logs | `data_process/` | 458 MB (449 MB slurm logs) | Python, sbatch, logs | no (duck, cups, Push-T only; no laptop conversion script) |

Outside `data_awyi/`: `/data/moro/Downloads/rl-laptop.mp4` (215 KB, h264 960×540, 24 fps, 5.3 s, dated 15 Oct). It looks like the paper's video, not lab data. Not used.

### 1.2 Missing production files

None of the six files hashed in `configs/close.yaml` is in `data_awyi/` or anywhere under `/data/moro` (searched by name, and by sha256 over all 123 json/parquet/laptop-dataset files against the 31 hashes in `configs/*.yaml`: no match). They are requested separately (§4).

### 1.3 Other tasks (for the G1 four-task check)

All LeRobot v3, 30 fps, three cameras `d405_rgb`, `d405_1_rgb`, `d435_rgb` (the laptop dataset calls the first one `d405_0_rgb`).

| Task | Dataset the configs use | Episodes / frames | Size | Other variants present |
|---|---|---|---|---|
| Duck | `duck_0731` (`configs/duck.yaml` and 32 others) | 200 / 62,033 (4 colours) | 3.0 GB | `_filtered_avg005/010/025` |
| Push-T | `push_T_0807_filtered_avg010` (`configs/push_t_*.yaml`) | 150 / 70,659 | 2.4 GB | raw, `avg005`, `avg025`; `pushT_para_lerobot_control_fields_videos_no_images` (55 episodes, `robot_type ur5_rtde`, joints **and** EEF quaternion, not used by any config) |
| Cups | `nest_four_cups` (`configs/nest_four_cups_*.yaml`) | 100 / 65,853 | 2.4 GB | 3 filtered and 4 `_tcp_offset_corrected` variants; the lab note says episodes 50-99 carry a +185 mm tool-Z offset |

---

## 2. Facts, with evidence

Section names below are those of the script's output.

### 2.1 (a) O1: what `observation.state` and `action` hold

| Fact | Evidence |
|---|---|
| **The delivered file stores an absolute EEF pose**, `[x, y, z, rx, ry, rz, gripper]`, 7 × float32, for both `observation.state` and `action`. The name `*_joint_3cam` is historical. | `meta/info.json`, `features.observation.state.names.waypoint` = `x_pos … r_z, gripper_qpos`; same for `action`. The lab note says the same. |
| **The joint version still exists** as a backup of 6 Jun 2026: the same 11,939 rows (episode, frame and timestamp identical) with `joint_0 … joint_5, gripper_qpos`. | `meta/info.json.bak_joint_to_eef_20260606`; script, "O1" |
| **Joints → EEF is the repo's UR5 FK.** UR5 FK (`twin.robot.fk`, original UR5 DH, TCP 0.18 m along tool z) of the joint **action** reproduces the EEF **action** to 3e-5 mm and 4e-4°. The only exception is the "home" target row (see below). | script, "O1": `position max 3.16e-05 mm; rotation max 3.51e-04 deg off the home target` |
| FK of the joint **state** matches the EEF **state** to 1.50 mm median (4.11 mm max) and 0.63° (0.81° max). The residual is a near-constant offset: (0.7, 0.5, 0.9) mm and 0.57° about tool y, with std ≤ 0.5 mm and 0.14°. So the EEF state is not the nominal-DH FK of the joint state. Most likely it is the controller's own TCP pose (calibrated kinematics) **(check)**. | script, "O1": state rows and "residual in the tool frame" |
| **The arm is a UR5 (CB series), not a UR5e.** With the UR5e's nominal DH the same check gives 62 mm. The images show the light-blue joint caps of the CB series. | script, "O1": `UR5e nominal DH … median 62.24 mm` |
| Units: metres and radians. Rotation is a **rotation vector** (axis-angle, `R = exp([r]×)`), not a quaternion, with UR's sign: `-r` is off by at least 11° wherever \|r\| is not near π. | script, "O1": `+rotvec max 0.71 deg, -rotvec min 11.05 deg` |
| **\|r\| goes above π.** The "unwrap" of 6 Jun made each episode continuous: it changed 2,512 state rows and kept every rotation (max 1e-5°). \|r\| ∈ [2.93, 3.30] now, ≤ π before. Before the unwrap, the rotvec jumped by 2π inside episodes: 106 state rows and 210 action rows (one-off check, 30 Nov). | script, "O1" `\|rotvec\|` line; `meta_from_pkl.json` key `rotvec_unwrap` |
| **The state and action rotvecs sit on different branches in 8 episodes** (0, 14, 15, 16, 23, 26, 31, 39): the state has rx > 0 throughout (2,357 rows), while every action has rx < 0. So the per-channel q01/q99 of rx and ry span both branches (±2.37). | script, "O1" `episodes whose state rx …` |
| **The action is a commanded waypoint, not a delta**: absolute EEF targets at 30 Hz. The measured joints follow the commanded joints with a lag of **5 frames ≈ 167 ms**: the mean error is 0.0087 rad at k = 5 against 0.053 at k = 0. | script, "Commanded joints vs measured joints: lag". **WP 6.1:** 6 frames (200 ms) by the median EEF position error, on both halves of the split (V27) |
| **The "home" target rows**: in every episode, frame 0 and the last two frames command the joints [0, −π/2, π/2, −π/2, −π/2, 0]: 120 rows. There the EEF action's rotation is 4.0° off FK (rotvec (−2.172, −2.172, 0) against (−2.221, −2.221, 0) at \|r\| = π). This is a conversion artefact at exactly π. The step into the last two rows is up to 94 mm. | script, "O1" home lines; one-off step check (30 Nov) |
| Gripper: the value is **k/255**: state ∈ {228, 229, 230}/255, i.e. [0.894, 0.902]; action ∈ {228, 229, 230, 255}/255, with 255 in 11,393 of 11,939 rows. **The gripper is closed in every episode**: commanded fully closed, measured 228-230/255. Reading 228-230 as "fingers closed on nothing" is **(check)**. The images agree: closed fingers wrapped in yellow tape. | script, "Units and ranges"; previews |
| Ranges: EEF position x ∈ [−0.540, −0.324], y ∈ [−0.187, −0.038], z ∈ [0.023, 0.310] m. Joints at frame 0 within ±0.06 rad of home. Measured joint speed ≤ 66°/s (p99 ≤ 34°/s). Commanded 15 Hz step: median 4.8 mm and 0.26°, max 29 mm and 4.6° (home rows excluded). | script, "Units and ranges" |
| How the policy reads this (by reading the code): its 10-D actions are built from the **state** at the window start (anchor) and the **commanded waypoints** at t + i/15 s, i = 1..32, as `backward_framewise` relative poses with rot6d (`UR5EEFLeRobotDataset._build_relative_eef_action`, `third_party/cosmos_framework/data/vfm/action/datasets/ur5_eef_lerobot_dataset.py:314-332`). | read, not run |

**Hint, not evidence.** The dataset is called `*_joint_3cam`, while Ctrl-World's statistics are `*_eef_state_3cam` and its checkpoint `…_state_3cam_nojump_…`. That suggests Ctrl-World was trained on EEF states after the unwrap ("nojump"). The data cannot show which version each model saw (§4, question 2).

### 2.2 (b) Episodes and split

| Fact | Evidence |
|---|---|
| **40 episodes**, 11,939 frames; lengths 234-397 frames (7.8-13.2 s), median 291. | script, "Episodes and split" |
| `timestamp` = `frame_index` / 30 to 4.5e-7 s; `next.done` is True exactly on the last frame of each episode. It marks the episode end, not success. | same |
| The dataset itself has no split (`splits: {"train": "0:40"}`). The repo's split is `src/rlinf_modified/tasks.py:13-18`: 32 train, 8 eval **[6, 7, 14, 20, 26, 31, 32, 37]**; the eval lengths are 314, 327, 288, 282, 376, 267, 249, 301. | script; `tasks.py` |
| Which episodes each model was trained on is **not in the data**. Hints only: the policy is `…_32train_8val_…`; the reward model is `…_ep0_4_d405_0_rgb`, and the PNGs of exactly those episodes and that camera are in the delivery; the Ctrl-World name has no split. **Lab, 5 Dec: the policy's held-out episodes are 6, 7, 14, 20, 26, 31, 32, 37, identical to `tasks.py`.** Still open for Ctrl-World and the reward model (O23). | names in `configs/close.yaml`; the lab's PDF (5 Dec) |
| **Demos covering each rollout chunk** (32 actions at 15 Hz = 64 frames; chunk k needs frame 64k): **40, 40, 40, 35, 9** for k = 1..5. A rollout lasts 10.7 s; the median demo lasts 9.7 s. | script, "Episodes and split" |

Consequences for the plan:
- The proposal's 20 fit / 20 calibrate split uses all 40, which includes the 8 eval episodes. The guide (line 415) says not to use the eval scenes' demos (O25). **Decided 1 Dec: 20/20 over all 40, stratified so that each half holds 4 of the 8 eval episodes**; the ids are fixed with a seed and stored (V15, WP 6.1).
- **The stored split (WP 6.1, `configs/close_twin_split.json`, seed 20261201):** fit 2, 4, 5, 7, 8, 11, 12, 14, 17, 19, 23, 24, 25, 26, 29, 31, 33, 34, 38, 39 (eval 7, 14, 26, 31); calibration 0, 1, 3, 6, 9, 10, 13, 15, 16, 18, 20, 21, 22, 27, 28, 30, 32, 35, 36, 37 (eval 6, 20, 32, 37).
- If Ctrl-World was trained on all 40 demos, it is in-sample on every replay. The Step 5.2 phase map would then favour it (bias note).
- M7: calibration on the demos is exchangeable with test rollouts only as far as teleoperated demos resemble policy rollouts. Chunk 5 rests on 9 demos (O26). **Decided 1 Dec: per-chunk thresholds for k ≤ 4, chunk 5 pooled with chunk 4.**

### 2.3 (c) Cameras

| Fact | Evidence |
|---|---|
| Three RealSense cameras: `observation.images.d405_0_rgb`, `d405_1_rgb`, `d435_rgb`. Each is one AV1 file, 640×480, yuv420p, 30 fps, 11,939 frames, time base 1/15360, start 0. Keyframes come every 2 frames on the first frames probed (I, P, I, P). | `meta/info.json`; script, "Cameras"; ffprobe |
| **Roles, by looking:** `d405_0` faces the robot from across the table (main); `d405_1` is a side view of the laptop (extra); `d435` is mounted on the wrist, with the closed fingers in view and the image rotated by 90°. This agrees with the repo (`src/twin/cameras.py:5-7`: main = `d405_0_rgb`, wrist = `d435_rgb`, extra = `d405_1_rgb`). The lab's old controller script names a D405 as wrist camera, which the laptop data does not follow. | previews; `ur5_controller/get_pos_revised_class.py:13-17` |
| **RGB, not BGR**: the wooden table looks brown, the background green, the finger tape yellow; swapping the channels gives a mean squared error of 1,887-2,288 against the lab's PNGs (one-off check, 30 Nov). The cameras were opened as `bgr8` and written with OpenCV, so the order was handled at conversion. | previews; script, "Cameras" |
| **Alignment**: `from_timestamp` is identical across the three cameras for every episode, and (to − from) × 30 = length. The video time of frame f of episode e is `from_timestamp(e) + timestamp(e, f)`. | script, "Cameras" |
| **Frame-accurate extraction, checked**: frames are selected by decode index (`select=eq(n,N)`), never by `-ss`. For episode 1 frame 0 (n = 351) and episode 3 frame 110 (n = 1203), the pts equals the expected time exactly (11.700000 s, 40.100000 s). The pixels equal the lab's decoded PNG of that frame (MSE 0.00), while the neighbours give MSE 85-236. | script, "Cameras" |
| Decoder: `ffmpeg version 4.4.2-0ubuntu0.22.04.1`, AV1 via **libdav1d** (`-c:v libdav1d`). No Python video package is used. | script, "Cameras" |
| Capture synchronisation between the cameras, and between cameras and robot state, cannot be checked from the data: the conversion put all streams on one 30 Hz grid. **Lab, 5 Dec: no hardware sync and no timestamps.** The cameras and the robot state were read one after another in one loop at about 20 Hz, so they are tens of ms apart. The offset between image and state becomes an uncertain parameter in WP 3.3 (O40). | the lab's PDF (5 Dec) |
| **Report-only check (8 Dec, timeboxed to 20 min, nothing changed): the rows do not look like a 20 Hz loop resampled to 30 Hz.** Resampling would leave about 2/3 of the rows carrying a new recorded value, with the other third either repeated (hold) or interpolated. Interpolation would show as a period-3 pattern. Neither is there. Home rows are left out. The commanded joints change from one row to the next in **11,715 of 11,779 row pairs (99.5 %**; per episode 97.4-100 %). The few repeats are runs of 2-9 equal commands. The measured joints change in **all 11,779 (100 %)**. The median \|second difference\| of the measured joints, by `frame_index` mod 3, varies by a factor of 1.14 per episode (median; 1.01-1.34; the largest phase is not the same across episodes). Two controls: a synthetic 20 Hz signal interpolated to 30 Hz gives 1.96, native 30 Hz samples 1.00. **So each row is most likely one loop iteration, with rows stamped 1/30 s apart.** Then either the loop ran closer to 30 Hz than 20, or the data's time axis runs 1.5× too fast **(check with the lab)**. The lab's duck conversion fits this reading. It parses an ISO time from each raw `.pkl` file name and only checks that the times increase. It then writes one row per `.pkl` at a fixed `FPS = 30`. If the laptop's raw files are named the same way, their names hold a software time per step **(check)**. That is not a per-sensor timestamp. | scratch scripts (8 Dec, not in the repo); `data_process/convert_merged_duck_lerobot.py:25, 79-87, 157-165, 244-255` |
| **No intrinsics, no extrinsics, no hand-eye transform, no depth** anywhere in `data_awyi/` (no file named like calibration, URDF, MJCF or mesh). The camera serials are in the lab code: D405 `218622277783`, D435 `819612070593`, D405 `130322272869`. **Lab, 5 Dec: the cameras were never calibrated; no extrinsics or hand-eye transform exist.** Intrinsics requested on 8 Dec (the output of `rs-enumerate-devices -c`). The extrinsics, including the wrist camera's `T_EC`, will come from WP 3.3 fits (O28). | script, "Cameras"; `get_pos_revised_class.py:13-17`; the lab's PDF (5 Dec) |
| **Which D405 is `d405_0` and which `d405_1`: the lab code does not settle it (read 8 Dec).** In `data_awyi/`, only `CameraManager.init_cameras` opens cameras by serial. It opens them in the insertion order of its `camera_map`. With the map in `get_pos_revised_class.py:13-18` (`side_1` = `218622277783` D405, `side_2` = `819612070593` D435, `wrist_1` = `130322272869` D405), it would open `218622277783` before `130322272869`. The map in its own file has only `218622277783` active. **But this is not the laptop recorder.** It saves only the first camera's image (`primary_{i}.jpg` and `targ{i}.npy`). It drives the arm with a SpaceMouse and `moveL`. It also calls `130322272869` a wrist camera, while the laptop data's wrist camera is the D435 (§2.3, roles). The keys `RealsenseD405-0_rgb` and `RealsenseD405-1_rgb` come from the GELLO recorder, `gello_data_collection_minimal`, named in the `conversion_summary.json` of the duck, Push-T and cups datasets. That recorder is not in `data_awyi/`. `data_process/` only maps those keys to dataset names. **The mapping needs the lab:** the recorder's camera list, or which serial is mounted across the table (main) and which at the side **(check)**. | read, not run: `ur5_controller/get_pos_revised_class_movel.py:14-20, 40-54, 110-125, 397-467`; `data_process/convert_merged_duck_lerobot.py:48-52`; `duck_0731/conversion_summary.json:3` |

### 2.4 (d) V3, O20: statistics

- **Ctrl-World's `stat.json` and the policy's action statistics are missing** (§1.2). Production reads `state_01` / `state_99` from Ctrl-World's file (`world_model_ctrl_world_env.py:1220-1230`) and q01 / q99 (qnorm, "quantile") from the policy's file (`ur5_eef_lerobot_dataset.py:163-200`, which requires shape (10,)).
- For later comparison only, these are the **dataset's own statistics (`meta/stats.json`), not the production files**. The production policy statistics are 10-D (relative actions), so they cannot be equal to these 7-D values. Ctrl-World's `stat.json` may or may not be computed this way.

| `meta/stats.json` | x | y | z | rx | ry | rz | gripper |
|---|---|---|---|---|---|---|---|
| `observation.state` q01 | −0.5051 | −0.1314 | 0.0306 | −2.3686 | −2.3600 | −0.1913 | 0.8941 |
| `observation.state` q99 | −0.3318 | −0.0513 | 0.2952 | 2.3715 | 2.3096 | 0.1577 | 0.9020 |
| `action` q01 | −0.5066 | −0.1326 | 0.0288 | −2.3905 | −2.3638 | −0.1823 | 0.9020 |
| `action` q99 | −0.3319 | −0.0515 | 0.2965 | −2.0501 | −1.9868 | 0.1008 | 1.0000 |

(Script, "Statistics". Recomputing the state quantiles from the parquet gives the same values.)

Two things to check once the production files arrive:
- If Ctrl-World's `state_01[-1]`, `state_99[-1]` resemble 0.894 and 0.902, the gripper clip (V3) maps every policy command of 1.0 to 0.902 (check).
- A per-channel state box on rx and ry is almost uninformative while the branches differ (§2.1).

### 2.5 (e) For the twin

| Item | Status | Evidence |
|---|---|---|
| Robot | UR5 (CB series), original UR5 DH fits; TCP 0.18 m along tool z; joint limits unknown (±2π assumed) | §2.1; lab note (`tcp_xyz=(0.0, 0.0, 0.18)`) |
| Start configuration `q0` | **available for all 40 episodes** from the joint backup (frame 0) | joint backup |
| Robot base frame | all poses are in the UR base frame B. **Decided 1 Dec: W = B** (V4), so `T_WB` is the identity | FK match |
| Gripper | closed in every episode. **Robotiq 2F series, most likely a 2F-85** (corrected 1 Dec): the main-camera frames show "ROBOTIQ" on the gripper body and the 2F-series linkage fingers, consistent with the lab driver (Robotiq 2F-85 / Hand-E). MuJoCo Menagerie has `robotiq_2f85`. The OnRobot sticker is on the arm, probably a mount or tool changer **(check)**. The 30 Nov version read OnRobot lettering on the gripper body; that was wrong. Open: 2F-85 or 2F-140, mount thickness (requested 1 Dec, O27) | `ur5_controller/vacuum_gripper.py` docstring; main-camera frames |
| Laptop | a black **Lenovo ThinkPad, most likely a T430** with the 9-cell battery protruding at the rear (lid logo layout, rear battery, hinge style; you, 1 Dec), placed in a red tape outline on the table. Lenovo PSREF: T430 340.5 × 232.0 × 29.8-29.9 mm; alternative T440p 335 × 229.1 × 27.9-29.95 mm. The battery bulge is not in these numbers and probably tilts the base. Exact model on the bottom label **(check)**. **Decided 1 Dec:** dimensions from the spec sheet plus a fit on the data (next WP), not a measurement (a minor deviation). No mesh. **WP 6.3:** the path gives no hinge (the fingers slide, the descent starts in the air; O31); the closed-lid height is consistent with the T430 thickness under stated assumptions (§2.7). | previews; Lenovo PSREF |
| Lid angle labels | none | `meta/info.json` features |
| Success labels | none (`next.done` only marks the last frame) | §2.2 |
| Table | wooden top; height and pose unknown | previews |

### 2.6 (f) Previews and first frames

Written by `python scripts/inspect_laptop_data.py --frames` to `laptop_data/other/` (not in git):

| Output | Content | Count | Size |
|---|---|---|---|
| `g1_first_frames/laptop/ep{e:03d}_{cam}.png` | frame 0 of every episode, 3 cameras | 120 | 46.0 MiB |
| `g1_first_frames/duck/` | same, `duck_0731` | 600 | 275.7 MiB |
| `g1_first_frames/push_t/` | same, `push_T_0807_filtered_avg010` | 450 | 176.5 MiB |
| `g1_first_frames/cups/` | same, `nest_four_cups` | 300 | 127.7 MiB |
| **total** | | **1,470** | **625.9 MiB** |
| `previews/first_frames_{cam}.png` | 2×2 sheet: frame 0 of episodes 0 (train), 6, 20, 37 (eval), 320×240 tiles | 3 | small |
| `previews/contact_sheet_ep000.png` | episode 0, frames 0, 50, …, 350; rows `d405_0`, `d405_1`, `d435` | 1 | small |

For every extracted frame, the pts equals the expected video time `from_timestamp + timestamp(frame 0)` exactly (max \|difference\| 0.000 ms over all 1,470). By eye, the contact sheet shows the lid being pushed shut by the closed fingers. The duck frames show a red and an orange duck in their colours, a second RGB check. Some duck frames show a lab member in the background; keep the frames local.

### 2.7 (g) Laptop placement from the descent onto the lid (WP 6.3, 1 Dec)

`scripts/laptop_geometry_from_demos.py` (run 2; run 1 failed, `progress.md`). TCP = FK of the measured joints (joint backup), home rows out; frame B; mm. 36 of the 40 episodes have a descent segment (not 2, 7, 9, 34). Fit half n = 17, calibration half n = 19.

| Quantity | All: median (spread) | Fit / calibration median | What it is |
|---|---|---|---|
| Lowest TCP height, lid closed | 30.9 (23.6-49.1, std 5.8) | 31.3 / 30.0 | measured; above 38 mm in episodes 0, 1, 6, 19, 21 (check) |
| Closed-lid gap: fingertip − (table + 29.85 mm) | +1.0 (−6.2 to +19.3) | +1.4 / +0.1 | consistency check under assumptions: table top at z = 0 in B, TCP at the fingertips; ±1 cm of either moves it ∓10 mm |
| TCP with the lid closed, x / y | −400 / −82 (std 27 / 16) | −394, −83 / −403, −78 | upper bound on the placement variability (includes where on the lid the fingers ended) |
| Descent start x / y / z | −366 / −92 / 238 (std 21 / 19 / 31) | | in the air in most episodes, not the contact |
| Descent: drop, duration, from vertical, RMS from a line | 204 mm, 3.5 s, 9.7°, 2.9 mm | | near straight and steep |
| Horizontal direction (yaw) | circular mean 159°, circular std 15° | 13° / 17° (circular std) | the operator's direction, not the laptop's |
| Side camera d405_1: onset − descent start | 56 frames (−6 to 86) | 57 / 55 | report only: mostly the descent through the air, plus a lagging region |

**What this data cannot give:** the hinge axis, the lid angle and the moment of contact. The hinge comes from the calibrated side camera (WP 3.3, O31); the laptop's dimensions stay the PSREF T430's (O2).

---

## 3. Data → plan

Status: **available** (the data covers it), **partly**, **missing**, or **n/a**.

### 3.1 Traceability table (roadmap §0.2)

| Proposal item | Needs | Status | Covered by | Still needed |
|---|---|---|---|---|
| Step 1 general twin | dimensions, gripper | partly | robot = UR5 + TCP 0.18 m (§2.1); gripper closed throughout → `mode="fixed_closed"`; laptop dimensions from the PSREF T430 (O2); closed-lid height consistent with them (§2.7) | hinge position (WP 3.3, O31); gripper model and finger geometry; table height |
| Step 2 initialiser, validation i-iii | first frames of 4 tasks | partly | frame 0 of every episode × 3 cameras, all four tasks (§2.6); `q0` per laptop episode (joint backup) | intrinsics and extrinsics (or WP 3.3 on real masks); SAM 3 (O12); object models for duck, Push-T, cups |
| Step 3 same actions, controller, rendering | demos for lag and gains | **available** | commanded vs measured joints at 30 Hz, 40 episodes: lag ≈ 5 frames (§2.1); fitted in WP 3.4 + 6.2 (M1) | **Lab, 5 Dec:** the demos were recorded under `servoJ`, while deployment uses `servoL`, so M1 holds for the demos only (O41) |
| Step 4 V-JEPA, D̃ | real clips for 5.4 | partly | 40 demos × 3 cameras | V-JEPA weights (O11) |
| Step 5 calibration | demos | partly | demos; split and chunk coverage known (§2.2) | Ctrl-World checkpoint (replay), V-JEPA (the split and the chunk-5 rule were decided on 1 Dec, O25, O26) |
| Step 6 probes, verdicts | A_demo statistics | missing | dataset stats only (not production) | Ctrl-World `stat.json` and policy action stats (O20); Ctrl-World checkpoint (WP 4.1) |
| Step 7 conformal | calibration scores from demos | partly | demos | Ctrl-World checkpoint and V-JEPA for the scores (chunk-5 rule decided 1 Dec, O26) |
| Step 8 trust weights | no | n/a | — | — |
| Step 9 diagnostics | no for code | partly | — | success classifier (reward model checkpoint) to run it |
| E0 referee validation | yes | partly | first frames, demos | Ctrl-World checkpoint, V-JEPA, SAM 3, calibration |
| E1, E2 | arm A run | missing | — | all production files, cluster |
| E3 | cluster | missing | — | all production files |
| E4 | robot | n/a | the camera serials (lab code). **Lab, 5 Dec:** recording used `servoJ` following the GELLO leader's joints; deployment uses `servoL`. The `moveL` code in `data_awyi/ur5_controller/` is not the laptop recorder (§2.3) | robot access; `servoL` data or parameters for the controller model (O41) |

### 3.2 Phase 6 checklist (roadmap §7)

| # | Item | Status | Covered by / still needed |
|---|---|---|---|
| 1 | Settle `observation.state` | **done** | EEF in the delivered file, joints in the backup (§2.1). Remaining: which version each model saw (O23) |
| 2 | T2 demo check (V14) | **done (WP 6.1, 1 Dec), one threshold failed, accepted 1 Dec** | 10-D actions built by the policy dataset's own methods, converted back and tracked. Round trip position max 5.7e-7 m, rotation median 5.6e-6 rad; rotation max 4.5e-3 rad above the 1e-3 threshold (3 targets within 1e-4 rad of π; accepted on 1 Dec as production's float32 limit near π, a known limitation, V14). Tracking vs commanded joints: median 9.2e-7 m (set by the recorded waypoints), interpolated frames 0.90 mm. Lag 6 frames. Ctrl-World's rotation conditioning jumps branches in 45 % of the windows (O30) |
| 3 | Lab geometry, gripper mode, intrinsics | partly | gripper mode fixed-closed (data); dimensions, gripper model and intrinsics missing (intrinsics requested 8 Dec) |
| 4 | Extrinsics (WP 3.3) | partly | **the only route: the lab never calibrated the cameras (5 Dec)**; the camera-state offset is a parameter of the fit (O40). Joint angles per frame are known, so a silhouette fit on real masks is possible; needs SAM 3 masks, UR5 meshes, intrinsics (nominal RealSense values as a fallback); the wrist camera needs `T_EC`, not `T_WC` |
| 5 | T5 on the 40 first frames | partly | frames extracted; SAM 3, intrinsics and extrinsics missing |
| 6 | T6 replay, phase map, Step 5 | missing | Ctrl-World checkpoint |
| 7 | G1 generality | partly | frame 0 of all episodes for duck, Push-T, cups; their object geometry and `TaskConfig` missing |
| 8 | Cluster smoke run, arm A | missing | all production files |

### 3.3 Open items that need data

| Item | Status | File | Still needed |
|---|---|---|---|
| O1 | **resolved** | `meta/info.json`, joint backup, FK check | which version the models saw (new O23) |
| O20 | **blocked** on the production files | — | Ctrl-World `stat.json`, policy action stats; the rx/ry branch issue for a state box (§2.4) |
| O22 | partly | demo step statistics (§2.1) give the scale: commanded step median 4.8 mm, p99 14 mm at 15 Hz | the A_demo boxes (O20), Ctrl-World for the admissible share |
| V3 | **blocked** on Ctrl-World `stat.json` | dataset gripper range 0.894-0.902 (state), 0.894-1.0 (action) | the production file |
| V14 | **done (WP 6.1)**, one threshold failed; **decided 1 Dec**: accepted as production's float32 limit near π; tracking errors reported per frame type from now on | current file + joint backup | — |
| G2 | **done (WP 6.1)** except the overlay | `twin.demo_data.check_layout`, tested on a synthetic dataset in this layout; passes on the real data, with ffprobe and the RGB check | a rendered overlay on a real frame (needs the cameras, O28) |
| V4 (`T_WB`) | **decided 1 Dec: W = B** | all poses are in the UR base frame | — |
| V5 | **data available** | joint speed ≤ 66°/s; 15 Hz step ≤ 29 mm and 4.6° | the 180°/s, 5 cm and 0.35 rad placeholders are consistent with the demos (none is exceeded) |

---

## 4. Questions for Mattia / the AWYI authors

**The lab's answer (recorded 8 Dec):** a PDF from Yuheng Qiao (5 Dec) and a later message from Sichao (8 Dec). Below, each request carries its answer. "No answer recorded" means the answer as passed on to me on 8 Dec does not cover it. Anything not yet confirmed is marked **(check)**.

### 4.1 Missing files (the paths `configs/close.yaml` expects)

**Requested 1 Dec** (O24), together with a confirmation of the base models that `src/rlinf_modified/preflight.py:281-314` requires: B1 Stable Video Diffusion img2vid (`assets.svd_model_path`), B2 CLIP ViT-B/32 (`assets.clip_model_path`), B3 Qwen3-VL-8B-Instruct snapshot `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (`cosmos.vlm_processor_path`), and any other weights the policy config refers to. B1-B3 are public downloads; none is on this machine. **B1-B3: no answer recorded.**

| # | File | Expected path (`configs/close.yaml`) | sha256 key | Blocks | Lab answer (5 / 8 Dec) |
|---|---|---|---|---|---|
| F1 | Cosmos policy checkpoint | `/path/to/workspace/check-point/cosmos3_new/cosmos3_action/action_sft_ur5_eef/action_policy_ur5_eef_close_desktop_32train_8val_10k/checkpoints/iter_000000500/model` | `cosmos_checkpoint` | Phase 6 item 8 (smoke run, arm A); E1-E4; WP 5.2 dumps on real rollouts | **Iter 500 reported available on the lab's cluster** (PDF), not yet transferred. **Contradiction:** Sichao's message says the Cosmos checkpoint was not saved. You asked which checkpoint is missing (the policy, Ctrl-World, or both) **(check)** |
| F2 | Cosmos policy config | `…/action_policy_ur5_eef_close_desktop_32train_8val_10k/config.yaml` | `cosmos_checkpoint_config` | as F1; also confirms the training dataset root and split | **Overwritten** when training was resumed to iter 1000. Per the lab, the architecture is the same **(check)**; the file is not byte-identical. Its sha256 will not match `configs/close.yaml`, and preflight stops on a mismatch (`preflight.py:151`, read, not run). New O39 |
| F3 | Policy action statistics | `/path/to/workspace/check-point/cosmos3_new/action_stats/action_policy_ur5_eef_close_desktop_32train_8val_10k_action_stats.json` | `cosmos_action_stats` | O20 (a) action box; WP 2.2 `in_demo_range` on real values; O22 (ε); policy runs | reported available on the lab's cluster, not yet transferred |
| F4 | Ctrl-World checkpoint | `/path/to/workspace/Ctrl-World/model_ckpt/ctrl_world_close_laptop_state_3cam_nojump_finetune_100k/checkpoint-100000.pt` | `ctrl_world_checkpoint` | WP 4.1 (save/restore, M4, ρ for V12); Phase 6 item 6 (T6 replay, phase map, Step 5); Steps 6-7 on real rollouts; E0-E3 | **Reported lost** (PDF). The lab offered to retrain it. You asked for the exact original recipe, its config and its episode list. A retrained model is a deviation, pending the lab's confirmation (`open_items_and_deviations.md` §2, "Lab answer") |
| F5 | Ctrl-World statistics | `/path/to/workspace/Ctrl-World/dataset_meta_info/ctrl_world_close_desktop_eef_state_3cam/stat.json` (keys `state_01`, `state_99`) | `ctrl_world_stats` | V3 gripper clip (T2 parity on the gripper channel); O20 (b) state box; V23; WP 4.1 | reported available on the lab's cluster, not yet transferred |
| F6 | Success classifier (reward model) | `/path/to/workspace/checkpoint/reward_model/outputs/close_laptop_resnet_rm_ep0_4_d405_0_rgb/resnet_rm.pth` | `reward_model_close` | Step 9 "physically inconsistent imagined successes"; E2 imagined success; production runs (`success_classifier.enabled`) | reported available on the lab's cluster, not yet transferred |

### 4.2 For the AWYI authors / the lab

**Sent 1 Dec:** questions 1-7 and 9. Question 8 (depth) was not in your list of what the 1 Dec request covered **(check)**.

1. **Camera intrinsics** of the three cameras: the serials are known (`218622277783`, `819612070593`, `130322272869`), so `pyrealsense2` can print them in minutes. Also: which serial is `d405_0`, `d405_1`, `d435`?
   **Answer (5 Dec):** the cameras were never calibrated. **Intrinsics requested on 8 Dec** as the output of `rs-enumerate-devices -c`. The serial-to-key mapping: no answer recorded. The lab code in `data_awyi/` does not settle it (§2.3).
2. **Training data of each model**: which dataset version (joint, EEF before or after the 6 Jun unwrap) and which episodes Ctrl-World, the policy and the reward model were trained on. Is the policy's 32/8 split the one in `tasks.py`?
   **Answer (5 Dec):** yes for the policy. Its held-out episodes are 6, 7, 14, 20, 26, 31, 32, 37, identical to `tasks.py`. Ctrl-World and the reward model: open (O23). The dataset version: no answer recorded.
3. **Extrinsics** of the two fixed cameras and the **hand-eye transform** of the wrist camera (d435), if a calibration exists.
   **Answer (5 Dec):** none exist; the cameras were never calibrated. The extrinsics and `T_EC` will come from WP 3.3 fits.
4. **Gripper model**: the driver code is for Robotiq 2F-85 / Hand-E, while the images show OnRobot branding. Which gripper, which fingers, and what is `gripper_qpos` (Robotiq position / 255)? **No answer recorded.**
5. **Laptop**: exact model and dimensions (base, lid, hinge position, lid thickness); is the red tape outline the fixed placement for every episode? **No answer recorded.**
6. **The EEF state**: is it `getActualTCPPose` with the TCP set to (0, 0, 0.18)? It differs from the nominal-DH FK by about 1.5 mm and 0.6°, constant in the tool frame. **No answer recorded.**
7. **Timing**: are cameras and robot state captured synchronously, or resampled onto the 30 Hz grid? What are the controller rate and mode (`moveL` / `servoL` / `servoJ`)?
   **Answer (5 Dec):** there is no hardware sync and there are no timestamps. The cameras and the robot state were read one after another in one loop at about 20 Hz, so they are tens of ms apart (O40). The 30 Hz rows nevertheless look like one loop iteration each (§2.3, report-only check of 8 Dec) **(check)**. Controller: the recording used `servoJ`, following the joints of the GELLO leader arm. Deployment uses `servoL` (O41).
8. **Raw recordings with depth** (the lab readme lists depth maps): are they available for the laptop episodes? **No answer recorded.**
9. **Joint limits** set on the controller, and the table height. **No answer recorded.**

**Follow-ups, from the answer and from §2.3 (not sent unless noted):**
- Which checkpoint is missing: the PDF reports the policy at iter 500 as available, but Sichao's message says the Cosmos checkpoint was not saved (**asked**).
- If Ctrl-World is retrained: the exact original recipe, its config and its episode list (**asked**).
- When F1, F3, F5 and F6 will be transferred.
- Which serial is mounted where: main, across the table, or side. Equivalently, the GELLO recorder's camera list, which fixes `RealsenseD405-0` and `-1`.
- Whether the raw laptop `.pkl` files are named by an ISO time per step, as the duck conversion expects. If so, those names give the real step period. The 30 Hz rows look like one loop iteration each, so the true rate decides whether the data's time axis is right (§2.3).
- What the policy's deployment loop runs, `servoL` at what rate and with which `lookahead_time` and `gain` (O41).

### 4.3 For Mattia

1. **`data_awyi/` is not write-protected**: all 2,591 entries still have write bits (checked 30 Nov, read-only). Nothing here wrote to it, and all access goes through read-only code. If you want the protection you described, run `chmod -R a-w data_awyi` yourself.
2. Decisions listed in `open_items_and_deviations.md`. **Taken 1 Dec:** the 20/20 split, stratified with 4 eval episodes per half (O25); chunk 5 pooled with chunk 4 (O26); W = B (V4); laptop dimensions from the spec sheet plus a fit (O2). **Requested from the lab 1 Dec:** the gripper (O27) and camera calibration (O28). **Answered 5 Dec for O28:** no calibration exists, so the extrinsics come from WP 3.3. The intrinsics fallback (nominal RealSense values) is needed only if the 8 Dec request is not answered.
3. **New since the lab's answer (8 Dec):** the F2 hash (O39); the camera-state offset as a WP 3.3 parameter (O40); the controller under `servoJ` vs `servoL` (O41); the Ctrl-World deviation if it is retrained (`open_items_and_deviations.md` §2).
