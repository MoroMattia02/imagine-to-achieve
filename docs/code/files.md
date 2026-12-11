# Files

One section per module: its role, its public names and its status. Private helpers (leading
underscore) are named only where they matter for understanding. The full signatures and
docstrings are on each module's API page.

## Kinematics

### `twin.transforms`

`src/twin/transforms.py` · implemented · [API](reference/twin.transforms.md)

The rotation and pose maths every other module uses. numpy only, batched over leading axes.

| Name | What it does |
|---|---|
| `skew(v)` | 3×3 matrix [v]× with [v]× u = v × u |
| `rotvec_to_matrix(r)` | axis-angle vector to rotation matrix (Rodrigues' formula) |
| `so3_log(R)` | rotation matrix to axis-angle vector; accurate up to π − 1e-9 |
| `geodesic_angle(Ra, Rb)` | angle of Raᵀ Rb, via `atan2` (accurate near 0 and π) |
| `make_T(R, p)`, `invert_T(T)` | build a 4×4 pose; invert it using Rᵀ |

### `twin.robot`

`src/twin/robot.py` · implemented · [API](reference/twin.robot.md)

The UR5 model, numerically and for MuJoCo.

| Name | What it does |
|---|---|
| `UR5_DH`, `TCP_OFFSET` | the six (a, d, α) rows read from the repo; tool offset (0, 0, 0.18) m |
| `JOINT_LIMITS`, `JOINT_NAMES`, `LINK_NAMES` | ±2π per joint; names used in the MJCF |
| `dh_transform(a, d, alpha, theta)` | one link transform Rz(θ) Tz(d) Tx(a) Rx(α) |
| `fk(q, tcp=True)` | forward kinematics, (…, 6) → (…, 4, 4) |
| `ur5_mjcf_xml()` | builds the MJCF text from `UR5_DH`, without importing MuJoCo. Uses `_rx_quat` (exact quarter turns with `sqrt(0.5)`, WP 1.1), `_num` and `_vec` for formatting |
| `UR5_ASSET_PATH` | `src/twin/assets/ur5.xml` |
| `load_ur5_model()` | `mujoco.MjModel.from_xml_string(ur5_mjcf_xml())` (lazy import) |

The MJCF places every body frame on its own joint axis (hinge about +z, `qpos` = q), with sites
`flange` and `tcp`. Geoms are visual-only capsules (`contype="0"`), so the arm has no collisions yet.

### `twin.repo_import`

`src/twin/repo_import.py` · implemented · [API](reference/twin.repo_import.md)

Gives the twin the repo's own conversion functions, so it cannot drift from production.
`load_eef_pose_adapter()` loads `third_party/rlinf_runtime/rlinf/envs/world_model/eef_pose_adapter.py`
*by file path* with `importlib`, registers it in `sys.modules` under a private name, and caches
it (`functools.cache`). Loading by path avoids `import rlinf...`, which would run the runtime's
package `__init__` and pull in Ray and the whole training stack. `EEF_POSE_ADAPTER_PATH` is the
file's location.

WP 6.1 adds the policy side, for the demo check:

| Name | What it does |
|---|---|
| `load_pose_utils()` | the Cosmos policy's `pose_utils.py` by file path (`POSE_UTILS_PATH`; torch and scipy) |
| `load_policy_window_methods()` | `UR5EEFLeRobotDataset._build_index`, `._select_observation_rows` and `._build_relative_eef_action`, compiled with `ast` from the vendored `ur5_eef_lerobot_dataset.py` (`POLICY_DATASET_PATH`) together with its two feature-name constants; plus the file's `source_sha256`. The module itself cannot be imported here (it needs `lerobot`); nothing is copied, and tracebacks show the vendored file's line numbers |

### `twin.ik`

`src/twin/ik.py` · implemented · [API](reference/twin.ik.md)

Joint angles for end-effector poses. numpy only.

| Name | What it does |
|---|---|
| `joint_frames(q)` | the 7 frames T_{B,i} along the arm, (7, 4, 4) |
| `jacobian(q)` | geometric Jacobian (6, 6) at the TCP, from `joint_frames` |
| `branch_of(q)` | which of the 8 UR5 solution families (shoulder, elbow, wrist) q belongs to |
| `ik_analytic(T_BE)` | closed-form IK: all solutions, up to 8 |
| `nearest_equivalent`, `initial_configuration` | pick the solution closest to a reference (when only an EEF pose is known) |
| `IKConfig`, `DEFAULT_IK` | tolerances (1e-6), damping settings, maximum step, joint limits |
| `pose_error(T_target, T)` | 6-D error: position difference and `so3_log` of the rotation difference |
| `ik_dls(T_target, q_seed)` → `IKResult` | damped least squares from a warm start |
| `track_path(T_targets, q_start, dt)` → `PathIKResult` | `ik_dls` frame by frame, each seeded with the previous solution, plus feasibility flags |
| `UR5_MAX_JOINT_SPEED` | π rad/s per joint (180 deg/s) (check) |

### `twin.actions`

`src/twin/actions.py` · implemented · [API](reference/twin.actions.md)

One policy chunk to 64 joint targets, exactly as production converts it.

| Name | What it does |
|---|---|
| `ACTION_DIM`, `identity_actions(n)` | 10; a chunk that does not move |
| `ActionCheckConfig`, `check_actions(a)` → `ActionReport` | hard errors (shape, NaN, degenerate rot6d) and warnings (large steps, gripper range) |
| `AdapterConfig`, `PRODUCTION_ADAPTER` | the resolved production settings (gains, frame, 15/30 Hz, gripper clip) |
| `actions_to_eef_targets(state, a)` → `EEFTargets` | the repo conversion in float32: chain, clip, resample, Ctrl-World alignment |
| `eef_state_to_T(states)` | 7-D EEF states (axis-angle) to 4×4 poses |
| `ActionsToJoints(T_WB).step_chunk(state, a, q)` → `JointChunk` | checks + EEF targets + T_WB⁻¹ + `track_path` |

## Scene, cameras and the session

### `twin.scene`

`src/twin/scene.py` · implemented (WP 2.3, `fixed_closed` only; θ_snap WP 3.4 + 6.2) · [API](reference/twin.scene.md)

The physical scene of T3 (spec: `docs/thesis/wp23_scene_spec.md`): table, ThinkPad T430 (base on
a free joint, battery capsule raising the rear, lid on a hinge with dry friction), the UR5 from
`twin.robot` with gravity compensation and a near-ideal servo, and the 2F-85 baked closed
(`twin.gripper`). Every number comes from `configs/twin_laptop_scene.json` (value, unit, source,
open item) or a generated asset. MuJoCo; noslip (10 iterations, tolerance 0) removes the
dry-friction creep. ψ has a falling-shut angle θ_snap (O33, `docs/thesis/wp34_62_spec.md` §0):
below it a closing torque frictionloss + m g l_c acts on the lid; θ_snap = 0 (the default) skips
that code path, so WP 2.3's rollouts are unchanged bit for bit. The controller (delay and gains)
is not in the scene: it is the stage before it (`twin.controller`).

| Name | What it does |
|---|---|
| `load_scene_config(path)` → `SceneConfig` | reads the config (`render.robot_visual`: mesh or capsule robot), checks every leaf's provenance (`ALLOWED_SOURCES`), `value(key)` in SI units |
| `LaptopGeometry`, `PhysicsParams`, `NumericalSettings`, `GripperModel` (`.from_config`) | geometry and placement; one ψ; simulator settings; the gripper (`commanded_open`, `opening` raises for `parallel`, O27) |
| `hold_requirement(geometry, m, c, theta_low=None)`, `hold_ok(geometry, params)` | max of m g l_c \|cos(θ − β)\| over [θ_low, θ₀]; the analytic hold test (conservative vs MuJoCo) on [`hold_range_low`, θ₀] |
| `hold_range_low(geometry, theta_snap)`, `snap_torque(geometry, params)` | θ_snap if positive, else θ_hold,min (WP 2.3); the closing torque below θ_snap, frictionloss + m g l_c |
| `placement_fraction(geometry)`, `hinge_xy_from_tcp(tcp_xy, yaw, geometry)` | f = cos θ₀ + s/L; the hinge middle from a closed-lid TCP point at f L on the lid's centre line |
| `laptop_base_pose(...)`, `lid_point(...)` | frame L in B (tilted by β); a lid point in B at a lid angle |
| `LaptopScene(config, params)`: `mjcf_xml`, `reset`, `step_chunk`, `get_state` | the scene; `step_chunk` is a first-order hold over 16 substeps and returns a `ChunkRollout` (with `snap_active` per frame) |
| `LaptopScene.place(state)` | sets a state kinematically (arm, laptop, lid; no simulation), for rendering (WP 3.1) |
| `LaptopScene.table_collision(q_path)`, `touches_lid(q)` | kinematics and collision distance only: gripper or wrist geoms in the table (A_feas, Step 6.2); gripper in the lid |
| `ParamPrior(config, snap=False).sample(rng)` | p(ψ) of spec §4 with the analytic hold test as rejection, `rejection_rate`; `snap=True` also draws θ_snap (last), and **Θ for verdicts and Step 5.1 must use it**; `snap=False` is WP 2.3's prior bit for bit |
| `scripted_close(config)` → `ScriptedClose` | the operator-like close: one line through the lid's top edge at θ₀ and the closed-lid point, min-jerk, IK |
| `replay_measured_joints(config, data, e, until, forward_yaw)` → `DemoReplay` | a demo replayed with its measured joints, the laptop placed from its own WP 6.3 descent |

### `twin.gripper`

`src/twin/gripper.py` · implemented (WP 2.3) · [API](reference/twin.gripper.md)

MuJoCo Menagerie's Robotiq 2F-85 (copied unchanged to `src/twin/assets/robotiq_2f85/`, commit in
the config) baked closed: simulated to rest at the closed position, every geom pose read relative
to `base_mount`, written as one rigid body (visual meshes, the four pad boxes, a body box, the
combined inertia, the sites `gripper_mount_face` and `gripper_fingertip`). A mesh's pose is written
without the mesh's own frame, which MuJoCo adds on loading (O46). `gripper_tape` is a visual-only
placeholder that fills the gap between the pads, because the real taped fingers touch (O35).

| Name | What it does |
|---|---|
| `closed_ctrl()` | the closed position from the config (229/255) |
| `menagerie_rest_geoms(ctrl)` | every Menagerie geom at rest: name → (pos, quat) in base_mount (A8 reference) |
| `bake_closed_gripper(ctrl)` → `BakedGripper` | the bake: geoms, tape placeholder, pad gap, driver angle, inertia, mount face and fingertip |
| `baked_gripper_xml(baked)` | the generated asset `src/twin/assets/robotiq_2f85_closed.xml` |
| `mesh_assets()` | the Menagerie meshes as bytes for `MjModel.from_xml_string(..., assets=)` |

### `twin.sensitivity`

`src/twin/sensitivity.py` · implemented (WP 3.4 Part A) · [API](reference/twin.sensitivity.md)

Which parameters of ψ the cameras could see (spec `docs/thesis/wp34_62_spec.md` §1). Scenarios
S1–S3 (the scripted close at θ₀ = 45, 35, 55°, demo-like) and S4 (off-demo: S1 stopped where the
lid reaches 10°, then a 5 cm lift and a 2 s hold); columns: ψ main and extra, and four geometry
offsets for comparison. Outputs per frame: the lid angle and the base pose; report only: the
finger-lid force and the TCP yield. Runs go through a process pool in order, so results are
bitwise the same for any number of workers (C3).

| Name | What it does |
|---|---|
| `Column`, `psi_columns(cfg)`, `geometry_columns(cfg)`, `all_columns(cfg)`; `MAIN_PSI`, `EXTRA_PSI`, `PSI`, `GEOMETRY` | the 12 columns: default, range (prior or ±1 cm / θ₀ ±5° / yaw ±10°), distribution; `points(n)` (log-spaced for log-uniform) |
| `Scenario`, `build_scenarios(cfg)` | S1–S4 (S4 needs one default run of S1 for its stop frame) |
| `SceneSimulator(cfg, scenarios, base, numerical)(scenario, values)` → `Outputs` | one run with the given column values; the geometry offsets keep the path and the base fixed; `admissible(values)` is the hold test |
| `run_many(simulate, tasks, workers)` | the runs, in order, serially or in a spawn process pool |
| `global_sweep(columns, scenarios, simulate)` → `SweepResult` | each column over its range at 5 points, the others at the default: max \|Δθ\| (deg) and max base displacement per scenario |
| `local_sensitivity(columns, scenarios, simulate, points)` → `LocalResult` | S_tj = ∂θ(t)/∂ln p_j by central differences (×1.1, /1.1); `norms`, `cosines`, `condition` of the stacked matrix |
| `Rule`, `RULE`, `classify(sweep, local)` → `Verdict` per column | visible in demos (≥ 1° or ≥ 2 mm in S1–S3), off-demo only (S4), invisible; confounded pairs (\|cos\| ≥ 0.95 at the default and in ≥ 8 of 10 draws) |
| `snap_prior_draws(cfg, n, seed)`, `sample_columns(...)`, `recovery_targets(...)`, `recover(...)` → `RecoveryRow` | draws of the snap prior; the synthetic recovery: random search plus a pattern-search refine, success within 0.5° |
| `PartAPlan`, `default_plan(cfg)`, `digest(...)` | everything Part A runs, fixed before the first run; a sha256 of the sweep and local arrays |

### `twin.cameras`

`src/twin/cameras.py` · implemented (WP 3.1) · [API](reference/twin.cameras.md)

The three physical cameras as pinhole cameras (spec: `docs/thesis/wp31_cameras_spec.md`). Every
number is in `configs/twin_cameras.json`, and every one is a labelled placeholder for synthetic
tests only (O28): WP 3.3 or the lab fills them. `PHYSICAL_CAMERAS` (`d405_0_rgb`, `d405_1_rgb`,
`d435_rgb`; main, side, wrist), `DATASET_IMAGE_SIZE` (480, 640), `LOOP_IMAGE_SIZE` (192, 320).

| Name | What it does |
|---|---|
| `CameraIntrinsics`: `K()`, `resized(h, w)` | OpenCV pinhole intrinsics, pixel centres at integer coordinates |
| `Camera(name, intrinsics, T_WC=...)` or `Camera(name, intrinsics, body=..., T_EC=...)` | a fixed camera, or one attached to `wrist_3_link` with `T_EC` in the TCP frame |
| `load_cameras(path)` → `{name: Camera}` | reads and checks the config |
| `look_at(position, target, up)` | `T_WC` of a camera, OpenCV axes |
| `camera_mjcf(camera)` | the MuJoCo `<camera>` with the exact K (off-centre principal point, fx ≠ fy) |
| `camera_pose_world(camera, data)` | `T_WC` in the current state; moves with the arm for the wrist camera |
| `project(K, T_WC, p_W)` | pinhole projection, the reference the renders are tested against (C1, C2) |

### `twin.ur5_meshes`

`src/twin/ur5_meshes.py` · implemented (WP 3.1) · [API](reference/twin.ur5_meshes.md)

The UR5 (CB-series) meshes on the DH bodies, so that the rendered robot has the real one's
outline (the DH capsules do not). From ROS-Industrial's `universal_robot` (BSD-3-Clause; copied to
`src/twin/assets/ur5_meshes/`, source in `SOURCE.md` there). Visual only: no contact, no mass, so
the physics is bitwise that of the capsules (C7). `render.robot_visual` in the scene config
switches between `"mesh"` (default) and `"capsule"`.

| Name | What it does |
|---|---|
| `URDF_JOINTS`, `VISUAL_ORIGINS` | the source's joint origins and mesh origins, in plain numbers |
| `DH_TO_URDF` | the constant transform from each DH body to the source's link frame (C6) |
| `mesh_pose(link)` | the mesh's pose in its DH body |
| `mesh_assets()`, `asset_elements()`, `add_mesh_visuals(robot, rgba)` | the files as bytes, the `<mesh>` elements, and one visual geom per body |

### `twin.render`

`src/twin/render.py` · implemented (RGB WP 1.1, masks WP 3.1) · [API](reference/twin.render.md)

Images of the twin. `TwinRenderer(model, height=192, width=320)` keeps one `mujoco.Renderer`
(the OpenGL context is expensive, so it is reused). `render(data, camera)` checks that the camera
exists (`mj_name2id`, else `KeyError`), then calls `update_scene` and `render`, and returns a new
`uint8` array (H, W, 3). It never calls `mj_forward` and never changes `data`: the caller keeps
the state up to date. Usable as a context manager (`with TwinRenderer(...) as r:`).

`render_masks(data, camera, parts=..., robot_links=None)` returns the visible-part masks as a
`twin.masks.MaskSet` (`source="render"`, 480×640, score 1.0). Parts: `robot`, `lid`, `base` (the
laptop's), `laptop` (= lid ∪ base), `table`, `background`, and `robot.<link>` for one of
`ROBOT_LINKS`. `robot_links` limits what counts as `robot`; the other links still occlude (O42).
`geom_ids(data, camera)` is the id image behind it, drawn without multisampling in a GL context
of its own: multisampling would blend ids where two geoms meet.

### `twin.camera_fit`

`src/twin/camera_fit.py` · implemented (WP 3.3) · [API](reference/twin.camera_fit.md)

Fits a fixed camera's pose, f, cx and cy to SAM 3's robot masks, by rendering the robot at the
measured joints (spec: `docs/thesis/wp33_camera_fit_spec.md`). Trusted only for a camera that
passed the synthetic test (Part A) first. Results: `docs/thesis/progress.md`, WP 3.3.

| Name | What it does |
|---|---|
| `CameraParams(T_WC, f, cx, cy)`; `to_vector`, `from_vector` | a pinhole camera with fx = fy; the 9 numbers the optimiser changes (the pose relative to a reference) |
| `ROBOT_LINKS_SEEN` | the links that count per camera (O42); the others are drawn and hide what is behind them |
| `SilhouetteRenderer(camera, links, q)`: `masks`, `labels`, `ious` | robot masks of N arm poses from any camera, about 0.3 ms each; the same pixels as `twin.render` (tested) |
| `loss(renderer, params, observed)` | 1 − mean IoU |
| `fit_camera(camera, links, q, masks, init, known_intrinsics=False, ...)` → `CameraFit` | Nelder-Mead from several starts: quarter resolution, then the best two at full resolution |
| `perturb(params, rng)`, `noisy_masks(labels, rng)` | Part A's initial guesses and synthetic observed masks |
| `workspace_grid(geometry)`, `reprojection(a, b, points)`, `pose_errors(a, b)` | how far apart two cameras are, in pixels over the laptop's working volume and as a pose |
| `tcp_speed`, `candidate_frames`, `farthest_point_order`, `reject_reason`, `build_sets` | Step 0b: which frames are used, and the fit and held-out sets from the two halves of the split |
| `write_fit(raw, camera, params, source, uncertainty)` | a copy of the camera config with the fitted values |

### `twin.replay`

`src/twin/replay.py` · implemented (10 Dec; report-only tools) · [API](reference/twin.replay.md)

A demo replayed in the laptop scene, as the scene's full `qpos` per frame: what the videos and the
viewer show. Both set the stored states; neither simulates. How to use it:
[Videos and the viewer](visualise.md).

| Name | What it does |
|---|---|
| `SceneReplay` | `qpos` (N, nq), the demo's `frames` (N,), `fps`, `episode`, `drive`, the hashes of the scene and camera configs, the MuJoCo version |
| `build_replay(data, episode, drive)` | `"measured"`: the measured joints (`replay_measured_joints`); `"commanded"`: recorded commands → policy windows → `ActionsToJoints` → controller M1 (WP 6.2's end-to-end run), whole 64-frame chunks only |
| `save_replay(path, replay)`, `load_replay(path)` | `.npz`; loading raises `ReplayMismatch` when a config hash or the MuJoCo version differs |
| `config_sha256(path)` | hash of a JSON config's content, the same on Windows and Linux |
| `show_frame(model, data, qpos)` | puts one stored state into `data` |

### `twin.init_fit`

`src/twin/init_fit.py` · skeleton · [API](reference/twin.init_fit.md)

The per-episode scene fit of Step 2. `EpisodeFit` (episode id, best and near-optimal
`SceneState`s, IoU per view, q0); `SCENE_CACHE_DIR` = `scene_cache/`; `fit_episode` and
`load_cached_fit` raise `NotImplementedError` (WP 3.2).

### `twin.controller`

`src/twin/controller.py` · implemented (WP 3.4 + 6.2) · [API](reference/twin.controller.md)

The controller model between the commanded joints and the arm (proposal Step 3, M3; spec
`docs/thesis/wp34_62_spec.md` §2): a delay of d frames, then a first-order lag with gain K per
joint, q̂(t) = q̂(t−1) + K ⊙ (q_cmd(t−d) − q̂(t−1)), q̂(t) = q0 for t ≤ d. M0 is the delay only
(K = 1, an exact shift), M1 one shared K, M2 K per joint. Fitted on the fitting half by least
squares on the joints (a grid over d; a grid then golden-section search over K), evaluated on the
calibration half by WP 6.1's TCP error, frames [11, L − 3]. Chosen (4 Dec): **M1, d = 2 frames,
K = 0.2217** (`configs/twin_controller.json`).

| Name | What it does |
|---|---|
| `ControllerModel(delay, gain)`: `reset(q0)`, `step(q_cmd)`; `.from_params(params)` | the model, stepped chunk by chunk; the last d commands and q̂ are carried across calls (C5) |
| `ControllerParams(model, delay, gain)` | one fitted model, validated (M0: K = 1; M1: one K; d in 0..10; K in (0, 1]) |
| `simulate(q_cmd, q0, delay, gains)` | the model for a batch of episodes and gain vectors, bit for bit what `ControllerModel` gives |
| `EpisodeJoints`, `episode_joints(data, episodes)`, `eval_mask(length, start)` | commanded and measured joints per episode (joint backup); the fitted and evaluated frames |
| `fit_controller(episodes, model)` → `ControllerFit`, `fit_on_split(data, split, models)` | the least-squares fit; on the fitting half only |
| `select_model(medians)` | the simplest model within 0.05 mm of the lowest calibration-half median |
| `predict(episode, params)`, `tcp_errors(episodes, params, start)`, `errors_from(...)` → `TrackingErrors` | q̂ from the measured frame 0 and the recorded commands; FK(q̂) vs FK(q_meas) per frame, with the frame type and per-joint errors |
| `load_controller_params(path, model)`, `load_controller_config(path)`, `CONFIG_PATH` | the fitted models of `configs/twin_controller.json` (the chosen one by default) |

### `twin.session`

`src/twin/session.py` · kinematics and the controller stage implemented; physics wired, not yet run with Θ · [API](reference/twin.session.md)

The twin of one environment through an episode.
`TwinSession(actions_to_joints, scene=None, controller=None)` with
`reset(eef_state, q0, scene_state=None)`, `step_chunk(actions)` → `ChunkResult` (joints, rollout,
renders, `q_hat`) and `reachability_summary()`. The chain per chunk: actions → `ActionsToJoints`
(q_cmd) → `ControllerModel` (q̂) → `LaptopScene.step_chunk(q̂, gripper)`; without a controller
q̂ = q_cmd, bit for bit the same as M0 with d = 0 (C6). It carries state between chunks: the
open-loop EEF state (`next_state`, as Ctrl-World does), the last commanded joint vector (the IK
seed for the next chunk) and the controller's state.

## Referee maths (Phase 1)

Pure functions on arrays: they import nothing from the scene and run no model. Their inputs are
scores and features that later WPs produce (the twin's τ_S with WP 2.3, Ctrl-World's re-runs
with WP 4.1, the features with WP 4.2); nothing calls them yet (WP 5.1).

### `twin.compare`

`src/twin/compare.py` · implemented (WP 1.3; the silhouette distance WP 4.3) · [API](reference/twin.compare.md)

Comparison of a rendered and a generated video through change features: Step 4 (eqs. (11)-(12),
P4) and Step 7.2 (eq. (16)). numpy; it does not know the encoder (V-JEPA 2 comes in WP 4.2).

| Name | What it does |
|---|---|
| `change_features(phi, phi_ref)` | eq. (11) for one camera: c [Tw, d] = φ − φ_ref; both inputs must be unit-normalised (`UNIT_NORM_TOL` = 1e-5) |
| `average_views(per_view)` | mean over cameras, keyed by `PHYSICAL_CAMERAS` names (role names are rejected), summed in a fixed order |
| `d_tilde(c_x, c_y, window_index)` | eq. (12): mean over the chunk's windows T_k of ‖c_x − c_y‖; a pseudometric, at most 4 (P4) |
| `grounded_scores(c_w, c_s, window_index)` → (S, κ) | eq. (16): S = min over the twin samples θ of D̃(c_w, c_s[θ]); κ = max D̃ between twin samples (0 for one sample) |
| `silhouette_change(masks)` | WP 4.3, the Step 4 remark's silhouette fallback for one part: c [T] = 1 − IoU(m_t, m_0) from `bool[T, H, W]` (two empty masks: IoU 1) |
| `silhouette_change_distance(masks_x, masks_y)` | WP 4.3: per part present in every frame of both sequences, mean over t ≥ 1 of \|c^x_t − c^y_t\|, then the mean over those parts; in [0, 1]. A frame is a mapping part → mask or a `MaskSet` |

`window_index` holds distinct integer positions (masks are rejected); the caller maps chunk k to
its windows T_k (open: no module owns this mapping yet, G3 in `open_items_and_deviations.md`).
The scores Q = −D̃ of eq. (13) are not computed here.

### `twin.verdict`

`src/twin/verdict.py` · implemented (WP 1.4) · [API](reference/twin.verdict.md)

Chunk-0 verdicts and the probe weight: Step 6 (eqs. (14)-(15), Definition 1, the table of
Step 6.4, P6, P8, P9, P11) and eq. (19) at chunk 0. numpy and `math`.

| Name | What it does |
|---|---|
| `Label`, `FAILURE_LABELS` | the five labels of Step 6.4; the order in which failures are reported |
| `TwinDecision`, `TWIN_DECISIONS` | `"effect+"`, `"effect-"`, `"none"`, `"undecided"` |
| `twin_decision(tau_s, eta0, eta, phase_ok)` | Definition 1 on τ_S(θ) over the twin samples; undecided outside the twin's phases; η ≥ η0 ≥ 0 enforced |
| `common_seed_effect(q_a, q_alt)` | Ctrl-World's common-seed estimate τ̂_W (P6) |
| `pooled_sigma(q_w)` | σ_W of eq. (15), pooled over candidates, n(R − 1) degrees of freedom |
| `significance(tau_hat, sigma, s0)` → (s_W, bool) | s_W = \|τ̂_W\| / σ_W and whether s_W ≥ s0 |
| `verdict(twin_dec, w_significant, sign_tau_w)` → `Label` | the table of Step 6.4 |
| `combine_probes(labels)` | one candidate's label from its J probes: any failure, else any consistent, else no verdict |
| `null_action_label(object_motion_score, sigma, s0)` | label of the null action (P8); reported for RQ1, never in the weights |
| `probe_weight(label, s_w, s0, alpha_w, w_min, probed)` | p_{i,0} of eq. (19) in [w_min, 1]; the no-verdict case is floored at w_min (decided 26 Nov) |
| `candidate_pair_deltas(q)`, `ranking_agreement(...)` | candidate pairs Δ of Step 6.2, for the audit (E1) only |

### `twin.conformal`

`src/twin/conformal.py` · implemented (WP 1.5) · [API](reference/twin.conformal.md)

Conformal threshold, divergence chunk and grounded weights: Step 7 (7.3, 7.4, eq. (17), P12),
eq. (18) with the soft ablation of Step 8.1, and the calibration rules of Steps 5, 5.3 and 7.3.
numpy, `math` and `fractions`. Chunks are 0-based; `k* = None` stands for k* = ∞.

| Name | What it does |
|---|---|
| `abstains(kappa, kappa_max, phase_ok)` | chunks where the twin abstains: κ_k > κ_max, or outside the phases |
| `trajectory_score(S, m, abstain)` | eq. (17): T = max over non-abstaining chunks of S_k / m_k (−∞ if all abstain) |
| `conformal_rank(n, alpha)`, `conformal_threshold(T_scores, alpha)` | the ⌈(n+1)(1−α)⌉-th smallest calibration score (rank in exact rationals); raises when n is too small |
| `divergence_chunk(S, m, kappa, kappa_max, phase_ok, q_alpha)` | k*: the first non-abstaining chunk with S_k / m_k > q_α, or `None` |
| `grounded_weights(k_star, N, w_min, *, soft, ...)` | g of eq. (18): hard step at k*, or the soft ablation (logistic around q_α on the running max) |
| `combined_weights(p0, g)` | w_k = p_k g_k of eq. (18) with p_k = 1 for k ≥ 1; not clipped, so w ∈ [w_min², 1] |
| `split_fit_calibration(episode_ids, seed)` | the 20/20 split of the demonstrations (Step 5) |
| `split_fit_calibration_stratified(strata, seed)` | the same split inside each stratum, joined: each half holds half of the RL eval episodes (O25 (a), 1 Dec); the close split is stored in `configs/close_twin_split.json` (V15) |
| `per_chunk_scale(S_fit)` | m_k: median score per chunk on the fitting half (Step 7.3) |
| `calibrate(scores, abstain, fit_ids, calib_ids, alpha)` → `Calibration` | m from the fitting ids, q_α from the calibration ids |
| `appearance_floor(delta_q_s_appearance)` | η0 = 95th percentile of \|ΔQ_S\| and η = 2 η0 (Step 5.3) |
| `RefereeDefaults`, `DEFAULTS` | frozen constants s0 = 2, α = 0.1 |

## Chunk-0 probes (Phase 2)

### `twin.probes`

`src/twin/probes.py` · implemented (WP 2.2) · [API](reference/twin.probes.md)

The interventions of Step 6.2: probes ã = a + ε B c, the null action, and the admissibility
set A_feas ∩ A_demo (Proposition 7, Assumption M6). Unlike the referee maths above, it uses the
kinematics: `ActionsToJoints` for feasibility and the repo's rotation functions (through
`repo_import`, torch, lazy) for the rotation path. It does not run the probes: Ctrl-World re-runs
are WP 4.1; the twin's effect τ_S will come from the scene (`twin.scene`, WP 2.3).

A probe displaces the 15 Hz EEF path in frame W by δ_t = ε (B C)_t / max_s ‖(B C)_s‖,
C = c.reshape(n_basis, 3), so ε (metres) is exactly the largest displacement. The position
deltas are solved through the unchanged rotation path, dp̃_i = dp_i + M_i⁻¹ (δ_{i+1} − δ_i) / (g s),
with M_i = R_i in production (`translation_frame="body"`).

| Name | What it does |
|---|---|
| `smooth_basis(H, n_basis)` | B (H, n): b_j(s) = (1 − cos jπs)/2 at s = t/H, t = 1..H, peak 1; zero displacement and velocity at t = 0 |
| `axis_directions(n_basis)` | the 6 n signed unit directions (one pattern, one axis of W): the default candidates |
| `probe_displacement(B, c, eps_m)` | δ (H, 3) in W, largest norm exactly `eps_m` |
| `make_probe(actions, eef_state0, B, c, eps_m, adapter)` | ã (H, 10): only the position channels change; ε = 0 returns a |
| `null_action(eef_state0, gripper_now=None)` | zero deltas, identity rot6d, the *current* gripper (read as Ctrl-World reads the state) |
| `probe_feasible(ã, eef_state0, a2j, q0, scene=None)` → (bool, reasons) | A_feas through `ActionsToJoints`: `invalid_action`, `unreachable`, `joint_limit`, `joint_speed`, `branch_switch`; with a `LaptopScene`, `table_collision` (a gripper or wrist geom in the table; the laptop is not checked) |
| `in_demo_range(ã, stats, ctrl_states=None)` | A_demo as closed per-channel boxes: the policy's action `q01`/`q99` and/or Ctrl-World's `state_01`/`state_99` on the converted EEF states (placeholder until the statistics exist) |
| `select_directions(a, twin_effect_fn, candidates)` | the twin's two directions: largest sign-consistent min \|τ_S\| (effect), smallest max \|τ_S\| (none), as in Definition 1 |
| `propose_probes(...)` → `ProbePlan` | all of Step 6.2 for one candidate: a's admissibility, one probe per candidate direction, rejected ones logged, the twin's two directions, or a `NoProbeReason` |
| `candidate_s_w(s_w, roles)` | one s_W per candidate for `verdict.probe_weight` (O8 default rule: the effect probe's s_W, else the max) |
| `Probe`, `ProbePlan`, `NoProbeReason` | see [Data types](types.md) |

## Trust weighting

### `rlinf_modified.algorithms.trust`

`src/rlinf_modified/algorithms/trust.py` · implemented (WP 1.2) · [API](reference/rlinf_modified.algorithms.trust.md)

Proposal Step 8.2: imputed rewards (eq. (20)) inside the group-normalised suffix advantages
(eq. (4)), with both scale options of decision D1 (`docs/thesis/notes/d1_scale_policy.md`). Torch.

| Name | What it does |
|---|---|
| `group_members(group_index)` | column indices of every group, [groups, G]; groups need not be contiguous (production groups span ranks) |
| `suffix_returns(r, dones, gamma)` | R_ik = Σ_{j≥k} γ^{j−k} r_ij, cut at done boundaries; the same operations as the old function |
| `trust_weighted_rewards(r, w, group_index)` | eq. (20) only: r̂ = w r + (1 − w) m_k |
| `trust_weighted_suffix_advantages(...)` → (A, `TrustStats`) | the full computation; `std_source` ∈ {`"weighted"` (A, default), `"unweighted"` (B)} |
| `TrustStats` | share of w < 1, mean w, std ratio per group and chunk, max \|A\| |
| `_impute`, `_normalise`, `_check_weights` | building blocks; the tests call `_impute` directly for w = 0 (P14 (c)), which the public functions reject |

### `rlinf_modified.algorithms.advantages`

`src/rlinf_modified/algorithms/advantages.py` · implemented · [API](reference/rlinf_modified.algorithms.advantages.md)

The synthetic engine's advantage function `grpo_action_suffix_advantages`, with optional
`weights` and `std_source`. With `weights=None` the original lines run unchanged (tested against a
frozen copy); otherwise it builds a contiguous group index and calls
`trust_weighted_suffix_advantages`.

## Recorded data (Phase 6)

### `twin.demo_data`

`src/twin/demo_data.py` · implemented (WP 6.1) · [API](reference/twin.demo_data.md)

Loads the lab's laptop dataset (LeRobot v3) and checks it against the layout as found on 30 Nov
(`docs/thesis/data_inventory.md` §2), so a different file or a wrong assumption fails loudly (G2).
numpy, pyarrow; system `ffprobe`/`ffmpeg` for the optional video checks.

| Name | What it does |
|---|---|
| `load_demo_data(root, joint_backup=...)` → `DemoData` | `meta/info.json`, `meta/episodes`, every `data/chunk-*/file-*.parquet`, and the joint backup `*.bak_joint_to_eef_20260606` when present; no checks |
| `DemoData.rows(e)`, `.episode_ids()`, `.video_path(cam, e)` | row numbers of an episode in frame order; the episodes; the video file of a camera |
| `ExpectedLayout`, `LAPTOP_LAYOUT` | the layout as found, with tolerances a margin above the values found |
| `check_layout(data, expected, video=None)` → `LayoutReport` | features and names, three RGB cameras, AV1 30 fps; frame and timestamp grid; cameras aligned and back to back; gripper k/255; positions within reach; \|r\| ≤ 3.31; home rows exactly frame 0 and the last two; joint backup aligned and FK(joint action) = EEF action. With `video`: codec, size, fps and frame count by ffprobe, RGB order and frame index against the lab's PNG of frame 0 |
| `home_target_mask(data)` | the rows that command the home joints (V25), from the joint backup, else from the EEF position |
| `rotvec_branches(data)` → `BranchReport` | rows where state and action encode nearby rotations as vectors more than π apart (V24); compared by geodesic angle |
| `FfmpegVideo` | `VideoTools` with the system ffprobe/ffmpeg: frames selected by decode index (`select=eq(n,N)`), libdav1d; `iter_gray(path, box)` streams every frame of a file in decode order as a gray crop (one ffmpeg process, nothing held but the current frame; WP 6.3); `iter_rgb(path, first, count)` streams a range of frames in colour; `decoder=None` lets ffmpeg choose (tests) |
| `frame_number(t, fps)` | decode index of a video time; raises off the frame grid |

### `twin.demo_check`

`src/twin/demo_check.py` · implemented (WP 6.1) · [API](reference/twin.demo_check.md)

The T2 demo check (V14 as re-specified on 30 Nov): the policy's 10-D actions built from the
recorded episode as the policy's dataset builds them, converted back by the production
conversion, tracked by the twin, and compared with the commanded and measured joints.

| Name | What it does |
|---|---|
| `policy_windows(data, e, starts=None)` → `PolicyWindows` | the policy's training windows (every start its dataset indexes, or `starts`), through `load_policy_window_methods()`: anchor = recorded state, targets = recorded actions at t + i/15 s, 10-D float32 |
| `round_trip(data, windows, home)` → `RoundTrip` | `actions_to_eef_targets` back to 15 Hz waypoints vs the recorded ones: position, geodesic rotation, gripper; home targets masked |
| `conditioning_branches(data, windows)` → `ConditioningBranches` | the rotation vectors production hands Ctrl-World: the anchor unchanged, targets with \|r\| ≤ π, branch jumps (V24) |
| `chunk_starts(L)`, `track_episode(data, e)` → `Tracking` | rollout-aligned chunks (0, 64, ...) that stop before the home rows; `ActionsToJoints` with W = B; errors against the commanded joints |
| `fit_lag(data, episodes, max_lag)` → `LagFit`, `lag_errors(...)` → `LagErrors` | integer lag between commanded and measured joints (median EEF position error); errors at a given lag |
| `Split`, `load_split(path)` | the stored fit/calibration split (`configs/close_twin_split.json`) |
| `summarize(x)` | n, median, p95, max |
| `Thresholds`, `THRESHOLDS` | the pass thresholds fixed before the first real run (1 Dec) |
| `run_demo_check(data, split)` → `DemoCheckReport` | everything above for every episode: per-episode rows, distributions per half, threshold checks |

### `twin.lid_descent`

`src/twin/lid_descent.py` · implemented (WP 6.3) · [API](reference/twin.lid_descent.md)

Laptop placement from the robot's descent onto the lid. The fingers slide along the lid and the
descent starts in the air, so the TCP path shows neither the hinge nor the contact (O31); the
hinge comes later from the calibrated side camera (WP 3.3). numpy; system `ffmpeg` for the side
camera.

| Name | What it does |
|---|---|
| `tcp_path(data, e)` → `TcpPath` | FK of the measured joints (joint backup), home rows out: frames, TCP positions, tool z axes in B |
| `smooth_path(p, width)` | centred moving average, ends padded |
| `SegmentRule`, `detect_descent(frames, p, tool_z)` → `DescentSegment` | the final descent to the lowest point: back from the last descending frame (≥ 15 mm/s within 45° of straight down) over descending and paused frames; end = first frame within 2 mm of the lowest; `z_closed` (plateau median), `z_lowest` (lowest raw height), horizontal direction, tilt, straightness |
| `LidAssumptions`, `closed_lid_gap(z, tool_z_z, a)`, `gap_variants(a)` | the consistency check: fingertip height on the closed lid minus `table_z + thickness` (PSREF T430); the table height and tip offset ±1 cm, the thickness range |
| `region_change(frames, windows)`, `OnsetRule`, `lid_onset(signal)` | side camera, report only: mean change of a fixed region against a reference frame (brightness removed), in one pass over the stream; the first sustained rise above 3 × the baseline |
| `Criteria`, `run_lid_geometry(data, split, video=None)` → `LidReport` | every episode: descent, closed-lid gaps, camera onset; statistics per split half; the criterion (descent found in ≥ 35 of 40); `to_json()` |
| `group_stats(values)`, `circular_stats(x)`, `CIRCULAR_KEYS` | pooled statistics per quantity; directions (the descent yaw) on the circle: mean = atan2(mean sin, mean cos), std = sqrt(−2 ln R), median/min/max unwrapped to the mean ± 180° (WP 6.3 fix, 2 Dec) |

## Masks of the real frames (WP 4.3)

SAM 3 masks of the four tasks' first frames, in the format the renderer's masks share
(WP 3.1), so the initialiser (WP 3.2) compares them part by part. Spec:
`docs/thesis/wp43_sam3_spec.md`; prompts frozen in `configs/sam3_prompts.json`.

### `twin.masks`

`src/twin/masks.py` · implemented (WP 4.3) · [API](reference/twin.masks.md)

The shared mask format. numpy only.

| Name | What it does |
|---|---|
| `MaskSet(image_id, camera, height, width, masks, scores, source, flags)` | one image of one camera: part name → `bool[480, 640]` (native size only; a transposed mask is rejected), a score per part in [0, 1] (1.0 for `source="render"`), flags such as `count_mismatch:cup` or `empty:robot`; validated on construction (`MaskFormatError`) |
| `save_masksets(sets, folder, overwrite=False)` | one compressed `.npz` per image (one array per part) plus `index.json` with the rest; refuses duplicate ids and an existing index |
| `load_masksets(folder)` → `{image_id: MaskSet}` | bit-exact round trip, in index order; refuses an `.npz` whose parts differ from the index |
| `mask_iou(a, b)`, `part_ious(a, b)` | IoU of two masks (1.0 when both are empty); per part present in two sets of the same camera, e.g. SAM 3 against rendered |

### `twin.sam3_masks`

`src/twin/sam3_masks.py` · implemented (WP 4.3) · [API](reference/twin.sam3_masks.md)

The adapter around `scripts/sam3_runner.py`, which runs in SAM 3's own environment. Imports no
torch and no SAM 3; the subprocess uses `/data/moro/envs/sam3/bin/python` (`SAM3_PYTHON`).

| Name | What it does |
|---|---|
| `run_sam3(images, prompts, *, env_python, out_dir, ...)` → `Sam3Output` | writes `job.json`, calls the runner (`HF_HOME` set, `HF_HUB_OFFLINE=1`, no `PYTHONPATH`), reads every `Instance` (prompt, score, `bool[H, W]` mask, box) back. Errors: `Sam3RunnerNotFound`, `FileNotFoundError` (an image, before the call), `Sam3CudaUnavailable` (exit 3), `Sam3RunnerFailed` (any other non-zero exit, with stderr), `Sam3OutputError` (missing or malformed files) |
| `read_sam3_output(out_dir, expected=None)` | reads and checks a runner's `result.json` and `.npz` files |
| `select_instances(instances, expected_count, min_score, part=...)` | the top `expected_count` with score ≥ `min_score`, ordered left to right by mask centroid (names `cup_0`, `cup_1`, ...); `count_mismatch:<part>` when a different number passes |
| `merge_instances(instances, min_score, part=...)` | the union of every piece ≥ `min_score` (the robot) and the highest piece score; `empty:<part>` when none passes |
| `to_maskset(image_id, instances_by_prompt, parts)` | the `MaskSet` of one image under one task and camera's rules from the config |
| `load_prompt_config(path)`, `PROMPT_CONFIG_PATH` | the frozen config, structure checked (modes, counts, thresholds ≥ the processor floor) |
| `make_image_id`, `parse_image_id`, `physical_camera` | ids `"<task>/ep<NNN>/<camera key>/f<frame>"`; the other tasks' `d405_rgb` is the physical `d405_0_rgb` (check) |
| `first_frame_images(root, config, tasks=None, include_dev=False)`, `prompts_for(id, config)` | the first frames `laptop_data/other/g1_first_frames/<task>/ep<NNN>_<camera>.png`, dev set left out; the prompts of an image |
| `coverage_table(masksets, config)`, `part_is_right(set, part)` | per task, camera and part, the frames whose part matched its rule (no flag); refuses dev frames |
| `sam3_environment(...)`, `check_environment_report(report, checkpoint_sha256=...)` | S1: the runner's `--check-env` report and its check (SAM 3 imports, CUDA, the commit, the weights under `/data/moro` and not the home folder, the frozen sha256) |

### Running SAM 3

SAM 3 needs Python ≥ 3.12, PyTorch ≥ 2.7 and CUDA, so it has its own environment; nothing of
it runs in CI or on a CPU. The main suite tests the adapter against a stand-in runner
(`tests/fixtures/fake_sam3_runner.py`, which reuses the real runner's reader and writer).

- **Environment:** `/data/moro/envs/sam3` (uv venv, Python 3.12.16, torch 2.10.0+cu128,
  torchvision 0.25.0+cu128), SAM 3 editable from the gitignored clone `external/sam3` at commit
  `31cb7e62…`. Set up once in WP 4.3 Step 0a (`docs/thesis/progress.md`).
- **Weights:** `facebook/sam3` (gated; access granted) in the Hugging Face cache under
  `HF_HOME=/data/moro/cache/huggingface`, which `/data/moro/env.sh` and the shell profile both
  set; never in the 2 GB home folder. The adapter runs the runner with `HF_HUB_OFFLINE=1`, so a
  wrong `HF_HOME` fails instead of downloading 3.4 GB.
- **The runner** (SAM 3 environment only): `scripts/sam3_runner.py --job job.json --out DIR`
  (masks), or `--check-env` (S1). bf16 autocast with TF32, batch size 1.
- **From the main environment:** `twin.sam3_masks.run_sam3(...)`, or the WP 4.3 driver
  `python scripts/sam3_masks_run.py env | s4 | full | overlays | figure --episode N | video`.
  Outputs go to `laptop_data/other/sam3_masks/` (gitignored).
- **Privacy:** frames, masks and overlays of the duck, Push-T and cups tasks stay in gitignored
  folders; the side camera shows people in some laptop episodes too (spec §5).

## Scripts

| Script | What it does |
|---|---|
| `scripts/make_twin_ur5_mjcf.py` | writes `ur5_mjcf_xml()` to `src/twin/assets/ur5.xml` with `\n` line endings (same bytes on Windows and Linux) |
| `scripts/make_twin_fk_reference.py` | 1000 random joint vectors through the repo's `ur5_joint_actions_to_eef_states` in float64 → `tests/fixtures/twin_fk_reference_ur5.json`, with source hash and commit |
| `scripts/twin_view.py` | viewer: `--model ur5`, `--replay q.json/.npz`, `--demo-chunk [--chunks N]`, `--loop`, `--speed`; the laptop scene with `--scene laptop` and `--episode N` or `--replay ep004_replay.npz` ([guide](visualise.md)) |
| `scripts/twin_make_videos.py` | report only: videos of the twin replaying demos, next to the real main camera, and the replay files, to `outputs/videos/` ([guide](visualise.md)) |
| `scripts/make_code_deps.py` | the generated block of [deps.md](deps.md); `--check` fails if it is stale |
| `scripts/inspect_laptop_data.py` | data onboarding (30 Nov): prints the facts of `docs/thesis/data_inventory.md`; `--frames` extracts first frames and previews (read-only) |
| `scripts/check_laptop_demos.py` | WP 6.1 on the real data: `check_layout` with ffmpeg, `run_demo_check`, `outputs/wp61/` (report, CSV, four plots); `--write-split` stored the split once |
| `scripts/laptop_geometry_from_demos.py` | WP 6.3 on the real data: `run_lid_geometry` with the side camera streamed once, `outputs/wp63/` (`geometry.json`, CSV, plots); `--no-video`; `--restat` recomputes `geometry.json`'s statistics from the CSV (no detection, refuses if a linear statistic differs) |
| `scripts/make_twin_gripper_mjcf.py` | WP 2.3: bakes Menagerie's 2F-85 closed into `src/twin/assets/robotiq_2f85_closed.xml` (generated, never hand-edited) and prints the pad gap, mount face and fingertip |
| `scripts/twin_scripted_close.py` | WP 2.3: the scripted close (A1 numbers, contact slide, servo under load), R2 (prior rejection rate), R3 (wall time per chunk with and without noslip; `--chunk 64` by default, a policy chunk; WP 2.3 timed 32), PNG frames → `outputs/wp23/scripted_close/` |
| `scripts/twin_replay_demos.py` | WP 2.3, R1 (report only): episodes 4, 14, 24 with their measured joints, then a second run with the forward axis at 192°; PNG frames → `outputs/wp23/replay/` |
| `scripts/twin_sensitivity.py` | WP 3.4 Part A: the global sweep, the local measure, the identifiability table (R1), the synthetic recovery (R2), wall times (R6) and the C3 digest → `outputs/wp34_62/sensitivity/` (`report.json`, `table.md`, two plots); `--workers`, `--no-recovery` |
| `scripts/fit_twin_controller.py` | WP 6.2: fits M0–M2 on the fitting half, evaluates on the calibration half, chooses the model, checks C7; `--write-config` writes `configs/twin_controller.json`; R3, R4 (end to end), R5 (residual in the descent and at contact) → `outputs/wp34_62/controller/` |
| `scripts/sam3_runner.py` | WP 4.3, SAM 3 environment only: text-prompted masks of a job's images (every instance above the floor, `.npz` + `result.json`), or `--check-env` (S1); called by `twin.sam3_masks.run_sam3` |
| `scripts/sam3_masks_run.py` | WP 4.3 on the real first frames (main environment): `env` (S1), `s4` (determinism), `full` (the full run without the dev set; S5, S6, R1, R3, R5), `overlays` (R2, local only), `figure --episode N`, `video` (R4) → `laptop_data/other/sam3_masks/` |
| `scripts/sam3_video_smoke.py` | WP 4.3 R4, SAM 3 environment only: the video predictor on a folder of frames with one text prompt on frame 0, propagated forward; masks, times, peak memory and an overlay strip |
| `scripts/camera_fit_run.py` | WP 3.3: `frames` (Step 0b: frames, SAM 3, the sets), `part-a`, `r1` (synthetic), `part-b` (the real fit, B1–B3, R3–R6), each but the first with `--camera` → `laptop_data/other/camera_fit/` (local: the side camera shows people); never writes the config |
| `scripts/make_book_figures.py` | four figures of the book's FPO chapter, as PDF, into the folder given (CI: `docs/book/figures`) |
