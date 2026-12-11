# Data types

The records passed between modules. Shapes are for one chunk (B environments, 32 policy steps at
15 Hz, 64 frames at 30 Hz; N chunks per rollout; K twin samples). Field-level documentation is on
the API pages.

## Results passed between modules

| Type | Defined in | Fields |
|---|---|---|
| `ActionReport` | `twin.actions` | `ok`, `errors`, `warnings`, plus per-step diagnostics: `trans_norm`, `rot_angle`, `rot6d_col_norms`, `rot6d_cos`, `rot6d_residual`, `nonfinite`, `degenerate_rot6d`, `gripper_out_of_range` |
| `EEFTargets` | `twin.actions` | `policy_states` (B, 32, 7), `ctrl_states` (B, 64, 7), `ctrl_condition` (B, 64, 7), `next_state` (B, 7) |
| `IKResult` | `twin.ik` | `q` (6,), `converged`, `iters`, `pos_err`, `rot_err`, `at_limit` (6,), `min_singular_value` |
| `PathIKResult` | `twin.ik` | `q` (64, 6), `converged` (64,), `pos_err`, `rot_err`, `at_limit` (64, 6), `joint_step`, `speed_violation`, `min_singular_value`, `branch_switch`, `iters`; property `feasible` |
| `JointChunk` | `twin.actions` | `q` (64, 6), `gripper` (64,), `eef`, `action_check`, `ik`, `next_state` (7,); property `feasible` |
| `SceneState` | `twin.scene` | `laptop_xy` (2,) the hinge middle in B, `laptop_yaw` (hinge → front), `lid_angle` (0 = closed), `q` (6,), `gripper` (last command) |
| `ChunkRollout` | `twin.scene` | per frame (64 values each): `states`, `lid_angle`, `contact_finger_lid`, `max_penetration`, `base_pose` (64, 3), `finger_table_contact`, `gripper_commanded_open`, `qpos`, `qvel`, `tcp` (64, 3), `gripper_geoms` (64, 5, 3), `contact_s`, `lid_base_contact`, `max_lid_speed`, `max_base_speed`, `finger_lid_force`, `snap_active` (θ_snap torque acted); per chunk: `wall_time_s`, `first_contact_to_top_edge`, `instability_warnings` |
| `ScriptedClose`, `DemoReplay` | `twin.scene` | the scripted close (targets, TCP path, top edge, reset state, angle) and a demo replay (frames, measured targets, reset state, rollout, descent start, `z_lowest`) |
| `BakedGripper` | `twin.gripper` | the 2F-85 at rest: visual meshes, pad boxes, body box, tape placeholder, inertia, mount face, fingertip, pad gap, driver angle |
| `CameraParams` | `twin.camera_fit` | a fixed pinhole camera: `T_WC` (4, 4), `f` (fx = fy), `cx`, `cy`; methods `K`, `to_camera(name)`, `from_camera` |
| `CameraFit` | `twin.camera_fit` | `camera`, `params` (`CameraParams`), `loss`, `ious` (per frame), `starts` (`StartResult`: `guess`, `loss_coarse`, `params`, `loss` or None), `known_intrinsics`, `n_evals`, `seconds` |
| `SceneReplay` | `twin.replay` | a demo in the laptop scene, for videos and the viewer: `qpos` (N, nq), `frames` (N,), `fps`, `episode`, `drive`, `scene_config_sha256`, `camera_config_sha256`, `mujoco_version`; property `seconds` |
| `ChunkResult` | `twin.session` | `joints` (q_cmd), `rollout`, `renders` (dict per camera), `q_hat` (64, 6) the controller's output (q_cmd without a controller) |
| `EpisodeJoints` | `twin.controller` | `episode`, `q_cmd` (L, 6), `q_meas` (L, 6): one demo's commanded and measured joints |
| `ControllerFit` | `twin.controller` | `params` (`ControllerParams`), `sse_by_delay` (11,), `gain_by_delay` (11, 6), `episodes`, `n_frames` |
| `TrackingErrors` | `twin.controller` | per evaluated frame: `episode`, `frame`, `pos` (m), `joint` (n, 6) rad, `first_in_chunk` |
| `Scenario` | `twin.sensitivity` | `name`, `kind`, `q` (N, 6), `gripper`, `reset_state`, `geometry`, `stop_frame` (S4), `release_angle` (tests) |
| `Outputs` | `twin.sensitivity` | per frame of one run: `lid`, `base_xy` (N, 2), `base_yaw` (relative to the settled start), `finger_lid_force`, `tcp_yield`, `snap_active` |
| `SweepResult` | `twin.sensitivity` | `columns`, `scenarios`, `points` (n_cols, 5), per (column, point, scenario): `lid_dev_deg`, `base_dev` (m), `yaw_dev_deg`, `max_force`, `max_yield`; `default` runs |
| `LocalResult` | `twin.sensitivity` | `columns`, `scenarios`, `points`, `S` (scenario → per point (T, n_cols) deg per unit ln p); `matrix`, `norms`, `cosines`, `condition` |
| `Verdict`, `RecoveryRow` | `twin.sensitivity` | one row of the identifiability table (`visibility`, max Δθ and base per scenario, `confounded_with`); one synthetic recovery (`target`, `fitted`, `max_error_deg`, `success`) |
| `EpisodeFit` | `twin.init_fit` | `episode_id`, `best`, `near_optimal`, `iou_per_view`, `q0` |
| `Label` | `twin.verdict` | enum: `CONSISTENT`, `WRONG_REACTION`, `IGNORES_ACTION`, `INVENTS_EFFECT`, `NO_VERDICT` (Step 6.4) |
| `TwinDecision` | `twin.verdict` | `Literal["effect+", "effect-", "none", "undecided"]` (Definition 1) |
| `Calibration` | `twin.conformal` | `m` (N,) from the fitting half, `q_alpha`, `T_calib` in the order of the calibration ids |
| `Probe` | `twin.probes` | `c` (3 n_basis,) unit direction, `actions` (H, 10) the probe ã, `role` (`"effect"` or `"none"`), `twin_effect` (K,) τ_S |
| `ProbePlan` | `twin.probes` | `probes` (0, 1 or 2 `Probe`s), `reason` (`NoProbeReason` or None), `rejected` ((candidate index, reasons), ...), `n_candidates`, `demo_range_checked`; property `probed` |
| `NoProbeReason` | `twin.probes` | enum: `ACTION_INVALID`, `ACTION_INFEASIBLE`, `ACTION_OUTSIDE_DEMO_RANGE`, `NO_ADMISSIBLE_PROBE` (logged, Step 6.2) |
| `DemoData` | `twin.demo_data` | `root`, `info`, `episodes` (meta table), per row: `index`, `episode_index`, `frame_index`, `timestamp`, `state` (N, 7), `action` (N, 7), `done`; from the joint backup: `joint_state`, `joint_action` (N, 7), `joint_rows_match`, `info_joints` |
| `LayoutReport` | `twin.demo_data` | `ok`, `errors`, `warnings`, `facts` (dict) |
| `BranchReport` | `twin.demo_data` | `rows` (N,) bool, `episodes`, `euclidean` (N,), `geodesic` (N,) |
| `PolicyWindows` | `twin.demo_check` | `episode`, `starts` (W,), `rows` (W, 33) local frames, `actions` (W, 32, 10) float32 |
| `RoundTrip` | `twin.demo_check` | `windows`, `pos_err`, `rot_err`, `grip_err`, `valid` (W, 32 each), `eef` (`EEFTargets`) |
| `ConditioningBranches` | `twin.demo_check` | `n_windows`, `first_rotvec` (W, 3), `target_norm_max`, `jump` (W,), `windows_with_jump`, `above_pi_recorded`, `flipped_vs_recorded` |
| `Tracking` | `twin.demo_check` | `starts` (K,), `frames`, `frame_in_chunk`, `q_twin`, `q_cmd` (64 K, 6), `pos_err`, `rot_err`, `joint_err`, `converged`, `speed_violation`, `branch_switch` (64 K,), `feasible` (K,), `action_warnings` |
| `LagFit`, `LagErrors` | `twin.demo_check` | `lag`, `curve` (max_lag + 1,), `episodes`; `episode`, `frame`, `pos`, `joint` per pair |
| `Split` | `twin.demo_check` | `fit`, `calibration`, `eval_episodes`, `seed`, `rule`; `half_of(e)` |
| `TcpPath` | `twin.lid_descent` | `episode`, `frames` (N,), `p` (N, 3) m, `tool_z` (N, 3) |
| `DescentSegment` | `twin.lid_descent` | `found`, `reason`, `start`, `end`, `plateau_end`, `lowest` (path indices), `start_frame`, `end_frame`, `p_start`, `p_end`, `z_closed`, `z_lowest`, `tool_lowest_z`, `drop`, `duration_s`, `tilt_deg`, `straightness_rms`, `horizontal_shift`, `horizontal_dir` |
| `EpisodeDescent`, `CriterionCheck`, `LidReport` | `twin.lid_descent` | one episode (segment, closed-lid gaps per variant, camera onset and signal); one criterion; all episodes, `groups` (group → quantity → n, mean, std, median, min, max; the yaw circular, plus R), `gap_sensitivity`, `criteria`, `to_json()` |
| `EpisodeResult`, `ThresholdCheck`, `DemoCheckReport` | `twin.demo_check` | one row per episode; one threshold against one group; `lag`, `episodes`, `distributions` (group → metric → n, median, p95, max), `checks`, `passed`, `conditioning`; `to_json()` |
| `MaskSet` | `twin.masks` | `image_id` (`"laptop/ep004/d405_0_rgb/f0"`), `camera` (physical name), `height`, `width` (480, 640), `masks` (part → `bool[480, 640]`), `scores` (part → [0, 1]; 1.0 rendered), `source` (`"sam3"` or `"render"`), `flags` (e.g. `count_mismatch:cup`, `empty:robot`); the one format of SAM 3's masks (WP 4.3) and the rendered ones (`TwinRenderer.render_masks`, WP 3.1) |
| `Instance`, `Sam3Output` | `twin.sam3_masks` | one SAM 3 instance: `prompt`, `score`, `mask` `bool[H, W]`, `box` (x0, y0, x1, y1); a run: `instances[image_id][prompt]` (every instance above the floor) and `run` (environment, precision, times, peak GPU memory) |
| `TrustStats` | `rlinf_modified.algorithms.trust` | `weight_below_one_share`, `weight_mean`, `std_ratio` [T, groups], `adv_abs_max` |

## Configuration records

Frozen dataclasses with a module-level default instance.

| Type | Defined in | Default | Holds |
|---|---|---|---|
| `AdapterConfig` | `twin.actions` | `PRODUCTION_ADAPTER` | gains, translation frame and sign, rotation mode, 15/30 Hz, resampling, Ctrl-World chunk, gripper clip |
| `ActionCheckConfig` | `twin.actions` | `DEFAULT_CHECK` | step-size limits, rot6d tolerances, degeneracy thresholds, gripper range |
| `IKConfig` | `twin.ik` | `DEFAULT_IK` | tolerances, iteration limit, damping schedule, maximum step, joint limits |
| `SceneConfig` | `twin.scene` | `load_scene_config()` | `configs/twin_laptop_scene.json`: every number with value, unit, source, open item |
| `LaptopGeometry` | `twin.scene` | `.from_config(cfg)` | T430 dimensions (PSREF), hinge and battery (placeholders), θ₀, θ_hold,min, placement, table |
| `PhysicsParams` | `twin.scene` | `.from_config(cfg, geometry)` | one ψ: hinge friction (1.5 × the hold requirement), damping, lid and base mass, lid COM, μ finger-lid, μ base-table, θ_snap (0: the lid never falls shut; O33) |
| `NumericalSettings` | `twin.scene` | `.from_config(cfg)` | 30 Hz × 16 substeps, integrator, cone, noslip, contact solref/solimp, armatures, servo gains, settle |
| `GripperModel` | `twin.scene` | `.from_config(cfg)` | `fixed_closed`, closed position and band, tip offset, yaw about the tool axis |
| `ControllerParams` | `twin.controller` | `load_controller_params()` | one controller model: M0/M1/M2, delay d (frames), gain K per joint; from `configs/twin_controller.json` (chosen: M1, d = 2, K = 0.2217) |
| `Column`, `Rule`, `PartAPlan` | `twin.sensitivity` | `all_columns(cfg)`, `RULE`, `default_plan(cfg)` | one varied quantity (default, range, distribution); the classification rule (1°, 2 mm, 0.95, 8 of 10); everything Part A runs |
| `RefereeDefaults` | `twin.conformal` | `DEFAULTS` | s0 = 2, α = 0.1 |
| `ExpectedLayout` | `twin.demo_data` | `LAPTOP_LAYOUT` | the laptop dataset's layout as found on 30 Nov, with tolerances |
| `Thresholds` | `twin.demo_check` | `THRESHOLDS` | round-trip and tracking pass thresholds, fixed before the real run (1 Dec) |
| `SegmentRule` | `twin.lid_descent` | `DEFAULT_RULE` | how the descent is found: smoothing, velocity window, 15 mm/s, 45°, 2 mm closed band, 50 mm drop |
| `LidAssumptions` | `twin.lid_descent` | `DEFAULT_ASSUMPTIONS` | closed-lid check: T430 thickness, table height in B, TCP-to-fingertip offset |
| `OnsetRule` | `twin.lid_descent` | `DEFAULT_ONSET` | side-camera onset: reference lead, baseline, factor, floor, sustain |
| `Criteria` | `twin.lid_descent` | `CRITERIA` | the descent found in ≥ 35 of 40 episodes (fixed before the first real run) |

`CameraIntrinsics` (fx, fy, cx, cy, width, height; `K`, `resized`) and `Camera` (name,
intrinsics, and either `T_WC` for a fixed camera or `body` and `T_EC` for the wrist camera) in
`twin.cameras` describe one camera. `load_cameras()` reads them from `configs/twin_cameras.json`,
where every number is a placeholder (O28); real values come from the lab or WP 3.3.
