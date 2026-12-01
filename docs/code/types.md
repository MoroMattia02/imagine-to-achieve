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
| `SceneState` | `twin.scene` | `laptop_xy` (2,), `laptop_yaw`, `lid_angle` (0 = closed), `q` (6,), `gripper` |
| `ChunkRollout` | `twin.scene` | `states` (list), `lid_angle`, `contact_finger_lid`, `max_penetration` (64 values each) |
| `ChunkResult` | `twin.session` | `joints`, `rollout`, `renders` (dict per camera) |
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
| `EpisodeResult`, `ThresholdCheck`, `DemoCheckReport` | `twin.demo_check` | one row per episode; one threshold against one group; `lag`, `episodes`, `distributions` (group → metric → n, median, p95, max), `checks`, `passed`, `conditioning`; `to_json()` |
| `TrustStats` | `rlinf_modified.algorithms.trust` | `weight_below_one_share`, `weight_mean`, `std_ratio` [T, groups], `adv_abs_max` |

## Configuration records

Frozen dataclasses with a module-level default instance.

| Type | Defined in | Default | Holds |
|---|---|---|---|
| `AdapterConfig` | `twin.actions` | `PRODUCTION_ADAPTER` | gains, translation frame and sign, rotation mode, 15/30 Hz, resampling, Ctrl-World chunk, gripper clip |
| `ActionCheckConfig` | `twin.actions` | `DEFAULT_CHECK` | step-size limits, rot6d tolerances, degeneracy thresholds, gripper range |
| `IKConfig` | `twin.ik` | `DEFAULT_IK` | tolerances, iteration limit, damping schedule, maximum step, joint limits |
| `LaptopGeometry` | `twin.scene` | `DEFAULT_GEOMETRY` | base and lid sizes, hinge offset, maximum lid angle (placeholders) |
| `PhysicsParams` | `twin.scene` | `DEFAULT_PARAMS` | one ψ: hinge friction, damping, armature, masses, friction coefficients, contact softness, controller lag |
| `RefereeDefaults` | `twin.conformal` | `DEFAULTS` | s0 = 2, α = 0.1 |
| `ExpectedLayout` | `twin.demo_data` | `LAPTOP_LAYOUT` | the laptop dataset's layout as found on 30 Nov, with tolerances |
| `Thresholds` | `twin.demo_check` | `THRESHOLDS` | round-trip and tracking pass thresholds, fixed before the real run (1 Dec) |

`CameraIntrinsics` (fx, fy, cx, cy, width, height; `K`, `resized`) and `Camera` (name,
intrinsics, `T_WC`, `attached_to_eef`) in `twin.cameras` describe one camera; real values come
from the lab or WP 3.3.
