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

`src/twin/scene.py` · implemented (WP 2.3, `fixed_closed` only) · [API](reference/twin.scene.md)

The physical scene of T3 (spec: `docs/thesis/wp23_scene_spec.md`): table, ThinkPad T430 (base on
a free joint, battery capsule raising the rear, lid on a hinge with dry friction), the UR5 from
`twin.robot` with gravity compensation and a near-ideal servo, and the 2F-85 baked closed
(`twin.gripper`). Every number comes from `configs/twin_laptop_scene.json` (value, unit, source,
open item) or a generated asset. MuJoCo; noslip (10 iterations, tolerance 0) removes the
dry-friction creep.

| Name | What it does |
|---|---|
| `load_scene_config(path)` → `SceneConfig` | reads the config, checks every leaf's provenance (`ALLOWED_SOURCES`), `value(key)` in SI units |
| `LaptopGeometry`, `PhysicsParams`, `NumericalSettings`, `GripperModel` (`.from_config`) | geometry and placement; one ψ; simulator settings; the gripper (`commanded_open`, `opening` raises for `parallel`, O27) |
| `hold_requirement(geometry, m, c)`, `hold_ok(geometry, params)` | max of m g l_c \|cos(θ − β)\| over [θ_hold,min, θ₀]; the analytic hold test (conservative vs MuJoCo) |
| `placement_fraction(geometry)`, `hinge_xy_from_tcp(tcp_xy, yaw, geometry)` | f = cos θ₀ + s/L; the hinge middle from a closed-lid TCP point at f L on the lid's centre line |
| `laptop_base_pose(...)`, `lid_point(...)` | frame L in B (tilted by β); a lid point in B at a lid angle |
| `LaptopScene(config, params)`: `mjcf_xml`, `reset`, `step_chunk`, `get_state` | the scene; `step_chunk` is a first-order hold over 16 substeps and returns a `ChunkRollout` |
| `LaptopScene.table_collision(q_path)`, `touches_lid(q)` | kinematics and collision distance only: gripper or wrist geoms in the table (A_feas, Step 6.2); gripper in the lid |
| `ParamPrior(config).sample(rng)` | p(ψ) of spec §4 with the analytic hold test as rejection, `rejection_rate` |
| `scripted_close(config)` → `ScriptedClose` | the operator-like close: one line through the lid's top edge at θ₀ and the closed-lid point, min-jerk, IK |
| `replay_measured_joints(config, data, e, until, forward_yaw)` → `DemoReplay` | a demo replayed with its measured joints, the laptop placed from its own WP 6.3 descent |

### `twin.gripper`

`src/twin/gripper.py` · implemented (WP 2.3) · [API](reference/twin.gripper.md)

MuJoCo Menagerie's Robotiq 2F-85 (copied unchanged to `src/twin/assets/robotiq_2f85/`, commit in
the config) baked closed: simulated to rest at the closed position, every geom pose read relative
to `base_mount`, written as one rigid body (visual meshes, the four pad boxes, a body box, the
combined inertia, the sites `gripper_mount_face` and `gripper_fingertip`).

| Name | What it does |
|---|---|
| `closed_ctrl()` | the closed position from the config (229/255) |
| `menagerie_rest_geoms(ctrl)` | every Menagerie geom at rest: name → (pos, quat) in base_mount (A8 reference) |
| `bake_closed_gripper(ctrl)` → `BakedGripper` | the bake: geoms, pad gap, driver angle, inertia, mount face and fingertip |
| `baked_gripper_xml(baked)`, `read_baked_geoms(path)` | the generated asset `src/twin/assets/robotiq_2f85_closed.xml`, and its geoms back |
| `mesh_assets()` | the Menagerie meshes as bytes for `MjModel.from_xml_string(..., assets=)` |

### `twin.cameras`

`src/twin/cameras.py` · skeleton · [API](reference/twin.cameras.md)

Camera parameters. `PHYSICAL_CAMERAS` (`d405_0_rgb`, `d405_1_rgb`, `d435_rgb`; main, side,
wrist), `DATASET_IMAGE_SIZE` (480, 640), `LOOP_IMAGE_SIZE` (192, 320); `CameraIntrinsics` with
`K` and `resized(h, w)`; `Camera` (name, intrinsics, pose, wrist flag); `project(K, T_WC, p_W)`
(pinhole projection, implemented). Building MJCF cameras from these is WP 3.1.

### `twin.render`

`src/twin/render.py` · render implemented, masks skeleton · [API](reference/twin.render.md)

Images of the twin. `TwinRenderer(model, height=192, width=320)` keeps one `mujoco.Renderer`
(the OpenGL context is expensive, so it is reused). `render(data, camera)` checks that the camera
exists (`mj_name2id`, else `KeyError`), then calls `update_scene` and `render`, and returns a new
`uint8` array (H, W, 3). It never calls `mj_forward` and never changes `data`: the caller keeps
the state up to date. `render_masks` is T4 (WP 3.1). Usable as a context manager
(`with TwinRenderer(...) as r:`).

### `twin.init_fit`

`src/twin/init_fit.py` · skeleton · [API](reference/twin.init_fit.md)

The per-episode scene fit of Step 2. `EpisodeFit` (episode id, best and near-optimal
`SceneState`s, IoU per view, q0); `SCENE_CACHE_DIR` = `scene_cache/`; `fit_episode` and
`load_cached_fit` raise `NotImplementedError` (WP 3.2).

### `twin.session`

`src/twin/session.py` · kinematics implemented, physics skeleton · [API](reference/twin.session.md)

The twin of one environment through an episode. `TwinSession(actions_to_joints, scene=None)` with
`reset(eef_state, q0, scene_state=None)`, `step_chunk(actions)` → `ChunkResult` (joints, rollout,
renders) and `reachability_summary()`. It carries two pieces of state between chunks: the
open-loop EEF state (`next_state`, as Ctrl-World does) and the last joint vector (the IK seed for
the next chunk).

## Referee maths (Phase 1)

Pure functions on arrays: they import nothing from the scene and run no model. Their inputs are
scores and features that later WPs produce (the twin's τ_S with WP 2.3, Ctrl-World's re-runs
with WP 4.1, the features with WP 4.2); nothing calls them yet (WP 5.1).

### `twin.compare`

`src/twin/compare.py` · implemented (WP 1.3) · [API](reference/twin.compare.md)

Comparison of a rendered and a generated video through change features: Step 4 (eqs. (11)-(12),
P4) and Step 7.2 (eq. (16)). numpy; it does not know the encoder (V-JEPA 2 comes in WP 4.2).

| Name | What it does |
|---|---|
| `change_features(phi, phi_ref)` | eq. (11) for one camera: c [Tw, d] = φ − φ_ref; both inputs must be unit-normalised (`UNIT_NORM_TOL` = 1e-5) |
| `average_views(per_view)` | mean over cameras, keyed by `PHYSICAL_CAMERAS` names (role names are rejected), summed in a fixed order |
| `d_tilde(c_x, c_y, window_index)` | eq. (12): mean over the chunk's windows T_k of ‖c_x − c_y‖; a pseudometric, at most 4 (P4) |
| `grounded_scores(c_w, c_s, window_index)` → (S, κ) | eq. (16): S = min over the twin samples θ of D̃(c_w, c_s[θ]); κ = max D̃ between twin samples (0 for one sample) |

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
| `FfmpegVideo` | `VideoTools` with the system ffprobe/ffmpeg: frames selected by decode index (`select=eq(n,N)`), libdav1d; `iter_gray(path, box)` streams every frame of a file in decode order as a gray crop (one ffmpeg process, nothing held but the current frame; WP 6.3); `decoder=None` lets ffmpeg choose (tests) |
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

## Scripts

| Script | What it does |
|---|---|
| `scripts/make_twin_ur5_mjcf.py` | writes `ur5_mjcf_xml()` to `src/twin/assets/ur5.xml` with `\n` line endings (same bytes on Windows and Linux) |
| `scripts/make_twin_fk_reference.py` | 1000 random joint vectors through the repo's `ur5_joint_actions_to_eef_states` in float64 → `tests/fixtures/twin_fk_reference_ur5.json`, with source hash and commit |
| `scripts/twin_view.py` | viewer: `--model ur5`, `--replay q.json/.npz`, `--demo-chunk [--chunks N]`, `--loop` |
| `scripts/make_code_deps.py` | the generated block of [deps.md](deps.md); `--check` fails if it is stale |
| `scripts/inspect_laptop_data.py` | data onboarding (30 Nov): prints the facts of `docs/thesis/data_inventory.md`; `--frames` extracts first frames and previews (read-only) |
| `scripts/check_laptop_demos.py` | WP 6.1 on the real data: `check_layout` with ffmpeg, `run_demo_check`, `outputs/wp61/` (report, CSV, four plots); `--write-split` stored the split once |
| `scripts/laptop_geometry_from_demos.py` | WP 6.3 on the real data: `run_lid_geometry` with the side camera streamed once, `outputs/wp63/` (`geometry.json`, CSV, plots); `--no-video`; `--restat` recomputes `geometry.json`'s statistics from the CSV (no detection, refuses if a linear statistic differs) |
| `scripts/make_twin_gripper_mjcf.py` | WP 2.3: bakes Menagerie's 2F-85 closed into `src/twin/assets/robotiq_2f85_closed.xml` (generated, never hand-edited) and prints the pad gap, mount face and fingertip |
| `scripts/twin_scripted_close.py` | WP 2.3: the scripted close (A1 numbers, contact slide, servo under load), R2 (prior rejection rate), R3 (wall time per 32-frame chunk with and without noslip), PNG frames → `outputs/wp23/scripted_close/` |
| `scripts/twin_replay_demos.py` | WP 2.3, R1 (report only): episodes 4, 14, 24 with their measured joints, then a second run with the forward axis at 192°; PNG frames → `outputs/wp23/replay/` |
| `scripts/make_book_figures.py` | four figures of the book's FPO chapter, as PDF, into the folder given (CI: `docs/book/figures`) |
