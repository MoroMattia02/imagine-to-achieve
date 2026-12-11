# Call flows

What happens when the code runs. Boxes are functions; an arrow means "calls"; the second line of
a box gives the data passed, with shapes for one chunk. Dashed boxes are not implemented yet.

## One chunk through the twin

The path every chunk will take in training: what `TwinSession.step_chunk` runs. With a controller
(WP 3.4 + 6.2) the commanded joints pass through the controller model before the scene; with a
scene (T3, WP 2.3) the physics runs on the controller's output. Both are tested through the
session (C6, two chunks in free space); running it with the samples of Θ is T7.

```mermaid
flowchart TD
    ss["TwinSession.step_chunk(actions)<br/>actions (32, 10); stored eef_state (7,) and q (6,)<br/>→ ChunkResult; keeps next_state and q[-1] for the next chunk"]
    ctl["ControllerModel.step(q_cmd)<br/>delay d, first-order lag K; state carried across chunks<br/>→ q_hat (64, 6); without a controller q_hat = q_cmd"]
    a2j["ActionsToJoints.step_chunk(state, actions, q)<br/>→ JointChunk: q (64, 6), gripper (64,), eef, action_check, ik, next_state (7,)"]
    chk["check_actions(actions)<br/>→ ActionReport; raises on hard errors"]
    e2t["actions_to_eef_targets(state, actions)<br/>torch, float32, autocast off<br/>→ EEFTargets: ctrl_states (1, 64, 7), ctrl_condition, next_state"]
    ld["load_eef_pose_adapter()<br/>loads the repo file once (cached)"]
    r1["repo.analytic_ur5_rot6d_delta_actions_to_eef_states<br/>chains the 32 deltas: (32, 7)"]
    r2["repo.state_to_ctrl_world_eef_state<br/>the current state in Ctrl-World's format"]
    clip["gripper clip to [q01, q99]<br/>inline, when the statistics are set"]
    r3["repo.resample_eef_state_sequence_by_fps<br/>15 → 30 Hz: 64 states"]
    st["eef_state_to_T(ctrl_states[0])<br/>T_WE (64, 4, 4), then T_BE = T_WB⁻¹ T_WE"]
    tp["track_path(T_BE, q, dt=1/30)"]
    dls["ik_dls(T_BE[i], q_prev)<br/>64 times, each seeded with the previous solution"]
    inner["fk · pose_error (so3_log) · jacobian (joint_frames) · SVD"]
    br["branch_of(q_i)<br/>flags: converged, at limit, speed, branch switch, σ_min"]
    sc["scene.step_chunk(q_hat, gripper)<br/>only if a scene is attached (T3, WP 2.3: first-order hold, 16 substeps)<br/>→ ChunkRollout (64 frames)"]
    ss --> a2j
    a2j --> chk
    a2j --> e2t
    e2t --> ld
    e2t --> r1
    e2t --> r2
    e2t --> clip
    e2t --> r3
    a2j --> st
    a2j --> tp
    tp --> dls
    dls --> inner
    tp --> br
    ss --> ctl
    ss --> sc
```

`repo.*` are the repo's own functions in `eef_pose_adapter.py`, loaded by path. Two design points
are visible in the call tree:

- **The repo functions are called, not re-implemented.** `actions_to_eef_targets` goes through
  the same three functions as `CtrlWorldEnv._convert_via_analytic_ur5_rot6d` in production, in
  float32, so the twin's 64 targets equal Ctrl-World's conditioning bit for bit.
- **The pieces of state are chained.** The EEF state for the next chunk is the repo's
  `next_state` (open loop, like Ctrl-World); the IK seed for the next chunk is the last solved
  (commanded) joint vector; the controller keeps its last d commands and q_hat. So the commanded
  path is exactly the policy's; if IK cannot follow it, the flags say so; the arm in the scene
  lags it as the real arm does (fitted on the demos: d = 2 frames, K = 0.2217).

## Model generation, rendering and the viewer

**(a) Generate the model.** The robot model is generated and checked; it is never hand-edited.

```mermaid
flowchart LR
    mk["make_twin_ur5_mjcf.main()"] --> gen["robot.ur5_mjcf_xml()"] --> xml[("src/twin/assets/ur5.xml")]
    tst["test: file == generator output"] -.-> xml
```

**(b) Load and render.** The renderer reads `data` and never changes it.

```mermaid
flowchart LR
    load["robot.load_ur5_model()"] --> mod["mujoco.MjModel.from_xml_string"]
    mod --> dat["mujoco.MjData(model)<br/>set qpos, mj_forward"]
    dat --> rr["TwinRenderer(model).render(data, cam)<br/>(192, 320, 3) uint8"]
```

The masks of the initialiser (WP 3.1) come from the laptop scene at 480×640. The id image has a
GL context of its own, without multisampling:

```mermaid
flowchart LR
    cc[("configs/twin_cameras.json<br/>placeholders")] --> lc["load_cameras()"]
    um["ur5_meshes.add_mesh_visuals()"] --> sc["LaptopScene(cfg)<br/>place(state)"]
    lc -->|camera_mjcf| sc
    sc --> gi["TwinRenderer.geom_ids(data, cam)<br/>(480, 640) geom id per pixel"]
    gi --> rm["render_masks(data, cam, parts, robot_links)<br/>MaskSet, source = render"]
```

The fixed cameras are measured by the same comparison turned around (WP 3.3): the robot is known,
the camera is not.

```mermaid
flowchart LR
    fr["candidate_frames, farthest_point_order<br/>slow, spread-out frames"] --> s3["SAM 3 (scripts/sam3_runner.py)<br/>robot and laptop masks"]
    s3 --> rr["reject_reason, build_sets<br/>fit set, held-out set"]
    rr --> fc["fit_camera(camera, links, q, masks, init)<br/>Nelder-Mead on 1 - mean IoU"]
    sr["SilhouetteRenderer(camera, links, q)<br/>ious(params, masks)"] --> fc
    fc --> cf["CameraFit: params, loss, IoU per frame"]
```

**(c) The viewer** plays a joint path, from a file or from synthetic chunks run through the twin
(the call tree above).

```mermaid
flowchart LR
    vm["twin_view.main()"] --> lt["load_trajectory(path)<br/>--replay"]
    vm --> dc["demo_chunk_trajectory(n)<br/>--demo-chunk: TwinSession"]
    lt --> pl["play(q, fps, loop)<br/>load_ur5_model, launch_passive<br/>per frame: qpos = q[i], mj_forward, sync"]
    dc --> pl
```

**(d) The laptop scene's replays.** Built once from a demo; the videos and the viewer set the same
stored states.

```mermaid
flowchart LR
    br["replay.build_replay(data, episode, drive)<br/>lab PC: simulates once"] --> sr["SceneReplay<br/>qpos per frame"]
    sr --> sv["save_replay: ep004_replay.npz"] --> ld["load_replay<br/>refuses other configs or MuJoCo"]
    sr --> mv["twin_make_videos.write_videos<br/>show_frame, TwinRenderer, ffmpeg"]
    ld --> ps["twin_view.play_scene<br/>show_frame, passive viewer"]
```

!!! note "Passive viewer"
    `mujoco.viewer.launch_passive(model, data)` opens a window that *shows* `data` but does not
    step the simulation itself. The script sets `qpos` to the next frame of the path, calls
    `mj_forward` (pose update, no physics), and `viewer.sync()` redraws. It is a kinematic replay,
    which is what is needed to check IK paths.

## Trust-weighted advantages

In production the plugin will call `trust_weighted_suffix_advantages` directly, with the
cross-rank group ids (WP 5.1).

```mermaid
flowchart TD
    g["grpo_action_suffix_advantages(..., weights, std_source)<br/>advantages.py; with weights=None the original lines run unchanged"]
    t["trust_weighted_suffix_advantages(r, w, dones, mask, group_index, ...)<br/>→ advantages (float32) × loss mask, and TrustStats"]
    cw["_check_weights → group_members(group_index)<br/>members [groups, G]"]
    im["_impute(r, w, members)<br/>eq. (20): r̂ = w r + (1 − w) m_k, m_k = Σ w r / Σ w"]
    s1["suffix_returns(r̂, dones, γ)<br/>R̂ [T, N]"]
    s2["suffix_returns(r, dones, γ)<br/>R [T, N], for option B and the statistics"]
    no["_normalise(R̂, R, members, std_source, ε)<br/>(R̂ − mean) / (s + ε), s from R̂ (A) or R (B)"]
    g -->|weights given| t
    t --> cw
    t --> im
    t --> s1
    t --> s2
    t --> no
```

Two implementation details explain the tests. `group_members` gathers each group into a
[T, groups, G] layout that is exactly the reshape the old function used, which is what makes the
w ≡ 1 result *bit*-identical, not just close. And all members enter the mean and std whatever
their loss mask, as in both existing functions; the mask only multiplies the output.

## The referee maths: how the Phase 1 outputs feed each other

The functions of `compare.py`, `verdict.py`, `conformal.py` and `probes.py` are tested one by
one; nothing calls them in sequence yet (the plugin will, WP 5.1; an end-to-end test is gap G1
in `open_items_and_deviations.md`). This is the intended data flow per candidate i, not a call
tree.

```mermaid
flowchart TD
    phi["per-view window features φ_t, φ_ref<br/>features.py, WP 4.2"]:::planned
    cf["compare.change_features (per view)<br/>→ compare.average_views"]
    gs["compare.grounded_scores<br/>→ S_k, κ_k for chunk k"]
    demo["calibration demonstrations (Step 5)"]:::planned
    cal["conformal.split_fit_calibration → conformal.calibrate<br/>→ m_k (fitting half), q_α (calibration half)"]
    ks["conformal.divergence_chunk (calls abstains)<br/>→ k* or None"]
    g["conformal.grounded_weights<br/>→ g_k"]
    pp["probes.propose_probes → ProbePlan<br/>probes ã (effect, none) and probes.null_action"]
    probes["chunk-0 probe scores: τ_S of the twin (WP 2.3)<br/>and Q_W of Ctrl-World re-runs (WP 4.1)"]:::planned
    vd["verdict.twin_decision · common_seed_effect · pooled_sigma<br/>· significance · verdict · combine_probes"]
    sw["probes.candidate_s_w<br/>one s_W per candidate (O8)"]
    pw["verdict.probe_weight<br/>→ p_0"]
    w["conformal.combined_weights<br/>→ w_k = p_k g_k"]
    adv["trust.trust_weighted_suffix_advantages"]
    phi --> cf --> gs --> ks
    demo --> cal --> ks
    ks --> g --> w
    pp --> probes --> vd --> sw --> pw --> w
    w --> adv
    classDef planned stroke-dasharray: 5 5
```

## Chunk-0 probes for one candidate (WP 2.2)

`propose_probes` decides whether a candidate gets probes and which ones (Step 6.2). It converts
each probe once through the kinematics, so the twin's effect function is only called on probes
that can be executed and stay in the demonstrations' range.

```mermaid
flowchart TD
    pp["propose_probes(a, eef_state0, q0, a2j, eps_m, twin_probe_effect, ...)<br/>a (32, 10) → ProbePlan"]
    adm["admissibility(a): A_feas, then A_demo<br/>else ACTION_INVALID / ACTION_INFEASIBLE / ACTION_OUTSIDE_DEMO_RANGE"]
    fe["_feasibility: check_actions, ActionsToJoints.step_chunk<br/>IK flags → unreachable, joint_limit, joint_speed, branch_switch"]
    dr["in_demo_range(ã, stats, ctrl_states)<br/>action box q01/q99, Ctrl-World state box state_01/state_99"]
    mk["make_probe(a, eef_state0, B, c, eps_m)<br/>for each candidate c (default axis_directions: 18)"]
    pd["probe_displacement(B, c, eps_m)<br/>δ (32, 3) in W, peak ε"]
    tf["_translation_frames: M_i (32, 3, 3)<br/>repo _axis_angle_to_matrix, _rot6d_to_matrix (torch)"]
    rej["probes that fail A_feas ∩ A_demo → rejected<br/>none left → NO_ADMISSIBLE_PROBE"]
    tw["twin_probe_effect(a, ã) on the admissible probes<br/>τ_S over the twin samples (WP 2.3)"]:::planned
    sel["_select: effect = max sign-consistent min |τ_S|<br/>none = min max |τ_S| (Definition 1)"]
    pp --> adm --> fe
    adm --> dr
    pp --> mk --> pd
    mk --> tf
    pp --> rej
    pp --> tw --> sel
    classDef planned stroke-dasharray: 5 5
```

The null action (`null_action`) is separate: one per group, zero deltas, identity rot6d and the
current gripper, so it converts to a constant EEF state. The twin needs no simulation for it:
by P8 its state does not change when the robot does not move.

## The demo check on recorded data (WP 6.1)

`scripts/check_laptop_demos.py` runs the checker, then `run_demo_check` on every episode of the
stored split. The policy's 10-D actions come from the policy dataset's own methods, so the round
trip tests the conversion the policy, Ctrl-World and the twin share.

```mermaid
flowchart TD
    ld["demo_data.load_demo_data(root)<br/>EEF file + joint backup → DemoData"]
    ck["demo_data.check_layout(data, video=FfmpegVideo())<br/>→ LayoutReport"]
    sp["demo_check.load_split(configs/close_twin_split.json)<br/>20/20, 4 eval episodes per half"]
    lag["fit_lag(fitting half) → LagFit<br/>commanded vs measured joints"]
    pw["policy_windows(data, e)<br/>repo_import.load_policy_window_methods():<br/>_build_index, _select_observation_rows,<br/>_build_relative_eef_action → (W, 32, 10)"]
    rt["round_trip: actions.actions_to_eef_targets<br/>vs recorded waypoints (geodesic)"]
    cb["conditioning_branches<br/>rotation vectors Ctrl-World receives"]
    tr["track_episode: chunks at 0, 64, ...<br/>actions.ActionsToJoints (W = B) vs commanded joints"]
    le["lag_errors at the fitted lag<br/>commanded vs measured, twin vs measured"]
    rep["DemoCheckReport<br/>per episode, distributions per half, Thresholds"]
    ld --> ck
    ld --> sp --> lag
    sp --> pw --> rt --> cb
    pw --> tr
    lag --> le
    rt --> rep
    cb --> rep
    tr --> rep
    le --> rep
```

## Laptop placement from the descent (WP 6.3)

`scripts/laptop_geometry_from_demos.py` runs `run_lid_geometry` on every episode. The path gives
the descent and the closed-lid height; the side camera (report only) is read in one pass.

```mermaid
flowchart TD
    ld["demo_data.load_demo_data(root)<br/>joint backup → measured joints"]
    tp["tcp_path(data, e)<br/>robot.fk, home rows out"]
    dd["detect_descent(frames, p, tool_z)<br/>→ DescentSegment"]
    gap["closed_lid_gap(z_lowest, tool z, a)<br/>for each gap_variants(a)"]
    cam["FfmpegVideo.iter_gray(d405_1, LID_BOX)<br/>→ region_change → lid_onset"]
    rep["LidReport<br/>per episode, statistics per half, criterion"]
    ld --> tp --> dd --> gap --> rep
    dd --> cam --> rep
```

## Identifiability and the controller fit (WP 3.4 + 6.2)

Two scripts, both CPU only. Part A (`scripts/twin_sensitivity.py`) runs every scene simulation
through `run_many`, which keeps the order, so a process pool gives the same arrays as a serial run:

```mermaid
flowchart TD
    plan["default_plan(cfg)<br/>12 columns, S1-S4, 10 snap-prior draws (seed 20261204)"]
    scen["build_scenarios(cfg)<br/>scripted_close at 45, 35, 55 deg; S4 = S1 to 10 deg + lift + hold"]
    sim["SceneSimulator(cfg, scenarios)(name, values)<br/>LaptopScene(params, geometry).reset, step_chunk → Outputs"]
    gs["global_sweep(columns, S1-S4, sim)<br/>5 points per column → max Δθ, base displacement"]
    loc["local_sensitivity(psi columns, S1-S4, sim, [default, draws])<br/>×1.1, /1.1 → S_tj, norms, cosines, condition"]
    cls["classify(sweep, local)<br/>visible in demos / off-demo only / invisible; confounded pairs"]
    rec["recover(visible psi, S1-S3, sim, targets)<br/>500 random draws, pattern-search refine"]
    plan --> scen --> sim
    sim --> gs --> cls
    sim --> loc --> cls
    cls --> rec
```

Part B (`scripts/fit_twin_controller.py`) works on the joint backup of the demos:
`episode_joints(data, split.fit)` → `fit_controller(episodes, model)` for M0, M1, M2 (for each
d in 0..10: a grid over K, then golden-section search; `_sse` runs the model over all episodes at
once) → `tcp_errors` on the calibration half → `select_model` → `configs/twin_controller.json`.
R4 runs `demo_check.track_episode` (the production conversion and IK) and then the chosen
`ControllerModel` chunk by chunk; R5 compares the residual in the WP 6.3 descent segment
(`lid_descent.detect_descent`) with the free frames, and replays episodes 4, 14, 24 in the scene
(`replay_measured_joints`) for the twin's yield.

## SAM 3 masks of the first frames (WP 4.3)

Two environments and one subprocess. The main environment never imports SAM 3 or torch for this;
the runner imports nothing from the repo:

```mermaid
flowchart TD
    cfg["load_prompt_config()<br/>configs/sam3_prompts.json (frozen 4 Dec)"]
    imgs["first_frame_images(root, cfg)<br/>1,434 first frames, dev set left out"]
    run["run_sam3(images, prompts)<br/>job.json; HF_HOME, HF_HUB_OFFLINE=1"]
    runner["scripts/sam3_runner.py (SAM 3 environment)<br/>bf16 autocast; every instance > 0.05 → .npz + result.json"]
    read["read_sam3_output(out)<br/>Instance(prompt, score, mask, box)"]
    sel["to_maskset(id, instances, parts)<br/>select_instances / merge_instances; flags"]
    save["save_masksets(sets, folder)<br/>.npz per image + index.json"]
    cov["coverage_table(sets, cfg)<br/>S5, R1 (refuses dev frames)"]
    fit["WP 3.2: part_ious(sam3, rendered)<br/>(rendered MaskSet: TwinRenderer.render_masks)"]
    cfg --> imgs --> run --> runner --> read --> sel --> save
    sel --> cov
    save -.-> fit
```

`scripts/sam3_masks_run.py` drives it on the real frames (`env`, `s4`, `full`, `overlays`,
`figure`, `video`). The silhouette distance (`compare.silhouette_change_distance`) works on
sequences of `MaskSet`s or plain part → mask mappings, with no SAM 3 involved.

## The FK reference fixture

`make_twin_fk_reference.main()` calls `load_eef_pose_adapter()` and the repo's
`ur5_joint_actions_to_eef_states` in float64 on 1000 random joint vectors (seed 0), and writes the
inputs and outputs with metadata (source hash, commit) to
`tests/fixtures/twin_fk_reference_ur5.json`. `test_twin_fk.py` compares `robot.fk` with it; a
staleness test regenerates the table when torch is available and fails if the repo function
changed.

## Integration with the training code (planned, WP 5.1)

The vendored runtime in `third_party/` is not edited. The twin will follow the repo's plugin
pattern, `stage15_plugin/`: a `sitecustomize.py` that Python imports at start-up when its folder
is on `PYTHONPATH` (`stage15_plugin/launch_ray_node.sh`, line 89, prepends it on every Ray node).
It does nothing unless an environment variable is set; then it replaces selected runtime
functions (monkeypatching) and fails loudly if that does not work. For the twin:
`twin_plugin/sitecustomize.py`, gated by `RLINF_TWIN_MODE` ∈ {`off`, `log`, `weight`}, and
`RLINF_TWIN_ARM` selecting the training arm (T, T0, TG, S).

```mermaid
sequenceDiagram
    participant P as Policy (Cosmos)
    participant E as Env (CtrlWorldEnv)
    participant T as Twin plugin + TwinSession
    participant W as Env worker
    participant A as Actor (FSDP)
    E->>T: 1. reset (l. 2050), episode ids
    Note over T: load scene_cache, build Θ
    P->>E: 2. actions (B, 32, 10)
    E->>T: 3. wrapped chunk_step (l. 3155), after Ctrl-World
    Note over T: T2 once, then physics and render for every ϑ
    T->>E: 4. chunk-0 probes: get_state, re-run, load_state
    E->>W: 5. infos: ctrl_world_video_chunk* (env worker l. 1263-1272)
    T->>W: 6. features, verdicts, weights w_ik
    Note over W: attach trust_weight next to the rewards (l. 1404)
    W->>A: 7. rollout batch: rewards and weights
    Note over A: all-gather scalars (l. 1850, 1895-1896), trust-weighted advantages replace the call at l. 1917, then FPO
```

Line numbers are those of the current commit (`third_party/` is unchanged since `f4f669e`;
re-checked 26 Nov 2026). Files: env = `third_party/rlinf_runtime/rlinf/envs/world_model/world_model_ctrl_world_env.py`,
env worker = `.../rlinf/workers/env/env_worker.py`, actor = `.../rlinf/workers/actor/fsdp_actor_worker.py`.

1. **Reset** (`CtrlWorldEnv.reset`, line 2050) knows which episode each environment starts from
   (`episode_indices`). The plugin wraps it to reset the matching `TwinSession` from the cache.
2. **Every chunk** (`CtrlWorldEnv.chunk_step`, line 3155) receives the policy's actions
   `[B, chunk, action_dim]` and runs Ctrl-World through `_infer_next_chunk_frames` (line 2747).
   The wrapper calls the original, then steps the twins with the same actions. The subclass
   `CosmosSelfFeedbackCtrlWorldEnv` (line 3589) calls `super().chunk_step` in its own `chunk_step`
   (lines 3696 and 3702), so wrapping the base method covers it (read, not run: check).
3. **Probes at chunk 0** need Ctrl-World to predict again from the same state with another action
   and chosen seeds: `get_state()` (line 3444) serialises the env, including the noise generator
   state; `load_state()` (line 3508) restores it. Whether this restore is exact is assumption M4,
   tested first (WP 4.1).
4. **Ctrl-World's video** leaves the env in `infos` under `ctrl_world_video_chunk`, `_wrist`,
   `_extra` (read in `env_worker.py`, lines 1263-1272; these three keys at 1267-1269). This is
   where the comparison gets V^W.
5. **Weights** travel with the rewards. The actor gathers only *scalar* per-step records across
   ranks (`_compute_cross_rank_grpo_advantages`, line 1716; `all_gather` at lines 1850 and
   1895-1896), because a group of 16 is spread over 4 ranks. The weight becomes one more scalar
   column of that gather, and the trust-weighted function (WP 1.2) replaces the call to
   `validate_and_compute_group_suffix_advantages` (`rlinf/algorithms/cross_rank_grpo.py`,
   line 801; called at line 1917).

**First mode: log only.** In `log` mode the plugin computes everything and logs verdicts, scores,
spreads and weights, but forces w ≡ 1. Its acceptance test is that the advantages are
bit-identical to the baseline. This is also arm A of the proposal (E1, E2): the audit runs on the
original method.
