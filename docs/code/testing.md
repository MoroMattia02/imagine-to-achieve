# Testing

Tests are flat `tests/test_*.py` files; pytest's configuration is in `pyproject.toml` (`src` is on
the path, `-ra` lists skips). Every WP writes its tests first and records a sensitivity check in
`docs/thesis/progress.md`: deliberate breaks of the code, each of which a test must catch.

```bash
python -m pytest tests/test_twin_*.py -q                    # twin subset
PYTHONPATH=third_party/rlinf_runtime \
  python -m pytest tests/test_trust_weighting.py tests/test_algorithms_contracts_rewards.py -q
python -m pytest tests/test_docs.py -q                      # docs drift tests, standard library only
python -m pytest tests/ -q                                  # everything (see the notes below)
```

- **`test_algorithms_contracts_rewards.py` imports the vendored runtime** (`rlinf.rewards`), so it
  needs `third_party/rlinf_runtime` on `PYTHONPATH`; without it, it fails at collection.
- **On Linux, `tests/conftest.py` sets `MUJOCO_GL=egl`** before MuJoCo is imported (an explicit
  value wins). The render tests skip, not fail, if no OpenGL context can be created; `-ra` lists
  the reason.
- **Tests that need torch or MuJoCo skip without them** (`pytest.importorskip`), so the numpy-only
  tests run anywhere.
- **The full suite has known local failures** that predate the twin: 13 config tests whose configs
  point at placeholder cluster paths (O14 in `open_items_and_deviations.md`).

## Which test covers what

| Test file | Covers | Main checks | Tests |
|---|---|---|---|
| `test_twin_fk.py` | `robot`, `transforms` | numpy FK = repo FK (fixture); rotation helpers; fixture staleness (with torch) | 11 |
| `test_twin_mujoco_fk.py` | `robot` (MJCF) | MuJoCo `tcp` site = repo FK; asset file = generator output; exact quarter turns | 10 |
| `test_twin_ik.py` | `ik` | Jacobian vs finite differences and `mj_jacSite`; FK(IK); singularities | 14 |
| `test_twin_actions.py` | `actions` | bit-equality with the production conversion; action checks | 12 |
| `test_twin_action_to_joints.py` | `actions`, `ik` | five chained chunks, offset T_WB | 5 |
| `test_twin_skeleton.py` | `cameras`, `session` | projection, kinematics-only session | 2 |
| `test_twin_scene.py` | `scene`, `gripper`, `probes` (table) | WP 2.3 acceptance A1-A10 (spec §7): scripted close (lid ≤ 2°, base ≤ 5 mm / 2°, penetration ≤ 2 mm, no lid motion before contact, first contact ≤ 5 mm from the top edge, lid and base never touch); null action ≤ 1e-6 m (default ψ + 20 draws); determinism in and across processes; 200 prior draws stable; timestep halving; hold test vs simulation (at θ₀ and 15°); servo tracking on measured joints (data, skipped without it); the gripper bake; table collision; commanded opening. Also config provenance, f from the config, the hold requirement, the prior. O46: A8 and the gripper's mesh vertices (1e-6 m) on the compiled scene against Menagerie's; WP 2.3's first asset rejected; the gripper's physics and three replays bitwise as before (digests, lab PC); the tape placeholder is visual only | 35 |
| `test_twin_scene_snap.py` | `scene` (θ_snap, O33) | C1 of WP 3.4 + 6.2: the default ψ gives WP 2.3's rollouts bitwise (sha256 digests recorded from WP 2.3's code, checked on the lab PC's platform) and never applies the torque; θ_snap = 15°: released at 10° closes ≤ 1° within 2 s, released at 20° holds ≤ 1e-6 m; the torque's magnitude; the hold range; the opt-in snap prior (θ_snap drawn last, friction and hold on [θ_snap, θ₀]) | 10 |
| `test_twin_controller.py` | `controller` | C4: synthetic recovery (d exact, K ± 0.05, shared and per joint) on a staircase and on the real commands of the fitting half (data), from a reference written in the test; C5: 192 frames in three 64-frame chunks = at once, bitwise; M0 an exact shift; parameter validation; the selection rule; M0 at 6 frames reproduces WP 6.1's lag errors; the split test (calibration joints NaN, fit unchanged); C7 on the calibration half and the stored config = a fresh fit | 16 |
| `test_twin_session.py` | `session`, `controller`, `scene` | C6: no controller and M0 d = 0 equal the direct path bitwise; with d = 6 the scene's arm lags the commands by exactly 6 frames in free space | 2 |
| `test_twin_sensitivity.py` | `sensitivity` | the columns and ranges; S1–S4 (re-derived paths, S4's stop, lift and hold); S4 runs with snap draws (θ_snap > 10°); the draws are the snap prior; C3 bitwise (serial vs pool); the lid-mass column against the analytic free fall (catches a wrong output); the threshold parameter classified by the global sweep; the confounding rule (default and 8 of 10 draws); the rule's numbers; the recovery on a toy | 11 |
| `test_twin_render.py` | `render` | shape, determinism, unknown camera; timing in `__main__` | 4 |
| `test_twin_cameras.py` | `cameras`, `render` (masks), `scene` | WP 3.1 C1-C5 and C8: markers render within 0.5 px of `project()`, fixed and wrist cameras, off-centre principal point and fx ≠ fy; masks partition the image, follow the geoms by name and round-trip as a `MaskSet`; the TCP lies in the robot mask; the lid mask's IoU falls with the angle change; `robot_links` drops a link from the mask but not from the occlusion. Each mask lies inside its part's own RGB silhouette (added after the multisampling defect; independent of the id image). C2-C4, C8 and the silhouettes need the lab dataset and skip without it | 14 |
| `test_twin_camera_fit.py` | `camera_fit` | WP 3.3: the parameter vector round-trips; the fast renderer gives the pixels of `render_masks`, at a camera set after compiling; links that are not counted still hide; the synthetic noise has the expected size and leaves the image border alone; clean masks from the true start give the truth (0.05 px), wrong poses and wrong intrinsics are recovered; frames that touch the laptop, lack it or disagree with the link list are dropped; the two halves of the split stay apart; a fitted camera goes through the config unchanged. Needs SciPy and OpenGL, no dataset | 34 |
| `test_twin_ur5_meshes.py` | `ur5_meshes`, `scene` | WP 3.1 C6 and C7: the source's joint-origin chain gives the twin's flange (1e-6) and a constant DH-to-URDF transform per link (1e-9); each mesh sits at the mapped pose; replays bitwise equal in mesh and capsule mode (data); the copied files and numbers equal the clone in `external/` (skipped without it) | 7 |
| `test_twin_videos.py` | `replay`, `demo_data` (`iter_rgb`), `scripts/twin_make_videos.py`, `scripts/twin_view.py` | the replay file round-trips bit for bit; another scene config, camera config or MuJoCo version is refused with a clear message, and nothing is played; config hashes do not depend on line endings; loading needs neither torch nor the dataset's libraries; a fake viewer is shown exactly the stored states, at the right speed, looping or holding; a 10-frame MP4 has 10 frames (ffprobe; needs OpenGL and ffmpeg); real frames are the main camera's, and never for an episode with a person; the two drives (dataset) | 18 |
| `test_twin_view_script.py` | `scripts/twin_view.py` | argument parsing, file loading, demo chunk (no window) | 9 |
| `test_twin_compare.py` | `compare` | D̃ is a pseudometric and ≤ 4 (P4); P4 (c) under a constant offset; S = min over θ, κ = max pair; windows outside the chunk ignored; view averaging commutes with eq. (11); WP 4.3 S7: the silhouette distance is 0 on identical sequences, symmetric, in [0, 1] (the bound reached), grows with the growth difference of a rectangle, measures change from frame 0 (exact values), averages over the parts present in both | 22 |
| `test_twin_masks.py` | `masks` | WP 4.3 S2: bool[480, 640] only (a transposed mask, wrong dtype, size, score, source, camera, part name or flags rejected); save → load bit-exact (parts, order, scores, flags); a lost part refused on load; duplicates and an existing index refused; IoU values; a rendered and a SAM 3 set compare part by part | 19 |
| `test_twin_sam3_masks.py` | `sam3_masks`, `masks`, `scripts/sam3_runner.py` (reader, writer) | WP 4.3 S3 against a stand-in runner: the subprocess call (argv, `HF_HOME`, `HF_HUB_OFFLINE`, no `PYTHONPATH`, the job); selection keeps the top scores, flags too many, too few and expected-0 instances, names left to right whatever the input order; the robot union; `to_maskset`; each error (Python or runner missing, missing image before the call, no CUDA, exit code after valid output, missing npz, transposed masks, unreadable JSON, missing image in the result); the frozen config and malformed ones; dev frames never in the job, refused by the coverage; S1's check names each failure (weights under home, outside `/data/moro`, wrong sha256, no CUDA, no SAM 3, no commit); the streaming reader gives the same instances as the in-memory one | 34 |
| `test_twin_verdict.py` | `verdict` | the six table cells partition 4000 random inputs (P11); Definition 1; sign-error bound (P9); P6 unbiasedness and variance; probe weight in [w_min, 1] and monotone | 66 |
| `test_twin_conformal.py` | `conformal` | coverage of q_α on 20,000 calibration sets; P12 "flagged iff T > q_α"; k* is the first flag; hard and soft g; w ∈ [w_min², 1]; m only from fitting ids, q only from calibration ids | 36 |
| `test_twin_probes.py` | `probes` | round trip through the repo conversion (float64 exact, production float32 ≤ 1e-6 m, five adapter settings); largest displacement = ε; null action gives a constant state; ε → 0; out of reach is infeasible; each IK flag → its reason; Proposition 7 on a decreasing ε sequence; direction choice (Definition 1); reason codes; O8 rule; with a scene, see `test_twin_scene.py` (A9) | 53 |
| `test_twin_demo_check.py` | `demo_data`, `demo_check`, `repo_import`, `conformal` | a synthetic dataset in the real layout (\|r\| near π, home rows, 5-frame lag, one episode on the other rotvec branch): the checker accepts it and flags nine kinds of layout error; fake video tools (RGB swap, codec, fps); the policy's windows come from the vendored methods and equal a direct pose_utils build; round trip within the thresholds, a wrong convention fails; conditioning branches; tracking avoids home rows; lag recovered; stratified split; the stored close split; the report | 26 |
| `test_twin_lid_descent.py` | `lid_descent`, `demo_data` (`iter_gray`) | a synthetic close in which the fingers slide along a rotating lid (operator- and lid-driven, with and without a hold at the bottom, a pause, a descent through the air, 1 mm noise): the descent segment's frames, the closed-lid heights, the horizontal direction; the closed-lid gap and its variants; the side-camera onset on fake frames (no onset from a brightness step); `iter_gray` on a small ffv1 video (crop offsets); three synthetic closes in the real layout (joints from IK) end to end; circular yaw statistics (179, −179, 177, −177 → 180°) and `--restat` | 30 |
| `test_trust_weighting.py` | `trust`, `advantages` | w = 1 parity with both existing functions (bit for bit); P14; Lemma 1; D1 options A and B | 37 |
| `test_algorithms_contracts_rewards.py` | `advantages`, `fpo`, contracts, rewards | finite GRPO/PPO losses; reward helpers (pre-existing) | 9 |
| `test_docs.py` | these pages, `make_code_deps.py`, the book (`docs/book/`) | `deps.md` block current; a section and an API page per module; links resolve; the extra CSS and JavaScript files exist; no import cycle; the generator on a synthetic package. Book, at the source level: `main.tex` includes the seven chapters and Appendix A; `import/` is gone; no skeleton heading left; labels unique; every reference and citation resolves; one file per TikZ figure, each input once; the images are those of `make_book_figures.py`; macros defined once, in the preamble; chapter 05 links to Step 8 (O17); chapter 03 keeps the proposal's numbers | 24 |

The twin subset is 466 tests (10 Dec 2026), about 100 s. `test_twin_scene.py` takes about 40 s (A4
runs 200 scripted closes) and `test_twin_controller.py` about 30 s (C4 fits 48 cases); A7, C4 on the
real commands, C7, the split test and most of WP 3.1's render tests need the lab dataset and are
skipped without it.
