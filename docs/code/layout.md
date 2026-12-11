# Repository layout

The repo is large (the vendored training runtime alone has hundreds of files). The tree shows only
what the twin and the trust weighting touch. Markers: ● implemented, ◐ skeleton (some parts work,
see [Files](files.md)).

```text
imagine-to-achieve/
├── src/
│   ├── twin/                         the scene twin (package)
│   │   ├── transforms.py        ●    rotations and 4x4 poses
│   │   ├── robot.py             ●    UR5 DH table, FK, MJCF generator
│   │   ├── repo_import.py       ●    loads the repo's conversion code by path (and the policy's windows)
│   │   ├── ik.py                ●    Jacobian, closed-form IK, DLS, path tracking
│   │   ├── actions.py           ●    action checks, actions -> EEF targets -> joints
│   │   ├── render.py            ●    off-screen rendering: RGB, visible-part masks (WP 3.1)
│   │   ├── cameras.py           ●    the three physical cameras, MJCF cameras, projection (WP 3.1)
│   │   ├── ur5_meshes.py        ●    UR5 visual meshes on the DH bodies (WP 3.1)
│   │   ├── replay.py            ●    replays of demos for the videos and the viewer
│   │   ├── scene.py             ●    laptop scene, physics, prior, scripted close (T3, WP 2.3); θ_snap
│   │   ├── controller.py        ●    controller model: delay + first-order lag, its fit (WP 3.4 + 6.2)
│   │   ├── sensitivity.py       ●    sensitivity of the twin to ψ, identifiability table (WP 3.4)
│   │   ├── gripper.py           ●    Robotiq 2F-85 baked closed from Menagerie (WP 2.3)
│   │   ├── init_fit.py          ◐    per-episode fit and cache (T5)
│   │   ├── session.py           ◐    per-environment twin session (kinematics, controller, scene)
│   │   ├── compare.py           ●    change features, D-tilde, S and kappa (WP 1.3); silhouette distance (WP 4.3)
│   │   ├── verdict.py           ●    chunk-0 verdicts and the probe weight (WP 1.4)
│   │   ├── conformal.py         ●    conformal threshold, divergence chunk, g, calibration (WP 1.5)
│   │   ├── probes.py            ●    chunk-0 probes, null action, admissibility (WP 2.2)
│   │   ├── demo_data.py         ●    loads and checks the lab's laptop dataset (WP 6.1)
│   │   ├── demo_check.py        ●    T2 demo check: 10-D round trip, tracking, lag (WP 6.1)
│   │   ├── lid_descent.py       ●    laptop placement from the descent onto the lid (WP 6.3)
│   │   ├── masks.py             ●    the shared mask format MaskSet, .npz + index.json (WP 4.3)
│   │   ├── sam3_masks.py        ●    SAM 3 adapter: runner subprocess, selection, coverage (WP 4.3)
│   │   └── assets/                   ur5.xml and robotiq_2f85_closed.xml (generated, committed);
│   │                                 robotiq_2f85/ (Menagerie copy, BSD-2, unchanged);
│   │                                 ur5_meshes/ (ROS-Industrial copy, BSD-3, unchanged)
│   └── rlinf_modified/algorithms/
│       ├── trust.py             ●    trust-weighted rewards and advantages (WP 1.2)
│       └── advantages.py        ●    synthetic-engine advantages, optional weights
├── scripts/
│   ├── make_twin_ur5_mjcf.py         writes src/twin/assets/ur5.xml
│   ├── make_twin_fk_reference.py     writes the FK test fixture
│   ├── twin_view.py                  interactive MuJoCo viewer (the arm; the laptop scene's replays)
│   ├── twin_make_videos.py           videos of the twin next to the real camera -> outputs/videos/
│   ├── make_code_deps.py             writes the generated part of docs/code/deps.md
│   ├── make_book_figures.py          regenerates four figures of the book (fpo_from_zero)
│   ├── inspect_laptop_data.py        prints the data inventory's facts (read-only)
│   ├── check_laptop_demos.py         WP 6.1 on the real data -> outputs/wp61/
│   ├── laptop_geometry_from_demos.py WP 6.3 on the real data -> outputs/wp63/
│   ├── make_twin_gripper_mjcf.py     writes src/twin/assets/robotiq_2f85_closed.xml
│   ├── twin_scripted_close.py        WP 2.3 scripted close, R2, R3 -> outputs/wp23/
│   ├── twin_sensitivity.py           WP 3.4 Part A (R1, R2, R6) -> outputs/wp34_62/sensitivity/
│   ├── fit_twin_controller.py        WP 6.2 fit, R3-R5 -> configs/twin_controller.json, outputs/wp34_62/
│   ├── twin_replay_demos.py          WP 2.3 R1 replays -> outputs/wp23/replay/
│   ├── sam3_runner.py                WP 4.3 SAM 3 runner (SAM 3 environment only)
│   ├── sam3_video_smoke.py           WP 4.3 R4 video smoke test (SAM 3 environment only)
│   ├── sam3_masks_run.py             WP 4.3 S1, S4, full run, overlays -> laptop_data/other/sam3_masks/
│   └── camera_fit_run.py             WP 3.3 camera fit -> laptop_data/other/camera_fit/
├── tests/
│   ├── conftest.py                   sets MUJOCO_GL=egl on Linux
│   ├── test_twin_*.py                25 files, 500 tests
│   ├── test_trust_weighting.py       37 tests
│   ├── test_docs.py                  drift tests for these pages and the book skeleton
│   └── fixtures/                     twin_fk_reference_ur5.json; fake_sam3_runner.py (WP 4.3)
├── third_party/rlinf_runtime/rlinf/  vendored runtime: read, never edited
│   ├── envs/world_model/eef_pose_adapter.py            conversions reused by the twin
│   ├── envs/world_model/world_model_ctrl_world_env.py  Ctrl-World env (hook points)
│   └── algorithms/cross_rank_grpo.py                   production advantages
├── stage15_plugin/                   the plugin pattern twin_plugin/ will copy (WP 5.1)
├── docs/
│   ├── code/                         these pages (MkDocs, mkdocs.yml at the root)
│   ├── book/                         the concept book (LaTeX), built to book.pdf by CI
│   │   ├── chapters/                 00-06 and A_notation; figures/ one TikZ file per figure
│   │   └── main.tex, preamble.tex    preamble: every shared macro, defined once
│   └── thesis/                       roadmap, progress log, open items, plan, guide, notes
├── mkdocs.yml
├── .github/workflows/docs.yml        builds the book and the site, deploys to GitHub Pages
└── CLAUDE.md                         rules for Claude Code, definition of done
```

## Three things about the layout

- **`src/` layout.** `pyproject.toml` sets `package-dir = {"" = "src"}`, and pytest uses
  `pythonpath = ["src"]`. That is why the code writes `from twin.ik import ...`, not
  `from src.twin...`. Scripts in `scripts/` add `src/` to `sys.path` themselves.
- **The vendored runtime is read, never edited.** The twin reuses three functions of
  `eef_pose_adapter.py` by loading that file directly (`twin.repo_import`, see
  [Files](files.md#twinrepo_import)). Integration will patch the runtime at run time from
  `twin_plugin/` (WP 5.1), not by editing it.
- **Generated files are never hand-edited.** `src/twin/assets/ur5.xml`,
  `src/twin/assets/robotiq_2f85_closed.xml`, the FK fixture and the marked block of
  [deps.md](deps.md) are written by scripts, and tests check that they match. The scene's numbers
  live in `configs/twin_laptop_scene.json`, each with its source.
