#!/usr/bin/env python3
"""WP 2.3, R1 (report only): replay demos 4, 14, 24 in the laptop scene with their measured joints.

    python scripts/twin_replay_demos.py              # writes outputs/wp23/replay/
    python scripts/twin_replay_demos.py --no-render

Each episode drives the scene with its measured joints (joint backup, home rows left out), so the
scene is isolated from the controller model (WP 3.4/6.2). The laptop is placed per episode from
its own WP 6.3 descent: the closed-lid TCP point and the descent direction
(``twin.scene.replay_measured_joints``), with the default psi and theta0 = 45 deg (placeholders).
Reported per episode: final lid angle; the twin's first finger-lid contact against the contact by
eye (Step 0b) and the WP 6.3 side-camera onset (``outputs/wp63/episodes.csv`` if present); the
TCP height at the WP 6.3 lowest frame against ``z_lowest``; base displacement; max penetration;
the servo's TCP error and the finger-lid force while in contact. A second run puts every
laptop's forward axis at ``placement.sensitivity_forward_yaw`` (192 deg), report only; neither run
chooses between the two directions (your decision of 2 Dec). A lid that does not close is a
finding about the placeholder hinge (O31), not a failure. PNG frames from ``overview`` and
``side_approx``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from twin import demo_data as dd  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.robot import fk  # noqa: E402

DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
WP63 = REPO / "outputs/wp63/episodes.csv"
OUT = REPO / "outputs/wp23/replay"
EPISODES = (4, 14, 24)
CONTACT_BY_EYE = {4: 120, 14: 78, 24: 124}  # Step 0b (progress.md, 2 Dec), +-4 frames


def onsets() -> dict[int, int | None]:
    if not WP63.exists():
        return {}
    with open(WP63, newline="") as f:
        return {
            int(r["episode"]): int(r["onset_frame"]) if r["onset_frame"] else None
            for r in csv.DictReader(f)
        }


def replay(cfg, data, e: int, yaw: float | None, onset: dict) -> ts.DemoReplay:
    rep = ts.replay_measured_joints(cfg, data, e, forward_yaw=yaw)
    r, frames = rep.rollout, rep.frames
    start = rep.reset_state
    touch = np.flatnonzero(r.contact_finger_lid)
    first = int(frames[touch[0]]) if touch.size else None
    lowest = int(np.argmin(fk(rep.q_targets)[:, 2, 3]))
    base = np.linalg.norm(r.base_pose[:, :2] - start.laptop_xy, axis=1).max()
    turn = np.abs(np.angle(np.exp(1j * (r.base_pose[:, 2] - start.laptop_yaw)))).max()
    err = np.linalg.norm(r.tcp - fk(rep.q_targets)[:, :3, 3], axis=1)
    on = onset.get(e)
    print(
        f"ep {e:2d} (yaw {math.degrees(start.laptop_yaw):6.1f} deg): final lid "
        f"{math.degrees(r.lid_angle[-1]):6.2f} deg (min {math.degrees(r.lid_angle.min()):6.2f}); "
        f"first twin contact frame {first} (by eye {CONTACT_BY_EYE[e]}, side-camera onset {on}, "
        f"descent start {rep.descent_start}); TCP at the lowest frame {frames[lowest]}: twin "
        f"{r.tcp[lowest, 2] * 1e3:.1f} mm vs z_lowest {rep.z_lowest * 1e3:.1f} mm; base "
        f"{base * 1e3:.2f} mm, {math.degrees(turn):.3f} deg; max penetration "
        f"{r.max_penetration.max() * 1e3:.3f} mm"
    )
    if touch.size:
        c = r.contact_finger_lid
        print(
            f"      in contact ({int(c.sum())} frames): TCP error median "
            f"{np.median(err[c]) * 1e3:.3f} "
            f"mm, max {err[c].max() * 1e3:.3f} mm; finger-lid force median "
            f"{np.median(r.finger_lid_force[c]):.1f} N, max {r.finger_lid_force.max():.1f} N; "
            f"contact slides {(np.nanmax(r.contact_s) - np.nanmin(r.contact_s)) * 1e3:.1f} mm "
            f"along the lid; finger-table contact frames {int(r.finger_table_contact.sum())}"
        )
    return rep


def render(cfg, data, e: int, out: Path, every: int) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from twin.render import TwinRenderer

    full = ts.replay_measured_joints(cfg, data, e)  # for the targets and the start
    scene = ts.LaptopScene(cfg)
    scene.reset(full.reset_state)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with TwinRenderer(scene.model, height=480, width=640) as ren:
        for i, f in enumerate(full.frames):
            scene.step_chunk(full.q_targets[i : i + 1], np.ones(1))
            if i % every == 0 or i == len(full.frames) - 1:
                for cam in ("overview", "side_approx"):
                    plt.imsave(
                        out / f"ep{e:03d}_{cam}_f{int(f):03d}.png", ren.render(scene.data, cam)
                    )
                    n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--every", type=int, default=15)
    args = ap.parse_args()
    cfg = ts.load_scene_config()
    data = dd.load_demo_data(args.root)
    on = onsets()
    print("R1, run 1: each episode's own descent direction (default psi, theta0 45 deg)")
    for e in EPISODES:
        replay(cfg, data, e, None, on)
    yaw = cfg.value("placement.sensitivity_forward_yaw")
    print(f"R1, run 2 (report only): forward axis {math.degrees(yaw):.0f} deg for every episode")
    for e in EPISODES:
        replay(cfg, data, e, yaw, on)
    if not args.no_render:
        n = sum(render(cfg, data, e, args.out, args.every) for e in EPISODES)
        print(f"wrote {n} PNG frames to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
