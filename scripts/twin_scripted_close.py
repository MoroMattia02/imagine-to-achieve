#!/usr/bin/env python3
"""WP 2.3: the scripted close in the laptop scene, rendered to PNG frames; R2 and R3.

    python scripts/twin_scripted_close.py              # writes outputs/wp23/scripted_close/
    python scripts/twin_scripted_close.py --no-render  # numbers only

The scripted close (``twin.scene.scripted_close``, spec section 6 as decided on 2 Dec): one
straight line through the lid's top edge at theta0 and the closed-lid point, from 239 mm above the
table, min-jerk over the fit-half median duration, then a hold. Prints, for the default psi:
A1's numbers; how far the finger contact slides along the lid (noslip must not glue the fingers);
report only, the servo's TCP error against FK(targets) while the fingers push, with the
finger-lid force; R2, the prior's rejection rate over ``--draws`` draws; R3, the wall time per
chunk with and without noslip (CPU): ``--chunk 64`` (default) is a policy chunk, 32 actions at
15 Hz = 64 frames at 30 Hz; WP 2.3 timed ``--chunk 32``, half a policy chunk. PNG frames from
the two hand-placed MJCF cameras ``overview`` and ``side_approx`` with WP 1.1's renderer
(``MUJOCO_GL=egl`` on the lab PC); no video file (``imageio`` would be a new dependency).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from twin import scene as ts  # noqa: E402
from twin.robot import fk  # noqa: E402

OUT = REPO / "outputs/wp23/scripted_close"
CHUNK = 64  # frames at 30 Hz: one policy chunk (32 actions at 15 Hz)


def report(cfg: ts.SceneConfig, close: ts.ScriptedClose) -> ts.ChunkRollout:
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    start = scene.get_state()
    r = scene.step_chunk(close.q, close.gripper)
    contact = np.flatnonzero(r.contact_finger_lid)
    first = int(contact[0])
    base = np.linalg.norm(r.base_pose[:, :2] - start.laptop_xy, axis=1).max()
    turn = np.abs(np.angle(np.exp(1j * (r.base_pose[:, 2] - start.laptop_yaw)))).max()
    s = r.contact_s[np.isfinite(r.contact_s)]
    moved = np.linalg.norm(close.tcp[first, :2] - close.tcp[-1, :2])
    print(
        f"scripted close: {len(close.q)} frames ({close.n_move} moving, {close.n_hold} held), "
        f"{math.degrees(close.angle_from_vertical):.2f} deg from vertical"
    )
    print(f"start (after the settle): lid {math.degrees(start.lid_angle):.3f} deg")
    print(
        f"A1: final lid angle {math.degrees(r.lid_angle[-1]):.4f} deg (<= 2); "
        f"base {base * 1e3:.4f} mm "
        f"(<= 5), {math.degrees(turn):.5f} deg (<= 2); max penetration "
        f"{r.max_penetration.max() * 1e3:.3f} mm (<= 2); lid motion before contact "
        f"{math.degrees(np.abs(r.lid_angle[:first] - start.lid_angle).max(initial=0)):.2e} "
        "deg (<= 0.1); "
        f"first contact frame {first}, {r.first_contact_to_top_edge * 1e3:.3f} mm "
        "from the top edge (<= 5)"
    )
    print(
        f"contact slides along the lid: {s[0] * 1e3:.1f} -> {s[-1] * 1e3:.1f} mm from the hinge "
        f"({(s[0] - s[-1]) * 1e3:.1f} mm; TCP moves {moved * 1e3:.1f} mm horizontally)"
    )
    err = np.linalg.norm(r.tcp - fk(close.q)[:, :3, 3], axis=1)
    pushing = r.contact_finger_lid & (r.finger_lid_force > 0)
    print(
        f"report only, servo under load ({int(pushing.sum())} contact frames): TCP error median "
        f"{np.median(err[pushing]) * 1e3:.3f} mm, max {err[pushing].max() * 1e3:.3f} mm; "
        f"finger-lid force median {np.median(r.finger_lid_force[pushing]):.1f} N, "
        f"max {r.finger_lid_force.max():.1f} N; free frames: TCP error max "
        f"{err[~r.contact_finger_lid].max() * 1e3:.3f} mm"
    )
    return r


def r2(cfg: ts.SceneConfig, draws: int, seed: int) -> None:
    prior = ts.ParamPrior(cfg)
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        prior.sample(rng)
    print(
        f"R2: prior rejection rate {prior.rejection_rate:.4f} "
        f"({prior.n_rejected} of {prior.n_drawn} "
        f"draws; the hinge friction is drawn as a factor >= 1 of each draw's own requirement)"
    )


def r3(cfg: ts.SceneConfig, close: ts.ScriptedClose, repeats: int, chunk: int = CHUNK) -> None:
    num = ts.NumericalSettings.from_config(cfg)
    for label, numerical in (
        (f"noslip {num.noslip_iterations}, tolerance {num.noslip_tolerance:g}", num),
        ("noslip off", dataclasses.replace(num, noslip_iterations=0)),
    ):
        times = []
        for _ in range(repeats):
            scene = ts.LaptopScene(cfg, numerical=numerical)
            scene.reset(close.reset_state)
            for i in range(0, len(close.q) - chunk + 1, chunk):
                t0 = time.perf_counter()
                scene.step_chunk(close.q[i : i + chunk], close.gripper[i : i + chunk])
                times.append(time.perf_counter() - t0)
        t = np.array(times)
        print(
            f"R3: {label}: {np.median(t) * 1e3:.1f} ms per {chunk}-frame chunk "
            f"(median of {len(t)}; "
            f"min {t.min() * 1e3:.1f}, max {t.max() * 1e3:.1f}); {chunk * num.substeps} steps"
        )


def render(cfg: ts.SceneConfig, close: ts.ScriptedClose, out: Path, every: int) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from twin.render import TwinRenderer

    out.mkdir(parents=True, exist_ok=True)
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    paths = []
    with TwinRenderer(scene.model, height=480, width=640) as ren:
        for i in range(-1, len(close.q)):
            if i >= 0:
                scene.step_chunk(close.q[i : i + 1], close.gripper[i : i + 1])
            if i == -1 or i % every == every - 1 or i == len(close.q) - 1:
                for cam in ("overview", "side_approx"):
                    p = out / f"{cam}_f{i + 1:03d}.png"
                    plt.imsave(p, ren.render(scene.data, cam))
                    paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--every", type=int, default=10, help="render every n-th frame")
    ap.add_argument("--draws", type=int, default=1000, help="R2: prior draws")
    ap.add_argument("--repeats", type=int, default=3, help="R3: runs per setting")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="R3: frames per timed chunk")
    args = ap.parse_args()
    cfg = ts.load_scene_config()
    close = ts.scripted_close(cfg)
    report(cfg, close)
    r2(cfg, args.draws, seed=0)
    r3(cfg, close, args.repeats, args.chunk)
    if not args.no_render:
        paths = render(cfg, close, args.out, args.every)
        shown = args.out.relative_to(REPO) if args.out.is_relative_to(REPO) else args.out
        print(f"wrote {len(paths)} PNG frames to {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
