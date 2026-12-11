"""WP 3.3: the camera fit on the laptop demos: Step 0b, Part A, Part B and the reports R1-R6.

Main environment, lab PC (GPU for rendering; SAM 3 in its own environment through the WP 4.3
runner). Criteria and their reading: ``docs/thesis/wp33_camera_fit_spec.md`` and
``docs/thesis/progress.md`` (WP 3.3, 10 Dec). Nothing here writes the camera config.

Everything is written under ``laptop_data/other/camera_fit/`` (gitignored). The side camera shows
people: frames, masks and overlays stay there.

Usage::

    python scripts/camera_fit_run.py frames                    # Step 0b, run 2
    python scripts/camera_fit_run.py part-a --camera d405_0_rgb # A1-A3
    python scripts/camera_fit_run.py r1 --camera d405_0_rgb     # R1
    python scripts/camera_fit_run.py part-b --camera d405_0_rgb # B1-B3, R3-R6
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin import camera_fit as cf  # noqa: E402
from twin.cameras import Camera, CameraIntrinsics, look_at  # noqa: E402
from twin.scene import (  # noqa: E402
    LaptopGeometry,
    hinge_xy_from_tcp,
    laptop_base_pose,
    load_scene_config,  # noqa: E402
)

OUT = ROOT / "laptop_data" / "other" / "camera_fit"
STEP0B = OUT / "step0b_run2"
DATASET = ROOT / "data_awyi" / "close_desktop_lerobot_joint_3cam"
SPLIT = ROOT / "configs" / "close_twin_split.json"
CAMERAS = ("d405_0_rgb", "d405_1_rgb")
PICKED = {"fit": 120, "calibration": 60}  # frames per half given to SAM 3
MINIMUM = {"fit": 20, "held_out": 10}
N_INITS = 10
SEED_NOISE, SEED_INITS, SEED_STARTS = 20261210, 20261211, 20261212
SHIFTS = (-2, -1, 1, 2)  # R4, frames
R1_FRAMES = (5, 10, 20)
# the WP 3.1 placeholders: the truth of Part A and the start of Part B. Written out, so that a
# fitted camera in configs/twin_cameras.json does not change what these runs mean.
PLACEHOLDER_POSES = {
    "d405_0_rgb": ((-0.95, 0.11, 0.65), (-0.15, -0.05, 0.0)),
    "d405_1_rgb": ((0.14, 0.5, 0.6), (-0.32, -0.08, 0.03)),
}


def placeholder(camera: str) -> cf.CameraParams:
    position, target = PLACEHOLDER_POSES[camera]
    k = CameraIntrinsics(600.0, 600.0, 319.5, 239.5, 640, 480)
    return cf.CameraParams.from_camera(
        Camera(camera, k, T_WC=look_at(position, target, (0.0, 0.0, 1.0)))
    )


def grid() -> np.ndarray:
    return cf.workspace_grid(LaptopGeometry.from_config(load_scene_config()))


# --- Step 0b -------------------------------------------------------------------------------------


def _pick_frames(data, split: dict) -> dict[str, list[tuple[int, int]]]:
    out = {}
    for half, n in PICKED.items():
        frames = cf.candidate_frames(data, split[half])
        q = _joints(data, frames)
        out[half] = [frames[k] for k in cf.farthest_point_order(q, n, seed=0)]
        print(f"{half}: {len(frames)} candidates at <= {cf.MAX_SPEED} m/s, {len(out[half])} picked")
    return out


def _joints(data, frames, shift: int = 0) -> np.ndarray:
    """Measured joints of ``(episode, frame)`` pairs, ``shift`` frames later (kept inside the
    episode)."""
    out = []
    for e, f in frames:
        rows = data.rows(e)
        out.append(data.joint_state[rows[min(max(f + shift, 0), len(rows) - 1)], :6])
    return np.array(out)


def _frame_images(data, picked) -> dict[str, Path]:
    """Extract the picked frames of both cameras (once): image id -> PNG."""
    import matplotlib.image as mpimg

    from twin.demo_data import FfmpegVideo, frame_number
    from twin.sam3_masks import make_image_id

    folder, video, images = STEP0B / "frames", FfmpegVideo(), {}
    folder.mkdir(parents=True, exist_ok=True)
    for frames in picked.values():
        for e, f in frames:
            i = int(np.flatnonzero(data.episodes["episode_index"] == e)[0])
            for camera in CAMERAS:
                key = f"observation.images.{camera}"
                path = folder / f"ep{e:03d}_{camera}_f{f}.png"
                if not path.exists():
                    n0 = frame_number(
                        float(data.episodes[f"videos/{key}/from_timestamp"][i]), data.info["fps"]
                    )
                    im = video.read_frame(data.video_path(key, e), n0 + f)
                    mpimg.imsave(path, im.astype(np.uint8))
                images[make_image_id("laptop", e, camera, f)] = path
    return images


def cmd_frames(args: argparse.Namespace) -> int:
    from twin.demo_data import load_demo_data
    from twin.masks import save_masksets
    from twin.sam3_masks import (
        call_sam3_runner,
        iter_sam3_output,
        load_prompt_config,
        make_image_id,
        parse_image_id,
        to_maskset,
    )

    data, split = load_demo_data(DATASET), json.loads(SPLIT.read_text())
    cfg = load_prompt_config()
    parts = {c: {x: cfg["tasks"]["laptop"][c][x] for x in ("robot", "laptop")} for c in CAMERAS}
    picked = _pick_frames(data, split)
    images = _frame_images(data, picked)
    prompts = {i: [r["prompt"] for r in parts[parse_image_id(i)[2]].values()] for i in images}
    raw = STEP0B / "raw"
    if not (raw / "result.json").exists():
        call_sam3_runner(
            images,
            prompts,
            out_dir=raw,
            score_floor=cfg["model"]["processor_floor"],
            checkpoint_sha256=cfg["model"]["checkpoint_sha256"],
        )
    masksets = {}
    for image_id, found in iter_sam3_output(raw, prompts):
        masksets[image_id] = to_maskset(image_id, found, parts[parse_image_id(image_id)[2]])
    save_masksets(masksets.values(), STEP0B / "masks", overwrite=True)
    report = {}
    for c in CAMERAS:
        reasons = {
            half: [cf.reject_reason(masksets[make_image_id("laptop", e, c, f)]) for e, f in frames]
            for half, frames in picked.items()
        }
        kept = {
            half: [x for x, r in zip(picked[half], rs, strict=True) if r is None]
            for half, rs in reasons.items()
        }
        fit, held_out = cf.build_sets(kept["fit"], kept["calibration"], split)
        sets = {"fit": fit, "held_out": held_out}
        arrays = {}
        for name, frames in sets.items():
            arrays[f"q_{name}"] = _joints(data, frames)
            arrays[f"masks_{name}"] = np.array(
                [masksets[make_image_id("laptop", e, c, f)].masks["robot"] for e, f in frames]
            )
            arrays[f"frames_{name}"] = np.array(frames)
            for s in SHIFTS:
                arrays[f"q_{name}_{s:+d}"] = _joints(data, frames, s)
        # joints of rejected frames, only for developing the optimiser before Part A
        rest = [x for x, r in zip(picked["fit"], reasons["fit"], strict=True) if r is not None]
        arrays["q_dev"] = _joints(data, rest[:40])
        np.savez_compressed(OUT / f"sets_{c}.npz", **arrays)
        report[c] = {
            "reasons": {
                half: {str(r): rs.count(r) for r in sorted(set(rs), key=str)}
                for half, rs in reasons.items()
            },
            "sets": sets,
            "enough": len(fit) >= MINIMUM["fit"] and len(held_out) >= MINIMUM["held_out"],
        }
        print(c, report[c]["reasons"], {k: len(v) for k, v in sets.items()}, report[c]["enough"])
    (OUT / "sets.json").write_text(json.dumps(report, indent=1))
    return 0


def load_sets(camera: str) -> dict[str, np.ndarray]:
    with np.load(OUT / f"sets_{camera}.npz") as z:
        return {k: z[k] for k in z.files}


# --- fits, one per job, several processes --------------------------------------------------------


def _params_json(p: cf.CameraParams) -> dict:
    return {"T_WC": np.asarray(p.T_WC).tolist(), "f": p.f, "cx": p.cx, "cy": p.cy}


def _params(d: dict) -> cf.CameraParams:
    return cf.CameraParams(np.array(d["T_WC"]), d["f"], d["cx"], d["cy"])


def initial_guesses(camera: str, *, known_intrinsics: bool = False, dev: bool = False) -> list:
    rng = np.random.default_rng([SEED_INITS, CAMERAS.index(camera), int(dev)])
    p = placeholder(camera)
    return [cf.perturb(p, rng, known_intrinsics=known_intrinsics) for _ in range(N_INITS)]


def synthetic_masks(camera: str, q: np.ndarray, which: int, *, double: bool, dev: bool):
    """Part A's observed masks at the joints ``q`` (``which``: 0 the fit set, 1 the held-out)."""
    with cf.SilhouetteRenderer(camera, cf.ROBOT_LINKS_SEEN[camera], q) as r:
        labels = r.labels(placeholder(camera))
    rng = np.random.default_rng([SEED_NOISE, CAMERAS.index(camera), which, int(double), int(dev)])
    return cf.noisy_masks(labels, rng, max_px=4 if double else 2, p_drop=0.2 if double else 0.1)


def run_job(job: dict) -> dict:
    """One fit. Synthetic (``real`` false): against the noisy masks of the placeholder camera;
    real: against SAM 3's masks. ``init`` k: the k-th initial guess, or the placeholder (None)."""
    camera, known, dev = job["camera"], job.get("known", False), job.get("dev", False)
    links, data, truth = cf.ROBOT_LINKS_SEEN[camera], load_sets(camera), placeholder(camera)
    q_fit, q_held = data["q_dev" if dev else "q_fit"], data["q_held_out"]
    if job["real"]:
        m_fit, m_held = data["masks_fit"], data["masks_held_out"]
    else:
        double = job.get("double", False)
        m_fit = synthetic_masks(camera, q_fit, 0, double=double, dev=dev)
        m_held = synthetic_masks(camera, q_held, 1, double=double, dev=dev)
    n = job.get("n_fit") or len(q_fit)
    k = job["init"]
    guess = truth if k is None else initial_guesses(camera, known_intrinsics=known, dev=dev)[k]
    fit = cf.fit_camera(
        camera,
        links,
        q_fit[:n],
        m_fit[:n],
        guess,
        known_intrinsics=known,
        seed=[SEED_STARTS, CAMERAS.index(camera), 100 if k is None else k, int(dev)],
    )
    out = dict(
        job,
        params=_params_json(fit.params),
        n_frames=n,
        loss=fit.loss,
        ious=fit.ious.tolist(),
        seconds=fit.seconds,
        n_evals=fit.n_evals,
        starts=[
            {"loss_coarse": s.loss_coarse, "loss": s.loss, "params": _params_json(s.params)}
            for s in fit.starts
        ],
    )
    with cf.SilhouetteRenderer(camera, links, q_held) as r:
        out["ious_held_out"] = r.ious(fit.params, m_held).tolist()
        if not job["real"]:
            out["ious_held_out_true"] = r.ious(truth, m_held).tolist()
    if not job["real"]:
        with cf.SilhouetteRenderer(camera, links, q_fit[:n]) as r:
            out["loss_true"] = cf.loss(r, truth, m_fit[:n])
        pos, rot = cf.pose_errors(fit.params, truth)
        e = cf.reprojection(fit.params, truth, grid())
        out["errors"] = {
            "position_mm": pos * 1e3,
            "rotation_deg": math.degrees(rot),
            "reprojection_median_px": float(np.median(e)),
            "reprojection_max_px": float(e.max()),
            "f_percent": 100 * (fit.params.f / truth.f - 1),
            "cx_px": fit.params.cx - truth.cx,
            "cy_px": fit.params.cy - truth.cy,
            "held_out_iou_change": float(
                np.mean(out["ious_held_out"]) - np.mean(out["ious_held_out_true"])
            ),
        }
    return out


def run_jobs(jobs: list[dict], workers: int, path: Path) -> list[dict]:
    """Run the jobs in ``workers`` processes; write ``path`` (JSON) once all are done."""
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        results = []
        for r in pool.map(run_job, jobs):
            results.append(r)
            e = r.get("errors", {})
            print(
                f"{r['camera']} {r['kind']} init {r['init']} n {r['n_frames']}: loss "
                f"{r['loss']:.5f}"
                + (f" (true {r['loss_true']:.5f})" if e else "")
                + " | "
                + ", ".join(f"{k} {v:.3f}" for k, v in e.items())
                + f" | {r['seconds']:.0f} s",
                flush=True,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1))
    return results


# --- Part A --------------------------------------------------------------------------------------

A1 = {"position_mm": 3.0, "rotation_deg": 0.1, "reprojection_median_px": 0.5}
A2 = {
    "reprojection_median_px": 1.0,
    "reprojection_max_px": 3.0,
    "f_percent": 1.5,
    "cx_px": 5.0,
    "cy_px": 5.0,
    "position_mm": 15.0,
    "rotation_deg": 0.3,
}
A3 = {"held_out_iou_change": 0.01}


def judge(results: list[dict], limits: dict) -> tuple[bool, dict]:
    """Every init within every limit (absolute values); the worst value per quantity."""
    worst = {k: max(abs(r["errors"][k]) for r in results) for k in limits}
    return all(worst[k] <= limits[k] for k in limits), worst


def _table(results: list[dict]) -> None:
    keys = list(results[0]["errors"])
    print("| init | loss | true loss | " + " | ".join(keys) + " |")
    for r in results:
        v = " | ".join(f"{r['errors'][k]:.3f}" for k in keys)
        print(f"| {r['init']} | {r['loss']:.5f} | {r['loss_true']:.5f} | {v} |")


def cmd_part_a(args: argparse.Namespace) -> int:
    base = {"camera": args.camera, "real": False, "dev": args.dev}
    jobs = [dict(base, kind="A1", known=True, init=k) for k in range(N_INITS)]
    jobs += [dict(base, kind="A2", init=k) for k in range(N_INITS)]
    if args.dev:
        jobs = [j for j in jobs if j["init"] < args.inits]
    path = OUT / ("dev" if args.dev else "part_a") / f"{args.camera}.json"
    if path.exists() and not args.dev:
        raise FileExistsError(f"{path} exists; a rerun is a decision of its own")
    results = run_jobs(jobs, args.workers, path)
    for kind, limits in (("A1", A1), ("A2", A2), ("A3", A3)):
        rs = [r for r in results if r["kind"] == ("A2" if kind == "A3" else kind)]
        ok, worst = judge(rs, limits)
        if kind != "A3":
            print(f"\n{kind}, {args.camera}")
            _table(rs)
        w = ", ".join(f"{k} {v:.3f} (<= {limits[k]})" for k, v in worst.items())
        print(f"{kind} {'PASS' if ok else 'FAIL'}: worst {w}")
    t = [r["seconds"] for r in results]
    print(f"R2: {np.median(t):.0f} s per fit (median; {min(t):.0f}-{max(t):.0f}), "
          f"{args.workers} at a time")  # fmt: skip
    return 0


def cmd_r1(args: argparse.Namespace) -> int:
    base = {"camera": args.camera, "real": False}
    jobs = [
        dict(base, kind=f"R1 n={n}", init=k, n_fit=n) for n in R1_FRAMES for k in range(N_INITS)
    ]
    jobs += [dict(base, kind="R1 double", init=k, double=True) for k in range(N_INITS)]
    results = run_jobs(jobs, args.workers, OUT / "r1" / f"{args.camera}.json")
    full = json.loads((OUT / "part_a" / f"{args.camera}.json").read_text())
    groups = [r for r in full if r["kind"] == "A2"] + results
    for kind in dict.fromkeys(r["kind"] for r in groups):
        rs = [r for r in groups if r["kind"] == kind]
        print(f"{kind} ({rs[0]['n_frames']} frames), median (worst) over the inits: ", end="")
        print(", ".join(
            f"{k} {np.median([abs(r['errors'][k]) for r in rs]):.2f} "
            f"({max(abs(r['errors'][k]) for r in rs):.2f})" for k in A2
        ))  # fmt: skip
    return 0


# --- Part B --------------------------------------------------------------------------------------


def plausible(camera: str, p: cf.CameraParams) -> dict[str, bool]:
    """B3, with the side of the robot read as fixed in progress.md (10 Dec)."""
    g = LaptopGeometry.from_config(load_scene_config())
    yaw = g.forward_yaw
    _, rear = laptop_base_pose(g, hinge_xy_from_tcp(g.closed_lid_tcp, yaw, g), yaw)
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    centre = p.T_WC[:3, 3]
    along, across = (centre[:2] - rear[:2]) @ u, (centre[:2] - rear[:2]) @ v
    middle = np.array([*(rear[:2] + 0.5 * g.depth * u), g.table_z])
    if camera == "d405_0_rgb":
        side = along > g.depth * math.cos(g.base_tilt)
    else:  # +y of B is the -across side (yaw 160 deg)
        side = across * math.copysign(1.0, v[1]) > g.width / 2
    return {
        "f in 300-1200": 300 <= p.f <= 1200,
        "cx, cy within 60 px of the centre": max(abs(p.cx - 319.5), abs(p.cy - 239.5)) <= 60,
        "on the right side": bool(side),
        "above the table": bool(centre[2] > g.table_z),
        "laptop in front": bool((middle - centre) @ p.T_WC[:3, 2] > 0),
    }


def cmd_part_b(args: argparse.Namespace) -> int:
    camera = args.camera
    base = {"camera": camera, "real": True, "kind": "B"}
    path = OUT / "part_b" / f"{camera}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; a rerun is a decision of its own")
    results = run_jobs([dict(base, init=k) for k in [None, *range(N_INITS)]], args.workers, path)
    report_b(camera, results)
    return 0


def report_b(camera: str, results: list[dict]) -> None:
    main = next(r for r in results if r["init"] is None)
    p = _params(main["params"])
    fit, held = np.median(main["ious"]), np.median(main["ious_held_out"])
    b1 = held >= 0.85 and fit - held <= 0.03
    print(f"\nB1 {'PASS' if b1 else 'FAIL'}: median IoU held-out {held:.4f} (>= 0.85), fit set "
          f"{fit:.4f}, difference {fit - held:+.4f} (<= 0.03)")  # fmt: skip
    best = min(results, key=lambda r: r["loss"])
    e = {
        str(r["init"]): float(
            np.median(cf.reprojection(_params(r["params"]), _params(best["params"]), grid()))
        )
        for r in results
    }
    b2 = max(e.values()) <= 1.0
    print(f"B2 {'PASS' if b2 else 'FAIL'}: median reprojection to the best fit (init "
          f"{best['init']}): " + ", ".join(f"{k}: {v:.3f}" for k, v in e.items()))  # fmt: skip
    b3 = plausible(camera, p)
    print(f"B3 {'PASS' if all(b3.values()) else 'FAIL'}: {b3}")
    q = placeholder(camera)
    print("R6: | value | placeholder | fitted |")
    for name, a, b in (
        ("f", q.f, p.f), ("cx", q.cx, p.cx), ("cy", q.cy, p.cy),
        ("position", q.T_WC[:3, 3], p.T_WC[:3, 3]),
        ("viewing direction", q.T_WC[:3, 2], p.T_WC[:3, 2]),
    ):  # fmt: skip
        print(f"| {name} | {np.round(a, 4)} | {np.round(b, 4)} |")
    _reports(camera, p, main)


def _reports(camera: str, p: cf.CameraParams, main: dict) -> None:
    import matplotlib.image as mpimg

    data, links = load_sets(camera), cf.ROBOT_LINKS_SEEN[camera]
    masks = np.concatenate([data["masks_fit"], data["masks_held_out"]])
    ious = np.array(main["ious"] + main["ious_held_out"])
    centroid = np.array([np.argwhere(m).mean(axis=0)[::-1] for m in masks])  # (x, y)
    off = np.linalg.norm(centroid - [319.5, 239.5], axis=1)
    print("R3: IoU against the mask centroid: correlation with x "
          f"{np.corrcoef(centroid[:, 0], ious)[0, 1]:+.2f}, with y "
          f"{np.corrcoef(centroid[:, 1], ious)[0, 1]:+.2f}, with the distance from the image "
          f"centre {np.corrcoef(off, ious)[0, 1]:+.2f}; "
          f"distance {off.min():.0f}-{off.max():.0f} px")  # fmt: skip
    (OUT / "part_b" / f"r3_{camera}.json").write_text(
        json.dumps({"centroid": centroid.tolist(), "iou": ious.tolist()}, indent=1)
    )
    r4 = {}
    for s in sorted((*SHIFTS, 0)):
        q = data["q_held_out" + (f"_{s:+d}" if s else "")]
        with cf.SilhouetteRenderer(camera, links, q) as r:
            r4[s] = float(np.median(r.ious(p, data["masks_held_out"])))
    print("R4: held-out median IoU with the joints shifted: "
          + ", ".join(f"{s:+d}: {v:.4f}" for s, v in r4.items()))  # fmt: skip
    folder = OUT / "overlays" / camera
    folder.mkdir(parents=True, exist_ok=True)
    q, frames = data["q_held_out"], data["frames_held_out"]
    with cf.SilhouetteRenderer(camera, links, q) as r:
        rendered = r.masks(p)
    for k in np.unique(np.linspace(0, len(q) - 1, 5).round().astype(int)):
        e, f = frames[k]
        im = mpimg.imread(STEP0B / "frames" / f"ep{e:03d}_{camera}_f{f}.png")[..., :3].copy()
        for m, colour in ((data["masks_held_out"][k], (1, 0, 0)), (rendered[k], (0, 1, 0))):
            inner = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
            im[m & ~inner] = colour
        mpimg.imsave(folder / f"ep{e:03d}_f{f}.png", im)
    print(f"R5: 5 held-out overlays (SAM 3 red, fitted camera green) in {folder}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frames")
    for name in ("part-a", "r1", "part-b"):
        s = sub.add_parser(name)
        s.add_argument("--camera", choices=CAMERAS, required=True)
        s.add_argument("--workers", type=int, default=6)
        if name == "part-a":
            s.add_argument("--dev", action="store_true", help="other frames and seeds; no verdict")
            s.add_argument("--inits", type=int, default=3, help="with --dev: how many")
    args = p.parse_args(argv)
    commands = {"frames": cmd_frames, "part-a": cmd_part_a, "r1": cmd_r1, "part-b": cmd_part_b}
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
