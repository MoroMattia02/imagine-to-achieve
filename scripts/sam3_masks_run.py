"""WP 4.3 on the real first frames: S1, S4, the full run (S5, S6, R1, R3, R5) and overlays (R2).

Main environment. SAM 3 itself runs in ``/data/moro/envs/sam3`` through ``twin.sam3_masks.run_sam3``
(``scripts/sam3_runner.py``); the prompts, counts and thresholds come from the frozen
``configs/sam3_prompts.json`` and are never changed here. The dev set is excluded from every run
and number (``first_frame_images``, ``coverage_table``). Criteria and their reading are fixed in
``docs/thesis/progress.md`` (WP 4.3, "How the criteria are evaluated", 8 Dec).

Everything is written under ``laptop_data/other/sam3_masks/`` (gitignored): frames, masks and
overlays of the duck, Push-T and cups tasks never leave it (privacy, spec §5).

Usage::

    python scripts/sam3_masks_run.py env        # S1: the SAM 3 environment report and its check
    python scripts/sam3_masks_run.py s4         # S4: 20 non-dev laptop frames, two runner processes
    python scripts/sam3_masks_run.py full       # the full run, dev set excluded: S5, S6, R1, R3, R5
    python scripts/sam3_masks_run.py overlays   # R2: contact sheets per task and camera, failures
    python scripts/sam3_masks_run.py figure --episode N   # a main-camera laptop overlay, full size
    python scripts/sam3_masks_run.py video      # R4: the video smoke test (episode 4, side camera)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from twin.masks import MaskSet, load_masksets, mask_iou, save_masksets  # noqa: E402
from twin.sam3_masks import (  # noqa: E402
    PROMPT_CONFIG_PATH,
    Sam3Output,
    call_sam3_runner,
    check_environment_report,
    coverage_table,
    first_frame_images,
    iter_sam3_output,
    load_prompt_config,
    parse_image_id,
    part_is_right,
    prompts_for,
    read_sam3_run,
    run_sam3,
    sam3_environment,
    to_maskset,
)

OUT = ROOT / "laptop_data" / "other" / "sam3_masks"
S4_EPISODES = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10)  # fixed 8 Dec before the run (progress.md)
S4_CAMERAS = ("d405_0_rgb", "d405_1_rgb")
S5_PARTS = ("robot", "laptop")
S5_MIN_SHARE = 0.9
S6_MAX_BYTES = 10e9
COLORS = {  # overlay colours per part family (RGB 0-1)
    "robot": (1.0, 0.2, 0.2),
    "laptop": (0.2, 0.5, 1.0),
    "lid": (1.0, 0.85, 0.1),
    "duck": (0.1, 0.9, 0.3),
    "t_block": (0.1, 0.9, 0.3),
    "cup": (0.1, 0.9, 0.3),
}


def _config() -> dict:
    return load_prompt_config(PROMPT_CONFIG_PATH)


def _run(images: dict[str, Path], out_dir: Path, cfg: dict) -> Sam3Output:
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; move it away first (runs are never overwritten)")
    prompts = {i: prompts_for(i, cfg) for i in images}
    return run_sam3(
        images,
        prompts,
        out_dir=out_dir,
        score_floor=cfg["model"]["processor_floor"],
        checkpoint_sha256=cfg["model"]["checkpoint_sha256"],
    )


def _masksets(output: Sam3Output, cfg: dict) -> list[MaskSet]:
    sets = []
    for image_id, by_prompt in output.instances.items():
        task, _, camera, _ = parse_image_id(image_id)
        sets.append(to_maskset(image_id, by_prompt, cfg["tasks"][task][camera]))
    return sets


# --- S1 -------------------------------------------------------------------------------------------


def cmd_env(args: argparse.Namespace) -> int:
    cfg = _config()
    report = sam3_environment(hf_home=Path(args.hf_home))
    failures = check_environment_report(report, checkpoint_sha256=cfg["model"]["checkpoint_sha256"])
    out = OUT / "s1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "env.json").write_text(json.dumps({"report": report, "failures": failures}, indent=1))
    keys = (
        "python",
        "torch",
        "torchvision",
        "cuda_available",
        "device",
        "sam3_commit",
        "sam3_dirty",
        "hf_home",
        "checkpoint_path",
        "checkpoint_error",
    )
    for k in keys:
        print(f"{k:16s} {report.get(k)}")
    print("S1:", "PASS" if not failures else "FAIL " + "; ".join(failures))
    return 0 if not failures else 1


# --- S4 -------------------------------------------------------------------------------------------


def _compare_runs(
    a: Sam3Output, b: Sam3Output, sets_a: list[MaskSet], sets_b: list[MaskSet]
) -> dict:
    parts = {"n": 0, "bitwise": 0, "min_iou": 1.0, "missing": []}
    for sa, sb in zip(sets_a, sets_b, strict=True):
        assert sa.image_id == sb.image_id
        if set(sa.masks) != set(sb.masks) or sa.flags != sb.flags:
            parts["missing"].append(sa.image_id)
        for p in set(sa.masks) & set(sb.masks):
            parts["n"] += 1
            same = np.array_equal(sa.masks[p], sb.masks[p])
            parts["bitwise"] += same
            if not same:
                parts["min_iou"] = min(parts["min_iou"], mask_iou(sa.masks[p], sb.masks[p]))
    raw = {
        "n_instances": 0,
        "counts_equal": True,
        "scores_equal": True,
        "masks_bitwise": 0,
        "min_iou": 1.0,
    }
    for image_id, by_prompt in a.instances.items():
        for prompt, inst_a in by_prompt.items():
            inst_b = b.instances[image_id][prompt]
            if len(inst_a) != len(inst_b):
                raw["counts_equal"] = False
                continue
            for x, y in zip(inst_a, inst_b, strict=True):
                raw["n_instances"] += 1
                raw["scores_equal"] &= x.score == y.score
                same = np.array_equal(x.mask, y.mask)
                raw["masks_bitwise"] += same
                if not same:
                    raw["min_iou"] = min(raw["min_iou"], mask_iou(x.mask, y.mask))
    bitwise = not parts["missing"] and parts["bitwise"] == parts["n"]
    passed = not parts["missing"] and (bitwise or parts["min_iou"] >= 0.999)
    return {"parts": parts, "raw": raw, "bitwise": bitwise, "pass": passed}


def cmd_s4(args: argparse.Namespace) -> int:
    cfg = _config()
    every = first_frame_images(config=cfg, tasks=["laptop"])
    images = {
        i: p
        for i, p in every.items()
        if parse_image_id(i)[1] in S4_EPISODES and parse_image_id(i)[2] in S4_CAMERAS
    }
    assert len(images) == 20, len(images)
    runs = [_run(images, OUT / "s4" / f"run{k}", cfg) for k in (1, 2)]
    sets = [_masksets(r, cfg) for r in runs]
    result = _compare_runs(runs[0], runs[1], sets[0], sets[1])
    result["peak_memory_reserved_bytes"] = [r.run["peak_memory_reserved_bytes"] for r in runs]
    (OUT / "s4" / "report.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print(
        "S4:", "PASS" if result["pass"] else "FAIL", "(bitwise)" if result["bitwise"] else "(IoU)"
    )
    return 0 if result["pass"] else 1


# --- the full run: S5, S6, R1, R3, R5 -------------------------------------------------------------


def _quantiles(x: list[float]) -> dict | None:
    if not x:
        return None
    q = np.quantile(np.asarray(x), [0.0, 0.1, 0.5, 0.9, 1.0])
    return {
        k: round(float(v), 3)
        for k, v in zip(("min", "p10", "median", "p90", "max"), q, strict=True)
    }


def part_stats(by_prompt: dict, parts: dict) -> dict:
    """Per part of one image: the scores that pass its threshold and the highest one below."""
    out = {}
    for part, rule in parts.items():
        found = [x.score for x in by_prompt[rule["prompt"]]]
        below = [x for x in found if x < rule["min_score"]]
        out[part] = {
            "passing": [x for x in found if x >= rule["min_score"]],
            "highest_below": max(below) if below else None,
        }
    return out


def r1_rows(stats: dict[str, dict], sets: list[MaskSet], cfg: dict) -> list[dict]:
    """Coverage per task x camera x part (found / expected) and the score distribution."""
    by_id = {s.image_id: s for s in sets}
    rows = coverage_table(sets, cfg)
    for row in rows:
        ids = [
            i
            for i in by_id
            if parse_image_id(i)[0] == row["task"] and parse_image_id(i)[2] == row["camera"]
        ]
        n_pass, passing, below = Counter(), [], []
        for i in ids:
            st = stats[i][row["part"]]
            n_pass[len(st["passing"])] += 1
            passing += st["passing"]
            if st["highest_below"] is not None:
                below.append(st["highest_below"])
        row["n_passing"] = {str(k): v for k, v in sorted(n_pass.items())}
        row["passing_scores"] = _quantiles(passing)
        row["highest_below"] = round(max(below), 3) if below else None
        row["wrong"] = [i for i in ids if not part_is_right(by_id[i], row["part"])]
    return rows


def s5(rows: list[dict], cfg: dict, sets: list[MaskSet]) -> dict:
    out = {"parts": {}, "both": {}}
    for camera in cfg["initialiser_cameras"]["laptop"]:
        for part in S5_PARTS:
            row = next(
                r for r in rows if (r["task"], r["camera"], r["part"]) == ("laptop", camera, part)
            )
            share = row["n_right"] / row["n_frames"]
            out["parts"][f"{camera}/{part}"] = {
                "n_right": row["n_right"],
                "n_frames": row["n_frames"],
                "share": round(share, 4),
                "pass": share >= S5_MIN_SHARE,
            }
        cam_sets = [s for s in sets if parse_image_id(s.image_id)[:3:2] == ("laptop", camera)]
        both = sum(all(part_is_right(s, p) for p in S5_PARTS) for s in cam_sets)
        out["both"][camera] = {"n_right": both, "n_frames": len(cam_sets)}
    out["pass"] = all(v["pass"] for v in out["parts"].values())
    return out


def r5(sets: list[MaskSet]) -> dict:
    """Lid vs base on the laptop: the side camera's lid inside its laptop mask."""
    side = [s for s in sets if parse_image_id(s.image_id)[:3:2] == ("laptop", "d405_1_rgb")]
    outside, rest, lid_area = [], [], []
    for s in side:
        if "lid" in s.masks and "laptop" in s.masks:
            lid, lap = s.masks["lid"], s.masks["laptop"]
            outside.append(int(np.count_nonzero(lid & ~lap)))
            rest.append(int(np.count_nonzero(lap & ~lid)))
            lid_area.append(int(np.count_nonzero(lid)))
    return {
        "side_frames": len(side),
        "side_lid_right": sum(part_is_right(s, "lid") for s in side),
        "side_lid_and_laptop_present": len(outside),
        "lid_pixels_outside_laptop": _quantiles(outside),
        "laptop_minus_lid_pixels": _quantiles(rest),
        "lid_pixels": _quantiles(lid_area),
        "main_camera": "no lid prompt (frozen 4 Dec): the main camera sees the lid edge-on",
    }


def r3(entries: list[dict], run: dict) -> dict:
    t = [e["time_s"] for e in entries]
    n_prompts = [len(e["prompts"]) for e in entries]
    return {
        "n_images": len(t),
        "time_per_image_s": _quantiles(t),
        "prompts_per_image": dict(Counter(n_prompts)),
        "load_time_s": round(run["load_time_s"], 2),
        "total_time_s": round(run["total_time_s"], 1),
        "peak_memory_allocated_bytes": run["peak_memory_allocated_bytes"],
        "peak_memory_reserved_bytes": run["peak_memory_reserved_bytes"],
        "precision": run["precision"],
    }


def cmd_full(args: argparse.Namespace) -> int:
    cfg = _config()
    full = OUT / "full"
    images = first_frame_images(config=cfg)
    print(f"{len(images)} images (dev set excluded)")
    prompts = {i: prompts_for(i, cfg) for i in images}
    raw = full / "raw"
    if not args.reuse:
        if raw.exists():
            raise FileExistsError(f"{raw} exists; move it away first, or pass --reuse")
        call_sam3_runner(
            images,
            prompts,
            out_dir=raw,
            score_floor=cfg["model"]["processor_floor"],
            checkpoint_sha256=cfg["model"]["checkpoint_sha256"],
        )
    entries, run = read_sam3_run(raw, prompts)
    sets, stats = [], {}
    for image_id, by_prompt in iter_sam3_output(raw, prompts):  # one image in memory at a time
        task, _, camera, _ = parse_image_id(image_id)
        parts = cfg["tasks"][task][camera]
        sets.append(to_maskset(image_id, by_prompt, parts))
        stats[image_id] = part_stats(by_prompt, parts)
    save_masksets(sets, full / "masks", overwrite=args.reuse)
    rows = r1_rows(stats, sets, cfg)
    report = {
        "n_images": len(images),
        "per_task": dict(Counter(parse_image_id(i)[0] for i in images)),
        "s5": s5(rows, cfg, sets),
        "r3": r3(entries, run),
        "r5": r5(sets),
        "r1": rows,
    }
    peak = report["r3"]["peak_memory_reserved_bytes"]
    report["s6"] = {
        "peak_memory_reserved_bytes": peak,
        "limit_bytes": S6_MAX_BYTES,
        "pass": peak <= S6_MAX_BYTES,
    }
    (full / "report.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {k: report[k] for k in ("n_images", "per_task", "s5", "s6", "r3", "r5")}, indent=1
        )
    )
    print(
        "\n| task | camera | part | rule | right / frames | passing counts | passing scores |",
        end="",
    )
    print(" highest below |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        rule = f"{r['mode']}, {r['expected']}, {r['min_score']}"
        sc = r["passing_scores"]
        sc = f"{sc['min']}-{sc['max']} (med {sc['median']})" if sc else "-"
        print(
            f"| {r['task']} | {r['camera']} | {r['part']} | {rule} | "
            f"{r['n_right']}/{r['n_frames']} | {r['n_passing']} | {sc} | {r['highest_below']} |"
        )
    print(
        "S5:",
        "PASS" if report["s5"]["pass"] else "FAIL",
        "| S6:",
        "PASS" if report["s6"]["pass"] else "FAIL",
    )
    return 0


# --- R2: overlays (local only) --------------------------------------------------------------------


def _overlay(frame: np.ndarray, s: MaskSet, alpha: float = 0.45) -> np.ndarray:
    """Frame (H, W, 3) float in [0, 1] with every part tinted; outlines in full colour."""
    out = frame.copy()
    for part in sorted(s.masks, key=lambda p: (p != "laptop", p)):  # laptop first, lid over it
        m = s.masks[part]
        color = np.array(
            COLORS.get(part.rsplit("_", 1)[0] if part[-1].isdigit() else part, (1, 0, 1))
        )
        out[m] = (1 - alpha) * out[m] + alpha * color
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        out[edge] = color
    return out


def _sheet(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    sheet = np.ones((rows * h, cols * w, 3))
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = t
    return sheet


def cmd_overlays(args: argparse.Namespace) -> int:
    import matplotlib.image as mpimg

    cfg = _config()
    sets = load_masksets(OUT / "full" / "masks")
    images = first_frame_images(config=cfg)
    out = OUT / "overlays"
    if out.exists():
        shutil.rmtree(out)
    (out / "failures").mkdir(parents=True)
    groups: dict[tuple[str, str], list[str]] = {}
    for i in sets:
        task, _, camera, _ = parse_image_id(i)
        groups.setdefault((task, camera), []).append(i)
    for (task, camera), ids in groups.items():
        tiles = []
        for i in ids:
            tile = _overlay(mpimg.imread(images[i])[..., :3].astype(float), sets[i])
            if sets[i].flags:  # a red frame around flagged images
                for edge in (np.s_[:6], np.s_[-6:], np.s_[:, :6], np.s_[:, -6:]):
                    tile[edge] = (1.0, 0.0, 0.0)
                mpimg.imsave(
                    out / "failures" / f"{i.replace('/', '__')}.png", np.clip(tile[::2, ::2], 0, 1)
                )  # half size
            tiles.append(tile[::4, ::4])
        mpimg.imsave(out / f"{task}_{camera}.png", np.clip(_sheet(tiles, 10), 0, 1))
        print(
            f"{task} {camera}: {len(ids)} frames, {sum(bool(sets[i].flags) for i in ids)} flagged"
        )
    return 0


def cmd_figure(args: argparse.Namespace) -> int:
    """One main-camera laptop overlay at full size (a book candidate, checked by eye first)."""
    import matplotlib.image as mpimg

    sets = load_masksets(OUT / "full" / "masks")
    image_id = f"laptop/ep{args.episode:03d}/d405_0_rgb/f0"
    path = first_frame_images(config=_config(), tasks=["laptop"])[image_id]
    tile = _overlay(mpimg.imread(path)[..., :3].astype(float), sets[image_id])
    target = OUT / "figure" / f"laptop_ep{args.episode:03d}_d405_0_rgb_overlay.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    mpimg.imsave(target, np.clip(tile, 0, 1))
    print(target, sets[image_id].scores, sets[image_id].flags)
    return 0


VIDEO_EPISODE, VIDEO_CAMERA, VIDEO_PROMPT = 4, "observation.images.d405_1_rgb", "laptop lid"


def cmd_video(args: argparse.Namespace) -> int:
    """R4: extract episode 4's side-camera frames (ffmpeg), then run the smoke test in the SAM 3
    environment. Local only: this camera shows a person in episode 4."""
    import os
    import subprocess

    from twin.demo_data import frame_number, load_demo_data
    from twin.sam3_masks import HF_HOME, SAM3_PYTHON

    cfg = _config()
    assert (
        cfg["tasks"]["laptop"]["d405_1_rgb"]["lid"]["prompt"] == VIDEO_PROMPT
    )  # the frozen prompt
    data = load_demo_data(ROOT / "data_awyi" / "close_desktop_lerobot_joint_3cam")
    i = int(np.flatnonzero(data.episodes["episode_index"] == VIDEO_EPISODE)[0])
    n0 = frame_number(float(data.episodes[f"videos/{VIDEO_CAMERA}/from_timestamp"][i]), 30)
    length = len(data.rows(VIDEO_EPISODE))
    base = OUT / "video" / f"ep{VIDEO_EPISODE:03d}_d405_1_rgb"
    frames = base / "frames"
    if not frames.exists():
        frames.mkdir(parents=True)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-c:v", "libdav1d", "-i",
             str(data.video_path(VIDEO_CAMERA, VIDEO_EPISODE)),
             "-vf", f"select='between(n\\,{n0}\\,{n0 + length - 1})'", "-vsync", "0",
             "-start_number", "0", str(frames / "%d.png")],
            check=True,
        )  # fmt: skip
    n = len(list(frames.glob("*.png")))
    if n != length:
        raise RuntimeError(f"extracted {n} frames, the episode has {length}")
    env = dict(os.environ, HF_HOME=str(HF_HOME), HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    cmd = [str(SAM3_PYTHON), str(ROOT / "scripts" / "sam3_video_smoke.py"), "--frames", str(frames),
           "--prompt", VIDEO_PROMPT, "--out", str(base / "run")]  # fmt: skip
    print(f"episode {VIDEO_EPISODE}: frames {n0}-{n0 + length - 1} of the side camera's video")
    return subprocess.run(cmd, env=env, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env")
    e.add_argument("--hf-home", default="/data/moro/cache/huggingface")
    sub.add_parser("s4")
    f = sub.add_parser("full")
    f.add_argument("--reuse", action="store_true", help="rebuild the masks and report from raw/")
    sub.add_parser("overlays")
    g = sub.add_parser("figure")
    g.add_argument("--episode", type=int, required=True)
    sub.add_parser("video")
    args = p.parse_args(argv)
    return {
        "env": cmd_env,
        "s4": cmd_s4,
        "full": cmd_full,
        "overlays": cmd_overlays,
        "figure": cmd_figure,
        "video": cmd_video,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
