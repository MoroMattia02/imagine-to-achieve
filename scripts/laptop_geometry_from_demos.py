#!/usr/bin/env python3
"""WP 6.3 on the real laptop data: laptop placement from the robot's descent onto the lid.

    python scripts/laptop_geometry_from_demos.py              # descent, closed lid, side camera
    python scripts/laptop_geometry_from_demos.py --no-video   # skip the side camera
    python scripts/laptop_geometry_from_demos.py --restat     # pooled statistics from the CSV

Reads ``laptop_data/dataset/close_desktop_lerobot_joint_3cam`` (read-only; the measured joints of
the joint backup and the side-camera video ``d405_1``, streamed once with the system ffmpeg) and
writes ``outputs/wp63/`` (gitignored): ``geometry.json`` (per-episode and pooled values),
``episodes.csv``, three episodes (``descent_ep000.png``, ...), ``placement_top_view.png`` and
``camera_offsets.png``. CPU only. The pass criterion (``twin.lid_descent.Criteria``: the descent
found in >= 35 of 40) was fixed before the first real run; the side camera is report only.
Exit code 0 only if the criterion passes. No hinge estimate: the path shows neither the hinge
nor the contact (``twin.lid_descent``).

``--restat`` (WP 6.3 fix, 2 Dec) does not run the detection or read the dataset: it recomputes
``geometry.json``'s pooled statistics (``groups``) from ``episodes.csv`` with the current
``twin.lid_descent.group_stats`` (circular for the descent yaw), refuses if any linear statistic
differs from the stored one, and rewrites ``geometry.json`` with a note.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import demo_check as dc  # noqa: E402
from twin import demo_data as dd  # noqa: E402
from twin import lid_descent as ld  # noqa: E402

DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
OUT = REPO / "outputs/wp63"

REPORTED = (
    ("z_lowest_mm", "closed lid: lowest TCP height [mm]"),
    ("z_closed_mm", "closed lid: plateau median height [mm]"),
    ("closed_gap_mm", "closed-lid gap, fingertip - (table + T) [mm]"),
    ("end_x_mm", "closed lid: TCP x [mm]"),
    ("end_y_mm", "closed lid: TCP y [mm]"),
    ("start_x_mm", "descent start x [mm]"),
    ("start_y_mm", "descent start y [mm]"),
    ("start_z_mm", "descent start z (in the air) [mm]"),
    ("drop_mm", "drop [mm]"),
    ("duration_s", "descent duration [s]"),
    ("tilt_deg", "descent from vertical [deg]"),
    ("straightness_rms_mm", "RMS from a straight line [mm]"),
    ("horizontal_shift_mm", "horizontal shift [mm]"),
    ("descent_yaw_deg", "horizontal direction, yaw (circular) [deg]"),
    ("camera_offset_frames", "camera onset - descent start [frames]"),
)


def print_report(rep: ld.LidReport) -> None:
    print("WP 6.3: laptop placement from the descent onto the lid (no hinge estimate)")
    a = rep.assumptions
    print(
        f"closed-lid check assumes: thickness {a.thickness * 1e3:.2f} mm, table at z = "
        f"{a.table_z * 1e3:.0f} mm in B, TCP-to-fingertip {a.tip_offset * 1e3:.0f} mm"
    )
    if rep.video_frames_read is not None:
        n_read, n_exp = rep.video_frames_read, rep.video_frames_expected
        print(f"side camera (report only): {n_read} frames streamed of {n_exp}")
    for c in rep.criteria:
        print(f"  [{'PASS' if c.ok else 'FAIL'}] {c.name}: {c.value} (need >= {c.limit})")
    not_found = [(ep.episode, ep.segment.reason) for ep in rep.episodes if not ep.segment.found]
    print(f"descent not found: {not_found or 'none'}")
    no_onset = [ep.episode for ep in rep.episodes if ep.segment.found and ep.onset_frame is None]
    print(f"no camera onset: {no_onset or 'none'}")
    head = f"{'quantity':46s} {'group':12s} {'n':>3s} {'median':>9s} {'mean':>9s} {'std':>8s}"
    print(f"\n{head} {'min':>9s} {'max':>9s}")
    for key, label in REPORTED:
        for group in ("all", "fit", "calibration"):
            st = rep.groups[group].get(key)
            if st is None or st["n"] == 0:
                continue
            print(
                f"{label if group == 'all' else '':46s} {group:12s} {st['n']:3d} "
                f"{st['median']:9.2f} {st['mean']:9.2f} {st['std']:8.2f} {st['min']:9.2f} "
                f"{st['max']:9.2f}"
            )
    print("\nclosed-lid gap under other assumptions [mm] (median over episodes; change vs base):")
    for name, s in rep.gap_sensitivity.items():
        print(
            f"  {name:20s} {s['closed_gap_mm']['median']:7.2f}  "
            f"(min {s['closed_gap_mm']['min']:6.2f}, max {s['closed_gap_mm']['max']:6.2f}; "
            f"change {s['change_vs_base_mm']['median']:+6.2f})"
        )
    for note in rep.notes:
        print(f"note: {note}")


def write_outputs(out: Path, rep: ld.LidReport, extra: dict) -> list[Path]:
    return [*write_tables(out, rep.to_json() | extra), *plots(out, rep)]


def write_tables(out: Path, blob: dict) -> list[Path]:
    """``geometry.json`` (the whole report) and ``episodes.csv`` (one row per episode)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "geometry.json").write_text(json.dumps(blob, indent=1, allow_nan=True))
    cols = [
        "episode", "half", "eval", "found", "reason", "start_frame", "end_frame", "lowest_frame",
        "start_x_mm", "start_y_mm", "start_z_mm", "end_x_mm", "end_y_mm", "end_z_mm",
        "z_closed_mm", "z_lowest_mm", "closed_gap_mm", "drop_mm", "duration_s", "tilt_deg",
        "straightness_rms_mm", "horizontal_shift_mm", "descent_yaw_deg", "onset_frame",
        "offset_frames",
    ]  # fmt: skip
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in blob["episodes"]:
            ps, pe = r["p_start_mm"] or [math.nan] * 3, r["p_end_mm"] or [math.nan] * 3
            gap = r["closed_gap_mm"].get("base", math.nan)
            w.writerow(
                [r["episode"], r["half"], r["eval"], r["found"], r["reason"], r["start_frame"],
                 r["end_frame"], r["lowest_frame"], *ps, *pe, r["z_closed_mm"], r["z_lowest_mm"],
                 gap, r["drop_mm"], r["duration_s"], r["tilt_deg"], r["straightness_rms_mm"],
                 r["horizontal_shift_mm"], r["descent_yaw_deg"], r["camera"]["onset_frame"],
                 r["camera"]["offset_frames"]]
            )  # fmt: skip
    return [out / "geometry.json", out / "episodes.csv"]


def _csv_number(text: str) -> float | None:
    return None if text == "" else float(text)


def restat(out: Path) -> list[str]:
    """Recompute ``geometry.json``'s ``groups`` from ``episodes.csv``; return the changed keys.

    The detection is not re-run. Each episode's values are rebuilt as ``run_lid_geometry`` builds
    them (the camera offset for every episode; the rest for found descents only) and pooled with
    ``twin.lid_descent.group_stats``. Every linear statistic must equal the stored one (relative
    1e-12; NaN equals NaN), else ``ValueError`` and nothing is written: the CSV and the JSON must
    come from the same run. The circular ones (``CIRCULAR_KEYS``) replace the stored ones.
    """
    blob = json.loads((out / "geometry.json").read_text())
    with open(out / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [k for k in blob["groups"]["all"] if k not in ("episodes", "camera_offset_frames")]
    values = []
    for r in rows:
        v: dict[str, float | None] = {"camera_offset_frames": _csv_number(r["offset_frames"])}
        if r["found"] == "True":
            v |= {k: _csv_number(r[k]) for k in keys}
        values.append((r["half"], v))

    def same(a: float, b: float) -> bool:
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12, abs_tol=0)

    changed: set[str] = set()
    groups = {}
    for group, old in blob["groups"].items():
        new = ld.group_stats([v for h, v in values if group == "all" or h == group])
        for k, st in new.items():
            if k in ld.CIRCULAR_KEYS:
                changed.add(k)
                continue
            diff = [s for s in st if not same(float(st[s]), float(old[k][s]))]
            if diff or set(st) != set(old[k]) - {"episodes"}:
                raise ValueError(f"{group}/{k}: {diff} differ from geometry.json")
        groups[group] = old | new  # keeps the "episodes" counts
    blob["groups"] = groups
    blob.setdefault("notes", []).append(
        "restat (WP 6.3 fix, 2 Dec 2026): pooled statistics recomputed from episodes.csv, "
        "detection not re-run; circular statistics for " + ", ".join(sorted(changed))
    )
    (out / "geometry.json").write_text(json.dumps(blob, indent=1, allow_nan=True))
    return sorted(changed)


def plots(out: Path, rep: ld.LidReport) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    a = rep.assumptions
    by_ep = {ep.episode: ep for ep in rep.episodes}
    for e in ld.PLOT_EPISODES:
        ep = by_ep.get(e)
        if ep is None or not ep.segment.found:
            continue
        seg, path = ep.segment, ep.path
        u = seg.horizontal_dir if seg.horizontal_dir is not None else np.array([1.0, 0, 0])
        s_all = (path.p - seg.p_end) @ u * 1e3
        z_all = path.p[:, 2] * 1e3
        sl = slice(seg.start, seg.end + 1)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        ax[0].plot(s_all, z_all, color="0.75", lw=1, label="TCP path")
        ax[0].plot(s_all[sl], z_all[sl], color="C0", lw=2, label="descent segment")
        ax[0].plot(s_all[seg.start], z_all[seg.start], "o", color="C2", label="descent start")
        ax[0].plot(s_all[seg.end], z_all[seg.end], "s", color="C3", label="lid closed")
        if ep.onset_frame is not None:
            i = np.flatnonzero(path.frames == ep.onset_frame)
            if i.size:
                ax[0].plot(s_all[i[0]], z_all[i[0]], "^", color="C1", label="camera onset")
        lid_top = (a.table_z + a.thickness) * 1e3
        ax[0].axhline(lid_top, color="k", ls=":", lw=1, label="closed lid top (assumed)")
        ax[0].set_xlabel("along the horizontal descent direction, from the closed point [mm]")
        ax[0].set_ylabel("TCP height in B [mm]")
        ax[0].set_aspect("equal", adjustable="datalim")
        ax[0].legend(fontsize=7)
        ax[0].set_title(f"episode {e}: TCP path (FK of the measured joints)", fontsize=9)
        ax[1].plot(path.frames, z_all, color="0.5")
        ax[1].axvline(seg.start_frame, color="C2", label="descent start")
        ax[1].axvline(seg.end_frame, color="C3", label="lid closed")
        if ep.onset_frame is not None:
            ax[1].axvline(ep.onset_frame, color="C1", ls="--", label="camera onset")
        ax[1].set_xlabel("frame")
        ax[1].set_ylabel("TCP height [mm]")
        ax[1].legend(fontsize=7)
        ax[1].set_title(f"{ep.half} half" + (", eval episode" if ep.eval_episode else ""))
        if ep.camera_signal is not None:
            f = ep.camera_first_frame + np.arange(len(ep.camera_signal))
            ax[2].plot(f, ep.camera_signal, color="C1")
            ax[2].axhline(ep.camera_threshold, color="k", ls=":", label="threshold")
            ax[2].axvline(seg.start_frame, color="C2", label="descent start")
            if ep.onset_frame is not None:
                ax[2].axvline(ep.onset_frame, color="C1", ls="--", label="camera onset")
            ax[2].set_xlabel("frame")
            ax[2].set_ylabel("mean |change| in the lid region [gray]")
            ax[2].legend(fontsize=7)
            ax[2].set_title(f"side camera (report only), offset {ep.camera_offset} frames")
        fig.tight_layout()
        p = out / f"descent_ep{e:03d}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)

    fig, ax = plt.subplots(figsize=(7, 6))
    for half, color in (("fit", "C0"), ("calibration", "C1")):
        eps = [ep for ep in rep.episodes if ep.half == half and ep.segment.found]
        if not eps:
            continue
        st = np.array([ep.segment.p_start for ep in eps]) * 1e3
        en = np.array([ep.segment.p_end for ep in eps]) * 1e3
        for s0, e0 in zip(st, en, strict=True):
            ax.plot([s0[0], e0[0]], [s0[1], e0[1]], color=color, lw=0.6, alpha=0.6)
        ax.plot(st[:, 0], st[:, 1], "o", color=color, ms=4, label=f"descent start ({half})")
        ax.plot(en[:, 0], en[:, 1], "s", color=color, ms=4, mfc="none")
        ax.plot([], [], "s", color=color, mfc="none", label=f"lid closed ({half})")
    ax.set_xlabel("x in B [mm]")
    ax.set_ylabel("y in B [mm]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7)
    ax.set_title("Top view: TCP at the descent start and with the lid closed")
    fig.tight_layout()
    p = out / "placement_top_view.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)

    offs = {
        h: [ep.camera_offset for ep in rep.episodes if ep.half == h] for h in ("fit", "calibration")
    }
    offs = {h: [v for v in vs if v is not None] for h, vs in offs.items()}
    allv = [v for vs in offs.values() for v in vs]
    if allv:
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.arange(min(allv) - 2.5, max(allv) + 7.5, 5)
        ax.hist(list(offs.values()), bins=bins, label=list(offs), stacked=True)
        ax.set_xlabel("side-camera onset - descent start [frames, 30 fps] (report only)")
        ax.set_ylabel("episodes")
        ax.legend()
        fig.tight_layout()
        p = out / "camera_offsets.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DATASET)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-video", action="store_true", help="skip the side camera")
    ap.add_argument(
        "--restat", action="store_true", help="only recompute geometry.json's statistics from CSV"
    )
    args = ap.parse_args()
    if args.restat:
        before = json.loads((args.out / "geometry.json").read_text())["groups"]
        changed = restat(args.out)
        after = json.loads((args.out / "geometry.json").read_text())["groups"]
        for k in changed:
            for group in ("all", "fit", "calibration"):
                b, a = before[group][k], after[group][k]
                print(
                    f"{k} {group:12s} n {a['n']:2d}: mean {b['mean']:8.2f} -> {a['mean']:8.2f}, "
                    f"std {b['std']:6.2f} -> {a['std']:6.2f}, median {b['median']:8.2f} -> "
                    f"{a['median']:8.2f}, min/max {b['min']:8.2f}/{b['max']:8.2f} -> "
                    f"{a['min']:8.2f}/{a['max']:8.2f}, R {a['R']:.4f}"
                )
        print(f"rewrote {args.out / 'geometry.json'} (all other statistics unchanged)")
        return 0

    t0 = time.time()
    data = dd.load_demo_data(args.root)
    split = dc.load_split(args.split)
    video = None if args.no_video else dd.FfmpegVideo()
    rep = ld.run_lid_geometry(data, split, video=video)
    print_report(rep)
    extra = {
        "ffmpeg": dd.FfmpegVideo.version() if video is not None else None,
        "dataset": str(args.root),
        "split": str(args.split),
    }
    for p in write_outputs(args.out, rep, extra):
        print(f"wrote {p.relative_to(REPO) if p.is_relative_to(REPO) else p}")
    print(f"({time.time() - t0:.0f} s)")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
