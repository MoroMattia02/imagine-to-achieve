#!/usr/bin/env python3
"""WP 6.1 on the real laptop data: the data checker and the T2 demo check (roadmap 7a, 2-3).

    python scripts/check_laptop_demos.py                  # check + demo check + plots
    python scripts/check_laptop_demos.py --no-video       # skip the ffprobe/ffmpeg checks
    python scripts/check_laptop_demos.py --write-split    # once: store the 20/20 split (O25, V15)

Reads ``laptop_data/dataset/close_desktop_lerobot_joint_3cam`` (read-only) and writes
``outputs/wp61/`` (gitignored): ``report.json``, ``episodes.csv`` and four PNG plots. CPU only.
The pass thresholds are ``twin.demo_check.THRESHOLDS``, fixed before the first real run; a
failure is reported, never tuned away. Exit code 0 only if the layout check and every threshold
pass.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import demo_check as dc  # noqa: E402
from twin import demo_data as dd  # noqa: E402
from twin.robot import fk  # noqa: E402

DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
OUT = REPO / "outputs/wp61"
SPLIT_SEED = 20261201  # the date of the decision (O25, 1 Dec 2026)


def write_split(path: Path, force: bool) -> None:
    from rlinf_modified.tasks import _CLOSE_EVAL, _CLOSE_TRAIN
    from twin.conformal import split_fit_calibration_stratified

    if path.exists() and not force:
        sys.exit(f"{path} exists; the stored ids are authoritative (V15). Use --force to replace.")
    fit, cal = split_fit_calibration_stratified([_CLOSE_TRAIN, _CLOSE_EVAL], seed=SPLIT_SEED)
    doc = {
        "schema_version": 1,
        "name": "close_desktop_lerobot_joint_3cam: twin fit/calibration split (proposal Step 5)",
        "decision": "O25 option (a), stratified (1 Dec 2026)",
        "rule": "20/20 over all 40 demos; each half holds 16 of the 32 RL training episodes and "
        "4 of the 8 RL eval episodes (src/rlinf_modified/tasks.py)",
        "function": "twin.conformal.split_fit_calibration_stratified([train, eval], seed)",
        "seed": SPLIT_SEED,
        "numpy": np.__version__,
        "eval_episodes": list(_CLOSE_EVAL),
        "fit": list(fit),
        "calibration": list(cal),
    }
    path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {path}: fit {list(fit)}; calibration {list(cal)}")


def mm(x: float) -> str:
    return f"{1e3 * x:.3f}"


def print_report(layout: dd.LayoutReport, rep: dc.DemoCheckReport) -> None:
    print("\n== Data checker (twin.demo_data.check_layout)")
    print(f"layout ok: {layout.ok}")
    for e in layout.errors:
        print(f"  ERROR {e}")
    for w in layout.warnings:
        print(f"  warning {w}")
    for k, v in layout.facts.items():
        print(f"  {k}: {v}")

    print("\n== Per episode (mm unless noted; rt = round trip, cmd/meas at the fitted lag)")
    head = (
        "ep half  ev br  len  win  rt_pos_max rt_rot_max_deg jumps  chunks feas speed "
        "trk_med trk_p95 trk_max  cmd_meas_med cmd_meas_p95 twin_meas_med"
    )
    print(head)
    for r in rep.episodes:
        print(
            f"{r.episode:2d} {r.half[:5]:5s} {'E' if r.eval_episode else '.':2s} "
            f"{'B' if r.other_branch else '.':2s} {r.length:4d} {r.n_windows:4d}  "
            f"{mm(r.round_trip_pos_max_m):>10s} {np.degrees(r.round_trip_rot_max_rad):14.2e} "
            f"{r.conditioning_jump_windows:5d}  {r.n_chunks:6d} {r.n_chunks_feasible:4d} "
            f"{r.n_speed_flags:5d} {mm(r.tracking_pos_median_m):>7s} "
            f"{mm(r.tracking_pos_p95_m):>7s} "
            f"{mm(r.tracking_pos_max_m):>7s}  {mm(r.cmd_meas_pos_median_m):>12s} "
            f"{mm(r.cmd_meas_pos_p95_m):>12s} {mm(r.twin_meas_pos_median_m):>13s}"
        )

    print(
        f"\n== Lag: {rep.lag.lag} frames = {1000 * rep.lag.lag / 30:.0f} ms (fitted on the "
        f"fitting half, median EEF position error per lag 0..{len(rep.lag.curve) - 1})"
    )
    print("  fit:         " + " ".join(f"{mm(v)}" for v in rep.lag.curve))
    print("  calibration: " + " ".join(f"{mm(v)}" for v in rep.lag_curve_calibration))

    print("\n== Distributions (median / p95 / max; n)")
    for m in dc.METRICS:
        unit = "deg" if m.endswith("_rad") else ("mm" if m.endswith("_m") else "")
        scale = np.degrees(1.0) if unit == "deg" else (1e3 if unit == "mm" else 1.0)
        cells = []
        for g in dc.GROUPS:
            s = rep.distributions[g][m]
            cells.append(
                f"{g}: {s['median'] * scale:.3g} / {s['p95'] * scale:.3g} / "
                f"{s['max'] * scale:.3g} ({s['n']})"
            )
        print(f"  {m} [{unit}]  " + "; ".join(cells))

    c = rep.conditioning
    print("\n== Ctrl-World conditioning (rotation vectors; V24)")
    print(
        f"  windows {c['windows']}, with a branch jump (> pi between consecutive states) "
        f"{c['windows_with_jump']}; max |r| of converted targets {c['target_norm_max']:.4f}"
    )
    print(
        f"  share of recorded targets with |r| > pi {c['above_pi_recorded']:.4f}; converted "
        f"targets on the other branch from the recorded ones {c['flipped_vs_recorded']:.4f}"
    )

    print("\n== Thresholds (fixed before the run; twin.demo_check.THRESHOLDS)")
    for ch in rep.checks:
        print(
            f"  {'PASS' if ch.passed else 'FAIL'} {ch.name} [{ch.group}]: {ch.value:.3e} "
            f"{ch.op} {ch.limit:.1e}"
        )
    print(f"\nall thresholds passed: {rep.passed}")


def write_outputs(out: Path, layout, rep, keep, data) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    doc = {"layout": dataclasses.asdict(layout), **rep.to_json()}
    (out / "report.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    with (out / "episodes.csv").open("w", newline="") as f:
        fields = [fl.name for fl in dataclasses.fields(dc.EpisodeResult)]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rep.episodes:
            w.writerow(dataclasses.asdict(r))
    return plots(out, rep, keep, data)


def plots(out: Path, rep, keep, data) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fit_ep = next(r.episode for r in rep.episodes if r.half == "fit")
    cal_ep = next(r.episode for r in rep.episodes if r.half == "calibration")
    # 1. Recorded vs reconstructed EEF position, two episodes.
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex="col")
    for col, e in enumerate((fit_ep, cal_ep)):
        rows = data.rows(e)
        t = np.arange(len(rows)) / 30
        tr = keep[e]["tracking"]
        p_twin = fk(tr.q_twin)[:, :3, 3]
        for i, axis in enumerate("xyz"):
            ax = axes[i, col]
            ax.plot(t, 1e3 * data.action[rows, i], lw=1, label="recorded command (action)")
            ax.plot(t, 1e3 * data.state[rows, i], lw=1, ls="--", label="recorded state")
            ax.plot(tr.frames / 30, 1e3 * p_twin[:, i], ".", ms=2, label="twin: FK(IK(10-D))")
            for s in tr.starts:
                ax.axvline(s / 30, color="0.8", lw=0.8)
            ax.set_ylabel(f"{axis} [mm]")
        half = "fit" if e == fit_ep else "calibration"
        axes[0, col].set_title(f"episode {e} ({half} half)")
        axes[-1, col].set_xlabel("time [s]")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    paths.append(out / "eef_position_two_episodes.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 2. Tracking error by frame within the chunk.
    pos = np.concatenate([keep[e]["tracking"].pos_err for e in keep])
    fic = np.concatenate([keep[e]["tracking"].frame_in_chunk for e in keep])
    k = np.arange(1, 65)
    med = [np.median(pos[fic == i]) * 1e3 for i in k]
    p95 = [np.percentile(pos[fic == i], 95) * 1e3 for i in k]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(k, med, "o-", ms=3, label="median")
    ax.semilogy(k, p95, "s-", ms=3, label="p95")
    ax.set_xlabel("target frame within the chunk (30 Hz; even = recorded 15 Hz waypoint)")
    ax.set_ylabel("|FK(q_twin) - FK(q_cmd)| [mm]")
    ax.set_title("Twin vs commanded joints, all episodes")
    ax.legend()
    fig.tight_layout()
    paths.append(out / "tracking_error_by_frame.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 3. Lag curve.
    fig, ax = plt.subplots(figsize=(6, 4))
    lags = np.arange(len(rep.lag.curve))
    ax.plot(lags, rep.lag.curve * 1e3, "o-", label="fitting half")
    ax.plot(lags, rep.lag_curve_calibration * 1e3, "s--", label="calibration half")
    ax.axvline(rep.lag.lag, color="0.6", lw=0.8)
    ax.set_xlabel("lag [frames at 30 Hz]")
    ax.set_ylabel("median |FK(q_cmd(t)) - FK(q_meas(t+lag))| [mm]")
    ax.legend()
    fig.tight_layout()
    paths.append(out / "lag_curve.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close(fig)

    # 4. Rotation-vector branches of one other-branch episode (V24).
    other = [r.episode for r in rep.episodes if r.other_branch]
    if other:
        e = other[0]
        rows = data.rows(e)
        t = np.arange(len(rows)) / 30
        tr = keep[e]["tracking"]
        win = dc.policy_windows(data, e, tr.starts)
        eef = dc.actions_to_eef_targets(data.state[rows[tr.starts]], win.actions, dc.DEMO_ADAPTER)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t, data.state[rows, 3], label="recorded state r_x")
        ax.plot(t, data.action[rows, 3], label="recorded action r_x")
        ax.plot(
            tr.frames / 30,
            eef.ctrl_states[..., 3].ravel(),
            ".",
            ms=2,
            label="Ctrl-World conditioning r_x (production conversion)",
        )
        ax.set_xlabel("time [s]")
        ax.set_ylabel("r_x [rad]")
        ax.set_title(f"episode {e}: rotation-vector branches")
        ax.legend(fontsize=7)
        fig.tight_layout()
        paths.append(out / "rotvec_branches.png")
        fig.savefig(paths[-1], dpi=120)
        plt.close(fig)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=DATASET)
    ap.add_argument("--split", type=Path, default=SPLIT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-lag", type=int, default=10)
    ap.add_argument("--no-video", action="store_true", help="skip the ffprobe/ffmpeg checks")
    ap.add_argument("--write-split", action="store_true")
    ap.add_argument("--force", action="store_true", help="with --write-split: replace the file")
    args = ap.parse_args()
    if args.write_split:
        write_split(args.split, args.force)
        return 0

    t0 = time.time()
    data = dd.load_demo_data(args.root)
    video = None if args.no_video else dd.FfmpegVideo()
    layout = dd.check_layout(data, video=video)
    if video is not None:
        layout.facts["ffmpeg"] = dd.FfmpegVideo.version()
    split = dc.load_split(args.split)
    keep: dict = {}
    rep = dc.run_demo_check(data, split, max_lag=args.max_lag, keep=keep)
    print_report(layout, rep)
    for p in write_outputs(args.out, layout, rep, keep, data):
        print(f"wrote {p.relative_to(REPO) if p.is_relative_to(REPO) else p}")
    print(
        f"wrote {args.out / 'report.json'}, {args.out / 'episodes.csv'} ({time.time() - t0:.0f} s)"
    )
    return 0 if layout.ok and rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
