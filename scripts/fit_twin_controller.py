#!/usr/bin/env python3
"""WP 6.2: fit the controller model on the real demos; R3, R4, R5 (``wp34_62_spec.md`` section 2).

    python scripts/fit_twin_controller.py --write-config   # fit, write configs/twin_controller.json
    python scripts/fit_twin_controller.py                  # fit and report only

Fits M0, M1, M2 (``twin.controller``) on the fitting half of ``configs/close_twin_split.json``,
evaluates them on the calibration half (frames [11, L - 3], TCP error FK(q_hat) vs FK(q_meas)),
chooses the model by the rule fixed in the spec (lowest calibration median; a simpler model within
0.05 mm wins) and checks C7. Reports, written to ``outputs/wp34_62/controller/`` (gitignored):

- R3: d and K per model; calibration-half median, p95, max; by frame type (frame 1 of a
  rollout-aligned 64-frame chunk vs the others) and per joint; the fitting half for reference;
  M0 with d = 6 on WP 6.1's frames (its 1.61 mm);
- R4: end to end on the calibration half: recorded actions -> 10-D (WP 6.1's policy windows) ->
  ``ActionsToJoints`` -> the chosen controller (state carried across chunks) vs the measured
  joints; with no controller and with M0 d = 6 for comparison;
- R5 (V29, O36): the chosen model's TCP residual per frame in the WP 6.3 descent segment vs the
  free frames, per episode, with the side-camera onset (``outputs/wp63/episodes.csv``); for
  episodes 4, 14, 24 the residual over the contact frames by eye (WP 2.3 Step 0b) beside the
  twin's yield in its replay of the measured joints (WP 2.3 R1, recomputed here).

Reads the dataset read-only; CPU only; needs torch for R4 (the production conversion).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import controller as tc  # noqa: E402
from twin import demo_data as dd  # noqa: E402
from twin.demo_check import load_split, summarize  # noqa: E402

DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
OUT = REPO / "outputs/wp34_62/controller"
WP63_EPISODES = REPO / "outputs/wp63/episodes.csv"
C7_MEDIAN, C7_P95 = 1.61e-3, 5.0e-3  # m, fixed before the first run (spec section 4)
# WP 2.3 Step 0b (progress.md): first finger-lid contact by eye and the closed lid (lowest frame)
CONTACT_BY_EYE = {4: (120, 219), 14: (78, 155), 24: (124, 193)}
JOINTS = ("pan", "lift", "elbow", "w1", "w2", "w3")
MM = 1e-3


def stats_mm(x) -> dict:
    s = summarize(np.asarray(x) / MM)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}


def error_report(err: tc.TrackingErrors) -> dict:
    return {
        "all_mm": stats_mm(err.pos),
        "first_frame_of_chunk_mm": stats_mm(err.pos[err.first_in_chunk]),
        "other_frames_mm": stats_mm(err.pos[~err.first_in_chunk]),
        "per_joint_deg": {
            j: {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in summarize(np.degrees(err.joint[:, i])).items()
            }
            for i, j in enumerate(JOINTS)
        },
    }


def fit_and_select(data, split) -> tuple[dict, dict, str, dict]:
    t0 = time.perf_counter()
    fits = tc.fit_on_split(data, split)
    fit_s = time.perf_counter() - t0
    cal = tc.episode_joints(data, split.calibration)
    fit_eps = tc.episode_joints(data, split.fit)
    errs = {m: tc.tcp_errors(cal, f.params) for m, f in fits.items()}
    medians = {m: float(np.median(e.pos)) for m, e in errs.items()}
    chosen = tc.select_model(medians)
    r3 = {
        "fit_seconds": round(fit_s, 2),
        "models": {
            m: {
                "delay": f.params.delay,
                "gain": list(f.params.gain),
                "fit_sse_by_delay_rad2": [float(x) for x in f.sse_by_delay],
                "fit_frames": f.n_frames,
                "calibration": error_report(errs[m]),
                "fitting_half": error_report(tc.tcp_errors(fit_eps, f.params)),
            }
            for m, f in fits.items()
        },
        "calibration_median_mm": {m: round(v / MM, 4) for m, v in medians.items()},
        "chosen": chosen,
        "m0_d6_wp61_frames_mm": stats_mm(
            tc.tcp_errors(cal, tc.ControllerParams("M0", 6, (1.0,) * 6), start=7).pos
        ),
    }
    pos = errs[chosen].pos
    c7 = {
        "median_mm": round(float(np.median(pos)) / MM, 4),
        "p95_mm": round(float(np.percentile(pos, 95)) / MM, 4),
        "max_mm": round(float(pos.max()) / MM, 4),
        "median_threshold_mm": C7_MEDIAN / MM,
        "p95_threshold_mm": C7_P95 / MM,
    }
    c7["passed"] = bool(np.median(pos) <= C7_MEDIAN and np.percentile(pos, 95) <= C7_P95)
    return fits, r3, chosen, c7


def config_doc(fits, r3, chosen, split) -> dict:
    return {
        "schema_version": 1,
        "name": "WP 6.2 controller model (delay + first-order lag) for the close-laptop demos",
        "doc": "twin.controller.load_controller_params() returns the chosen model; written by "
        "scripts/fit_twin_controller.py --write-config, never by hand (the C7 test compares it "
        "with a fresh fit).",
        "model_family": "q_hat(t) = q_hat(t-1) + K (q_cmd(t-d) - q_hat(t-1)) for t > d, q_hat(t) "
        "= q0 for t <= d; per 30 Hz frame, K per joint (wp34_62_spec.md section 2.1). M0: K = 1; "
        "M1: one shared K; M2: K per joint",
        "source": "data: laptop_data/dataset/close_desktop_lerobot_joint_3cam, joint backup "
        "(commanded = action, measured = observation.state); fit by least squares on the joints "
        "(grid over d, grid then golden-section search over K)",
        "split": "configs/close_twin_split.json (seed 20261201, O25 (a)); fitted on the fitting "
        "half, evaluated on the calibration half",
        "fit_episodes": list(split.fit),
        "evaluation_episodes": list(split.calibration),
        "frames": "per episode t in [11, L-3]: after the largest delay; frame 0 and the last two "
        "frames are home rows (twin.controller.EVAL_START)",
        "error_measure": "TCP position error between FK(q_hat) and FK(q_meas) (WP 6.1's)",
        "selection_rule": "lowest calibration-half median; a simpler model (M0 < M1 < M2) wins "
        "within 0.05 mm of the best (fixed 2 Dec, before the run)",
        "date": datetime.date.today().isoformat(),
        "chosen": chosen,
        "models": {
            m: {
                "delay": f.params.delay,
                "delay_unit": "frames at 30 Hz",
                "gain": list(f.params.gain),
                "calibration_median_mm": r3["calibration_median_mm"][m],
                "calibration_p95_mm": r3["models"][m]["calibration"]["all_mm"]["p95"],
                "calibration_max_mm": r3["models"][m]["calibration"]["all_mm"]["max"],
            }
            for m, f in fits.items()
        },
    }


# --- R4: end to end --------------------------------------------------------------------------


def end_to_end(data, episodes, params_by_label: dict) -> dict:
    """Recorded actions -> 10-D -> ActionsToJoints -> controller vs measured, per label."""
    from twin.demo_check import track_episode

    out = {label: {"ids": [], "frames": [], "qh": [], "qm": []} for label in params_by_label}
    for e in episodes:
        tr = track_episode(data, e)
        if not len(tr.starts):
            continue
        rows = data.rows(e)
        q_meas = data.joint_state[rows, :6]
        keep = tc.eval_mask(len(rows))[tr.frames]
        for label, params in params_by_label.items():
            if params is None:
                q_hat = tr.q_twin
            else:
                model = tc.ControllerModel.from_params(params)
                model.reset(q_meas[0])
                q_hat = np.vstack(
                    [model.step(tr.q_twin[i : i + 64]) for i in range(0, len(tr.q_twin), 64)]
                )
            o = out[label]
            o["ids"].append(np.full(int(keep.sum()), e))
            o["frames"].append(tr.frames[keep])
            o["qh"].append(q_hat[keep])
            o["qm"].append(q_meas[tr.frames[keep]])
    return {
        label: error_report(
            tc.errors_from(
                np.concatenate(o["ids"]),
                np.concatenate(o["frames"]),
                np.vstack(o["qh"]),
                np.vstack(o["qm"]),
            )
        )
        for label, o in out.items()
    }


# --- R5: residual in the descent and at contact -----------------------------------------------


def _onsets() -> dict[int, float]:
    if not WP63_EPISODES.exists():
        return {}
    with WP63_EPISODES.open() as f:
        return {
            int(r["episode"]): (float(r["onset_frame"]) if r["onset_frame"] else math.nan)
            for r in csv.DictReader(f)
        }


def residuals(data, params, split) -> tuple[list[dict], dict]:
    from twin import lid_descent as ld

    onsets = _onsets()
    rows_out, per_ep = [], {}
    for e in data.episode_ids():
        ep = tc.episode_joints(data, [e])[0]
        err = tc.tcp_errors([ep], params)
        per_ep[e] = err
        path = ld.tcp_path(data, e)
        seg = ld.detect_descent(path.frames, path.p, path.tool_z)
        row = {
            "episode": e,
            "half": split.half_of(e),
            "descent_found": bool(seg.found),
            "onset_frame": onsets.get(e, math.nan),
        }
        if seg.found:
            desc = (err.frame >= seg.start_frame) & (err.frame <= seg.end_frame)
            free = ~desc
            i_max = int(np.argmax(np.where(desc, err.pos, -np.inf)))
            row.update(
                {
                    "descent_start": int(seg.start_frame),
                    "descent_end": int(seg.end_frame),
                    "descent_median_mm": round(float(np.median(err.pos[desc])) / MM, 4),
                    "descent_p95_mm": round(float(np.percentile(err.pos[desc], 95)) / MM, 4),
                    "descent_max_mm": round(float(err.pos[desc].max()) / MM, 4),
                    "descent_max_frame": int(err.frame[i_max]),
                    "free_median_mm": round(float(np.median(err.pos[free])) / MM, 4),
                    "free_p95_mm": round(float(np.percentile(err.pos[free], 95)) / MM, 4),
                    "free_max_mm": round(float(err.pos[free].max()) / MM, 4),
                }
            )
        rows_out.append(row)
    return rows_out, per_ep


def contact_vs_twin(data, per_ep) -> dict:
    """Episodes 4, 14, 24: the real arm's residual over the contact frames vs the twin's yield."""
    from twin import scene as ts
    from twin.robot import fk

    cfg = ts.load_scene_config()
    out = {}
    for e, (c0, c1) in CONTACT_BY_EYE.items():
        err = per_ep[e]
        contact = (err.frame >= c0) & (err.frame <= c1)
        before = err.frame < c0
        rep = ts.replay_measured_joints(cfg, data, e)
        r = rep.rollout
        yield_ = np.linalg.norm(r.tcp - fk(rep.q_targets)[:, :3, 3], axis=1)
        tc_ = r.contact_finger_lid
        out[e] = {
            "contact_frames_by_eye": [c0, c1],
            "real_residual_contact_median_mm": round(float(np.median(err.pos[contact])) / MM, 4),
            "real_residual_contact_max_mm": round(float(err.pos[contact].max()) / MM, 4),
            "real_residual_before_contact_median_mm": round(
                float(np.median(err.pos[before])) / MM, 4
            ),
            "twin_yield_contact_median_mm": round(float(np.median(yield_[tc_])) / MM, 4),
            "twin_yield_contact_max_mm": round(float(yield_[tc_].max()) / MM, 4),
            "twin_force_max_N": round(float(r.finger_lid_force.max()), 1),
            "twin_contact_frames": int(tc_.sum()),
        }
    return out


def plots(out: Path, per_ep, r5_rows) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {r["episode"]: r for r in r5_rows}
    paths = []
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharey=True)
    for ax, (e, (c0, c1)) in zip(axes, CONTACT_BY_EYE.items(), strict=True):
        err = per_ep[e]
        ax.plot(err.frame, err.pos / MM, lw=1, color="0.2", label="TCP residual (chosen model)")
        r = rows[e]
        if r.get("descent_found"):
            ax.axvspan(
                r["descent_start"],
                r["descent_end"],
                color="C0",
                alpha=0.12,
                label="WP 6.3 descent segment",
            )
        ax.axvspan(c0, c1, color="C3", alpha=0.12, label="contact by eye -> closed lid")
        if np.isfinite(r["onset_frame"]):
            ax.axvline(r["onset_frame"], color="C2", ls="--", label="side-camera onset")
        ax.set_title(f"episode {e}")
        ax.set_ylabel("mm")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[-1].set_xlabel("frame")
    fig.tight_layout()
    p = out / "r5_residual_eps_4_14_24.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--write-config", action="store_true", help="write configs/twin_controller.json"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-r4", action="store_true", help="skip R4 (needs torch, about 1 min)")
    args = ap.parse_args()
    t0 = time.perf_counter()
    data = dd.load_demo_data(DATASET)
    split = load_split(SPLIT)
    fits, r3, chosen, c7 = fit_and_select(data, split)
    fitted = {m: (v["delay"], [round(k, 4) for k in v["gain"]]) for m, v in r3["models"].items()}
    print("R3 fits:", fitted)
    print("R3 calibration medians (mm):", r3["calibration_median_mm"], "chosen:", chosen)
    print("C7:", c7)
    if args.write_config:
        tc.CONFIG_PATH.write_text(json.dumps(config_doc(fits, r3, chosen, split), indent=1) + "\n")
        print(f"wrote {tc.CONFIG_PATH.relative_to(REPO)}")
    report = {"r3": r3, "c7": c7}
    if not args.no_r4:
        report["r4"] = end_to_end(
            data,
            split.calibration,
            {
                f"chosen {chosen}": fits[chosen].params,
                "no controller": None,
                "M0 d=6": tc.ControllerParams("M0", 6, (1.0,) * 6),
            },
        )
        print("R4:", {k: v["all_mm"] for k, v in report["r4"].items()})
    r5_rows, per_ep = residuals(data, fits[chosen].params, split)
    report["r5_episodes"] = r5_rows
    report["r5_contact"] = contact_vs_twin(data, per_ep)
    found = [r for r in r5_rows if r["descent_found"]]
    descent = [r["descent_median_mm"] for r in found]
    free = [r["free_median_mm"] for r in found]
    report["r5_summary"] = {
        "episodes_with_descent": len(found),
        "descent_median_of_medians_mm": round(float(np.median(descent)), 4),
        "free_median_of_medians_mm": round(float(np.median(free)), 4),
        "episodes_descent_median_above_free": int(
            sum(r["descent_median_mm"] > r["free_median_mm"] for r in found)
        ),
    }
    print("R5 summary:", report["r5_summary"])
    print("R5 contact:", report["r5_contact"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    paths = plots(args.out, per_ep, r5_rows)
    print(
        f"wrote {args.out.relative_to(REPO) / 'report.json'} and {len(paths)} plot(s); "
        f"{time.perf_counter() - t0:.1f} s"
    )
    return 0 if c7["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
