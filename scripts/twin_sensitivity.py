#!/usr/bin/env python3
"""WP 3.4 Part A: sensitivity of the twin to psi; R1 (identifiability table), R2, R6.

    python scripts/twin_sensitivity.py                 # all of Part A, outputs/wp34_62/sensitivity/
    python scripts/twin_sensitivity.py --workers 8     # process pool size (default: CPUs - 2)
    python scripts/twin_sensitivity.py --no-recovery   # sweep, local measure and table only

Runs the plan of ``twin.sensitivity.default_plan`` (``docs/thesis/wp34_62_spec.md`` section 1,
fixed before the first run): the global sweep of the 12 columns on S1-S4, the local measure of the
8 psi columns at the default and at 10 snap-prior draws, the classification (R1), and the
synthetic recovery of the psi columns visible in demos (R2). Prints the wall time of each part
(R6) and a sha256 of all sweep and local arrays, so two runs can be compared bit for bit (C3).
Writes ``report.json``, ``table.md`` and two PNG plots to ``outputs/wp34_62/sensitivity/``
(gitignored). CPU only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import scene as ts  # noqa: E402
from twin import sensitivity as tsens  # noqa: E402

OUT = REPO / "outputs/wp34_62/sensitivity"
DEMO = ("S1", "S2", "S3")


def fmt_value(c: tsens.Column, x: float) -> str:
    if c.unit == "rad":
        return f"{math.degrees(x):.3g} deg"
    return f"{x:.4g} {c.unit}".strip()


def local_summary(plan, local) -> dict:
    names = [c.name for c in local.columns]
    no_snap = [n for n in names if n != "theta_snap"]
    out = {"columns": names, "points": []}
    for i, p in enumerate(local.points):
        demo_cos = local.cosines(i, DEMO)
        out["points"].append(
            {
                "point": "default" if i == 0 else f"draw {i - 1}",
                "theta_snap_deg": math.degrees(p.get("theta_snap", 0.0)),
                "norm_demo": dict(zip(names, map(float, local.norms(i, DEMO)), strict=True)),
                "norm_S4": dict(zip(names, map(float, local.norms(i, ["S4"])), strict=True)),
                "condition_demo": local.condition(i, DEMO),
                "condition_demo_without_theta_snap": local.condition(i, DEMO, no_snap),
                "pairs_cos_ge_0.95_demo": [
                    [names[a], names[b], float(demo_cos[a, b])]
                    for a in range(len(names))
                    for b in range(a + 1, len(names))
                    if abs(demo_cos[a, b]) >= tsens.RULE.cosine
                ],
            }
        )
    return out


def table_md(plan, sweep, table, local_sum) -> str:
    sc = sweep.scenarios
    head = (
        "| Column | Group | Range | "
        + " | ".join(f"{s} max dθ (deg) / base (mm)" for s in sc)
        + " | Verdict | Confounded with |"
    )
    lines = [head, "|" + "---|" * (len(sc) + 5)]
    for c in sweep.columns:
        v = table[c.name]
        cells = [f"{v.lid_dev_deg[s]:.3g} / {v.base_dev_mm[s]:.3g}" for s in sc]
        rng = f"{fmt_value(c, c.lo)} – {fmt_value(c, c.hi)}"
        lines.append(
            f"| {c.name} | {c.group} | {rng} | "
            + " | ".join(cells)
            + f" | {v.visibility} | {', '.join(v.confounded_with) or '–'} |"
        )
    d0 = local_sum["points"][0]
    draws = local_sum["points"][1:]
    lines += [
        "",
        "Local measure, stacked S1-S3 (deg per unit ln p): column norm at the default; median "
        "over the 10 draws",
        "",
        "| Column | Norm, default | Norm, draws (median) | Norm S4, default | Norm S4, draws "
        "(median) |",
        "|---|---|---|---|---|",
    ]
    for n in local_sum["columns"]:
        lines.append(
            f"| {n} | {d0['norm_demo'][n]:.4g} | "
            f"{np.median([p['norm_demo'][n] for p in draws]):.4g} | "
            f"{d0['norm_S4'][n]:.4g} | {np.median([p['norm_S4'][n] for p in draws]):.4g} |"
        )
    conds = [p["condition_demo"] for p in draws]
    lines += [
        "",
        f"Condition number (S1-S3): default {d0['condition_demo']:.4g} "
        f"(without theta_snap {d0['condition_demo_without_theta_snap']:.4g}); draws median "
        f"{np.median(conds):.4g}, range {min(conds):.4g}-{max(conds):.4g}",
    ]
    return "\n".join(lines) + "\n"


def plots(out: Path, sweep, sim, plan) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, s in zip(axes, sweep.scenarios, strict=True):
        ax.plot(np.degrees(sweep.default[s].lid), color="k", lw=1.5, label="default psi")
        ax.set_title(s)
        ax.set_xlabel("frame")
    snap = next(d for d in plan.draws if d["theta_snap"] > 10 * tsens.DEG)
    axes[3].plot(
        np.degrees(sim("S4", snap).lid),
        color="C3",
        label=f"draw, theta_snap {math.degrees(snap['theta_snap']):.1f} deg",
    )
    axes[0].set_ylabel("lid angle (deg)")
    axes[3].legend(fontsize=8)
    fig.tight_layout()
    p = out / "scenarios_lid_angle.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(12, 4))
    names = [c.name for c in sweep.columns]
    w = 0.2
    for k, s in enumerate(sweep.scenarios):
        ax.bar(
            np.arange(len(names)) + (k - 1.5) * w,
            sweep.lid_dev_deg[:, :, k].max(axis=1),
            w,
            label=s,
        )
    ax.axhline(tsens.RULE.lid_deg, color="k", ls="--", lw=1, label="1 deg")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xticks(np.arange(len(names)), names, rotation=30, ha="right")
    ax.set_ylabel("max |dθ| over the sweep (deg)")
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    p = out / "global_sweep_lid.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-recovery", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    t_all = time.perf_counter()
    cfg = ts.load_scene_config()
    plan = tsens.default_plan(cfg)
    timing = {}

    t0 = time.perf_counter()
    scenarios = tsens.build_scenarios(cfg)
    sim = tsens.SceneSimulator(cfg, scenarios)
    timing["scenarios_s"] = time.perf_counter() - t0
    print(f"S4 stops at S1 frame {scenarios['S4'].stop_frame}; {len(scenarios['S4'].q)} frames")

    t0 = time.perf_counter()
    sweep = tsens.global_sweep(
        plan.columns, plan.scenarios, sim, n_points=plan.n_points, workers=args.workers
    )
    timing["global_sweep_s"] = time.perf_counter() - t0
    psi = [c for c in plan.columns if c.name in tsens.PSI]
    t0 = time.perf_counter()
    local = tsens.local_sensitivity(
        psi, plan.scenarios, sim, [{}, *plan.draws], rel_step=plan.rel_step, workers=args.workers
    )
    timing["local_s"] = time.perf_counter() - t0
    table = tsens.classify(sweep, local)
    digest = tsens.digest(sweep, local)
    local_sum = local_summary(plan, local)
    md = table_md(plan, sweep, table, local_sum)
    print(md)
    print(f"C3 digest (sweep + local): {digest}")

    report = {
        "plan": {
            "scenarios": list(plan.scenarios),
            "columns": [vars(c) for c in plan.columns],
            "n_points": plan.n_points,
            "rel_step": plan.rel_step,
            "draw_seed": plan.draw_seed,
            "draws": list(plan.draws),
            "s4_stop_frame": scenarios["S4"].stop_frame,
        },
        "sweep": {
            "points": sweep.points.tolist(),
            "lid_dev_deg": sweep.lid_dev_deg.tolist(),
            "base_dev_mm": (sweep.base_dev * 1e3).tolist(),
            "yaw_dev_deg": sweep.yaw_dev_deg.tolist(),
            "max_force_N": sweep.max_force.tolist(),
            "max_tcp_yield_mm": (sweep.max_yield * 1e3).tolist(),
            "default_final_lid_deg": {
                s: math.degrees(float(o.lid[-1])) for s, o in sweep.default.items()
            },
        },
        "table": {k: vars(v) for k, v in table.items()},
        "local": local_sum,
        "digest": digest,
    }

    visible = [c for c in psi if table[c.name].visibility == "visible in demos"]
    if args.no_recovery:
        report["recovery"] = "not run (--no-recovery)"
    elif not visible:
        report["recovery"] = "skipped: no psi column is visible in demos"
        print(report["recovery"])
    else:
        t0 = time.perf_counter()
        accept = sim.admissible
        targets = tsens.recovery_targets(visible, plan.n_targets, plan.recovery_seed, accept)
        rows = tsens.recover(
            visible,
            DEMO,
            sim,
            targets,
            n_random=plan.n_random,
            seed=plan.recovery_seed + 1,
            workers=args.workers,
            accept=accept,
        )
        timing["recovery_s"] = time.perf_counter() - t0
        report["recovery"] = {
            "columns": [c.name for c in visible],
            "rows": [
                {
                    "target": r.target,
                    "fitted": r.fitted,
                    "max_error_deg": r.max_error_deg,
                    "random_best_deg": r.random_best_deg,
                    "success": r.success,
                    "evaluations": r.evaluations,
                    "relative_error": {
                        k: r.fitted[k] / r.target[k] - 1.0 for k in r.target if r.target[k] != 0.0
                    },
                    "absolute_error": {k: r.fitted[k] - r.target[k] for k in r.target},
                }
                for r in rows
            ],
        }
        for r in report["recovery"]["rows"]:
            print(
                f"R2: max error {r['max_error_deg']:.3f} deg (random search "
                f"{r['random_best_deg']:.3f}); success {r['success']}; relative errors "
                + ", ".join(f"{k} {v:+.3f}" for k, v in r["relative_error"].items())
            )
    timing["total_s"] = time.perf_counter() - t_all
    report["timing_s"] = {k: round(v, 2) for k, v in timing.items()}
    report["workers"] = args.workers
    print("R6 wall time (s):", report["timing_s"], f"with {args.workers} workers")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    (args.out / "table.md").write_text(md)
    if not args.no_plots:
        plots(args.out, sweep, sim, plan)
    print(f"wrote {args.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
