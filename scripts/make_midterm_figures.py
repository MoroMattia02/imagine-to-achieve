#!/usr/bin/env python3
"""Figures for the midterm talk (17 Dec 2026): PNG and PDF in ``outputs/midterm/`` (local).

    export MUJOCO_GL=egl
    python scripts/make_midterm_figures.py                   # all figures and README.md
    python scripts/make_midterm_figures.py controller ...    # some of them, README.md unchanged

Every number comes from a report file of a finished WP, or is recomputed from data on disk
(``controller``: WP 6.2's R4, a few seconds; ``camera_fit``: B2's distances). Nothing is fitted,
segmented or simulated again. ``STATED`` holds the numbers of ``docs/thesis/progress.md``: one that
differs stops the script. A figure whose files are missing is skipped, and README.md says why.

**Privacy.** Real frames come from the main camera only, and only those named in ``CHECKED``, which
were looked at for people. Nothing is taken from the side camera's video or the other tasks.

Figures are 13.33 inches wide (a 16:9 slide), with no title and no text under 14 pt; ``save``
checks the last. Colours: pairs that colour-blind readers can tell apart; red only for a failure,
which is always also written out.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

OUT = REPO / "outputs/midterm"
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
CONTROLLER = REPO / "outputs/wp34_62/controller/report.json"
SENSITIVITY = REPO / "outputs/wp34_62/sensitivity/report.json"
SAM3 = REPO / "laptop_data/other/sam3_masks/full"
FIRST_FRAMES = REPO / "laptop_data/other/g1_first_frames/laptop"
FIT = REPO / "laptop_data/other/camera_fit"
VIDEOS = REPO / "outputs/videos"

WIDTH = 13.33  # inches
MIN_FONT = 14  # points
BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
GREY, INK, INK2, GRID, AXIS = "#a6a6a6", "#191919", "#595959", "#e7e7e7", "#c2c2c2"
MAIN = "d405_0_rgb"
ON_WHITE = {"facecolor": "white", "edgecolor": "none", "pad": 3}  # text over gridlines

# Real main-camera frames looked at for people (11 Dec): nobody visible.
CHECKED = {
    "first frame, episode 6",
    "episode 3, frame 86",
    "video, episode 4, frame 60",
    "video, episode 4, frame 120",
    "video, episode 4, frame 223",
}

# The numbers of progress.md: value and the decimals printed there.
STATED = {
    "controller": {  # WP 3.4 + 6.2, R4 (calibration half, end to end): median, p95 in mm
        "no controller": ((11.8, 1), (24.3, 1)),
        "M0 d=6": ((1.48, 2), (4.91, 2)),
        "chosen M1": ((0.566, 3), (1.96, 2)),
    },
    "controller_frames": 4984,
    "identifiability": {  # R1: the largest lid-angle change in S1-S3, degrees; visible or not
        "hinge_frictionloss": (2.28, 2, True),
        "hinge_damping": (0.49, 2, False),
        "mu_finger_lid": (3.61, 2, True),
        "mu_base_table": (0.26, 2, False),
        "lid_mass": (0.30, 2, False),
        "lid_com_fraction": (0.19, 2, False),
        "base_mass": (0.15, 2, False),
        "theta_snap": (19.8, 1, True),
        "theta0": (6.57, 2, True),
        "hinge_setback": (2.10, 2, True),
        "hinge_height": (4.05, 2, True),
        "laptop_yaw": (0.12, 2, False),
    },
    "sam3": {  # WP 4.3, S5 and R5: frames that pass, of 37
        "d405_0_rgb/robot": 37,
        "d405_0_rgb/laptop": 25,
        "d405_1_rgb/robot": 37,
        "d405_1_rgb/laptop": 37,
        "d405_1_rgb/lid": 37,
    },
    "b1": ((0.891, 3), (0.906, 3)),  # WP 3.3: median IoU, held-out and fit set
    "b2": (0.36, 0.57, 0.39, 0.52, 0.68, 0.40, 0.73, 1.06, 1.51, 1.61),  # px
}


class Mismatch(RuntimeError):
    """A number differs from the one in progress.md."""


def check(what: str, value: float, stated: float, decimals: int = 0) -> None:
    if abs(value - stated) > 0.5 * 10.0**-decimals + 1e-9:
        raise Mismatch(f"{what}: {value:.5g} here, {stated} in progress.md")


@dataclass
class Note:
    """One figure's entry in README.md."""

    shows: str
    sources: list[str]
    numbers: list[str]


def checked(frame: str) -> None:
    if frame not in CHECKED:
        raise RuntimeError(f"{frame}: not checked for people, so not used")


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans", "DejaVu Sans"],
            "font.size": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def save(fig, name: str) -> None:
    small = {
        t.get_text()
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT
    }
    if small:
        raise RuntimeError(f"{name}: text under {MIN_FONT} pt: {sorted(small)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def image_axes(fig, box, image):
    ax = fig.add_axes(box)
    ax.imshow(image, interpolation="lanczos")
    ax.set_axis_off()
    return ax


def outline(ax, mask, color, width, *, casing=0.0):
    effects = [pe.withStroke(linewidth=width + casing, foreground="white")] if casing else None
    c = ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=[width])
    if effects:
        c.set_path_effects(effects)


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


# --- controller -------------------------------------------------------------------------------

CONTROLLER_STYLE = {  # report key: legend, tick label, colour
    "no controller": ("commands as they are", "commands\nas they are", ORANGE),
    "M0 d=6": ("commands shifted 6 frames", "shifted\n6 frames", GREEN),
    "chosen M1": ("controller model M1", "model\nM1", BLUE),
}


def controller_errors() -> tuple[dict, dict]:
    """R4 of WP 6.2 again: per method, episode -> (frames, TCP error in mm)."""
    from twin import controller as tc
    from twin import demo_data as dd
    from twin.demo_check import load_split, track_episode

    data, split = dd.load_demo_data(DATASET), load_split(SPLIT)
    params = {
        "no controller": None,
        "M0 d=6": tc.ControllerParams("M0", 6, (1.0,) * 6),
        "chosen M1": tc.load_controller_params(),
    }
    out = {k: {} for k in params}
    for e in split.calibration:
        tr = track_episode(data, e)
        rows = data.rows(e)
        q_meas = data.joint_state[rows, :6]
        keep = tc.eval_mask(len(rows))[tr.frames]
        f = tr.frames[keep]
        for k, p in params.items():
            q = tr.q_twin
            if p is not None:
                model = tc.ControllerModel.from_params(p)
                model.reset(q_meas[0])
                q = np.vstack([model.step(q[i : i + 64]) for i in range(0, len(q), 64)])
            err = tc.errors_from(np.full(len(f), e), f, q[keep], q_meas[f])
            out[k][e] = (f, err.pos * 1e3)
    stats = {}
    for k, per_ep in out.items():
        x = np.concatenate([v[1] for v in per_ep.values()])
        stats[k] = (float(np.median(x)), float(np.percentile(x, 95)), len(x))
    return out, stats


def controller() -> Note:
    report = json.loads(CONTROLLER.read_text())["r4"]
    errors, stats = controller_errors()
    for k, (median, p95, n) in stats.items():
        stored = report[k]["all_mm"]
        for what, value, saved, (stated, dec) in (
            ("median", median, stored["median"], STATED["controller"][k][0]),
            ("p95", p95, stored["p95"], STATED["controller"][k][1]),
        ):
            check(f"controller, {k}, {what}", saved, stated, dec)
            check(f"controller, {k}, {what}, recomputed", value, saved, 4)
        check(f"controller, {k}, frames", n, STATED["controller_frames"])

    # the typical episode: medians closest to the pooled ones, over the three predictions
    def distance(e):
        return sum(abs(np.log(np.median(errors[k][e][1]) / stats[k][0])) for k in stats)

    episode = min(errors["chosen M1"], key=distance)

    fig = plt.figure(figsize=(WIDTH, 5.6))
    grid = fig.add_gridspec(
        1, 2, width_ratios=[1.75, 1], left=0.075, right=0.985, top=0.885, bottom=0.17, wspace=0.07
    )
    ax = fig.add_subplot(grid[0])
    bx = fig.add_subplot(grid[1], sharey=ax)
    for i, (k, (label, _, color)) in enumerate(CONTROLLER_STYLE.items()):
        frames, err = errors[k][episode]
        ax.plot(frames / 30, err, color=color, lw=2.2, label=label)
        median, p95, _ = stats[k]
        bx.plot([i, i], [median, p95], color=color, lw=3, solid_capstyle="butt")
        bx.plot(i, median, "o", color=color, ms=13)
        bx.plot(i, p95, "o", color=color, ms=13, mfc="white", mew=2.5)
        for y, bold in ((median, True), (p95, False)):
            bx.annotate(
                f"{y:.1f}" if y >= 10 else f"{y:.2f}",
                (i, y),
                xytext=(13, 0),
                textcoords="offset points",
                va="center",
                fontsize=17,
                fontweight="bold" if bold else "normal",
            )
    ax.set_yscale("log")
    ax.set_ylim(0.04, 60)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(0, None)
    ax.set_ylabel("TCP position error (mm)")
    ax.set_xlabel("time in the episode (s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.065, 1.0),
               ncol=3, columnspacing=1.4, handlelength=1.4)  # fmt: skip
    bx.set_xlim(-0.45, 2.75)
    bx.set_xticks(range(3), [s[1] for s in CONTROLLER_STYLE.values()])
    bx.tick_params(axis="y", labelleft=False, length=0, which="both")
    bx.spines["left"].set_visible(False)
    for a in (ax, bx):
        a.grid(axis="y")
    bx.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=11, color=INK2, label="median"),
            Line2D([], [], ls="", marker="o", ms=11, color=INK2, mfc="white", mew=2, label="p95"),
        ],
        loc="lower left",
        handletextpad=0.1,
    )
    save(fig, "controller")
    med = {k: float(np.median(errors[k][episode][1])) for k in stats}
    return Note(
        "How far three predictions of the arm's motion are from the measured arm: the commands as "
        f"they are, the commands 6 frames later, and the fitted model M1. Left: episode {episode}; "
        "right: all 20 calibration-half episodes (none used in the fit). The error axis is "
        "logarithmic.",
        [
            f"`{rel(CONTROLLER)}`, entry `r4` (WP 3.4 + 6.2, R4); the per-frame errors are "
            f"recomputed from `{rel(DATASET)}` and give the report's numbers to 4 decimals",
        ],
        [
            "Median (p95) over the calibration half, 4,984 frames: commands 11.8 mm (24.3), "
            "shifted 6 frames 1.48 mm (4.91), M1 0.57 mm (1.96).",
            f"Episode {episode} alone, medians: {med['no controller']:.1f}, {med['M0 d=6']:.2f} "
            f"and {med['chosen M1']:.2f} mm. Chosen by rule: the calibration episode whose "
            "medians are closest to the whole half's.",
            "**1.48, not 1.61 mm, for the shift.** 1.61 mm is WP 6.1's number: the recorded "
            "commands on other frames. 11.8 and 0.57 mm come from R4 (the actions through the "
            "policy's format and the twin's inverse kinematics), where the shift gives 1.48 mm.",
            "M1: 2 frames of delay, then each frame closes 22 % of the remaining gap.",
        ],
    )


# --- identifiability --------------------------------------------------------------------------

PARAMETERS = {  # report key: label, swept range
    "theta_snap": ("snap-shut angle", "0 to 20°"),
    "theta0": ("starting lid angle", "±5°"),
    "hinge_height": ("hinge height", "±1 cm"),
    "mu_finger_lid": ("finger–lid friction", "0.2 to 1.0"),
    "hinge_frictionloss": ("hinge friction", "0.53 to 2.65 N m"),
    "hinge_setback": ("hinge setback", "±1 cm"),
    "hinge_damping": ("hinge damping", "0.01 to 1 N m s/rad"),
    "lid_mass": ("lid mass", "0.35 to 0.65 kg"),
    "mu_base_table": ("base–table friction", "0.3 to 0.9"),
    "lid_com_fraction": ("lid centre of mass", "0.4 to 0.6"),
    "base_mass": ("base mass", "1.5 to 3 kg"),
    "laptop_yaw": ("laptop yaw", "±10°"),
}


def identifiability() -> Note:
    table = json.loads(SENSITIVITY.read_text())["table"]
    if set(table) != set(PARAMETERS):
        raise Mismatch(f"identifiability: parameters {sorted(table)}")
    rows = []
    for key, entry in table.items():
        value = max(entry["lid_dev_deg"][s] for s in ("S1", "S2", "S3"))
        stated, decimals, visible = STATED["identifiability"][key]
        check(f"identifiability, {key}", value, stated, decimals)
        if (entry["visibility"] == "visible in demos") != visible or (value >= 1.0) != visible:
            raise Mismatch(f"identifiability, {key}: {entry['visibility']}, {value:.3g} deg")
        rows.append((value, key, visible))
    rows.sort(reverse=True)
    n_visible = sum(v for _, _, v in rows)

    fig, ax = plt.subplots(figsize=(WIDTH, 6.2))
    fig.subplots_adjust(left=0.335, right=0.97, top=0.925, bottom=0.135)
    for i, (value, key, visible) in enumerate(rows):
        y = i + (0.35 if not visible else 0.0)  # a gap between the two groups
        ax.barh(y, value, height=0.66, color=BLUE if visible else GREY)
        ax.text(
            max(value, 1.0 if not visible else 0.0) + 0.2,
            y,
            f"{value:.1f}°" if value >= 10 else f"{value:.2f}°",
            va="center",
            fontsize=16,
        )
        name, span = PARAMETERS[key]
        ax.text(-0.505, y, name, transform=ax.get_yaxis_transform(), va="center", fontsize=16)
        ax.text(-0.015, y, span, transform=ax.get_yaxis_transform(), va="center", ha="right",
                fontsize=14, color=INK2)  # fmt: skip
    ax.axvline(1.0, color=INK, lw=1.8, ls=(0, (4, 2)))
    ax.annotate("1° threshold", (1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                textcoords="offset points", fontsize=15)  # fmt: skip
    ax.set_ylim(len(rows) - 0.15, -0.6)
    ax.set_yticks([])
    ax.set_xlim(0, 21.5)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("largest lid-angle change over the parameter's range (degrees)")
    ax.grid(axis="x")
    ax.spines["left"].set_color(AXIS)
    for y, text, color in (
        ((n_visible - 1) / 2 + 0.5, "visible in the demos", BLUE),
        ((n_visible + len(rows) - 1) / 2 + 0.35, "invisible", GREY),
    ):
        ax.plot(12.3, y, "s", color=color, ms=15)
        ax.text(12.9, y, text, va="center", fontsize=20, fontweight="bold", bbox=ON_WHITE)
    save(fig, "identifiability")
    return Note(
        "How much each of the twin's unknown parameters can change the lid's motion in "
        "demonstration-like closings: six move it by at least 1° and can be fitted from demos, "
        "six cannot. The grey text is the range each was varied over.",
        [f"`{rel(SENSITIVITY)}`, entry `table` (WP 3.4, R1): the maximum over scenarios S1-S3"],
        [
            "Visible: snap-shut angle 19.8°, starting lid angle 6.57°, hinge height 4.05°, "
            "finger–lid friction 3.61°, hinge friction 2.28°, hinge setback 2.10°.",
            "Invisible: hinge damping 0.49°, lid mass 0.30°, base–table friction 0.26°, lid "
            "centre of mass 0.19°, base mass 0.15°, laptop yaw 0.12°.",
            "Of the proposal's four main parameters, two are invisible: hinge damping and "
            "base–table friction (O37).",
            "The bars leave out S4, the push stopped half-way, which no demo contains. There "
            "hinge friction alone reaches 9.56°.",
            "1° is provisional.",
        ],
    )


# --- SAM 3 ------------------------------------------------------------------------------------


def sam3_coverage() -> Note:
    report = json.loads((SAM3 / "report.json").read_text())
    n = {k: (v["n_right"], v["n_frames"]) for k, v in report["s5"]["parts"].items()}
    n["d405_1_rgb/lid"] = (report["r5"]["side_lid_right"], report["r5"]["side_frames"])
    for key, stated in STATED["sam3"].items():
        check(f"sam3, {key}", n[key][0], stated)
        check(f"sam3, {key}, frames", n[key][1], 37)

    fig, ax = plt.subplots(figsize=(WIDTH, 5.2))
    fig.subplots_adjust(left=0.225, right=0.985, top=0.9, bottom=0.17)
    for j, (camera, name) in enumerate(((MAIN, "Main\ncamera"), ("d405_1_rgb", "Side\ncamera"))):
        ax.text(-0.275, 3.6 * j + 1, name, transform=ax.get_yaxis_transform(), va="center",
                fontsize=19, fontweight="bold")  # fmt: skip
        for i, part in enumerate(("robot", "laptop", "lid")):
            y = 3.6 * j + i
            ax.text(-0.012, y, part, transform=ax.get_yaxis_transform(), va="center", ha="right",
                    fontsize=18)  # fmt: skip
            if f"{camera}/{part}" not in n:
                ax.text(1.0, y, "not searched for: this camera sees the lid edge-on", va="center",
                        color=INK2, fontsize=16, bbox=ON_WHITE)  # fmt: skip
                continue
            right, total = n[f"{camera}/{part}"]
            share, ok = 100 * right / total, right / total >= 0.9
            ax.barh(y, share, height=0.7, color=BLUE if ok else RED)
            ax.text(101, y, f"{right} of {total}", va="center", fontsize=17)
            if part == "lid":
                ax.text(88.5, y, "reported only", va="center", ha="right", fontsize=15,
                        color="white")  # fmt: skip
            if not ok:
                ax.text(share - 1.5, y, f"{share:.0f} %", va="center", ha="right", fontsize=17,
                        color="white", fontweight="bold")  # fmt: skip
                ax.text(share + 1.2, y, "FAILS", va="center", fontsize=18, fontweight="bold")
    ax.axvline(90, color=INK, lw=1.8, ls=(0, (4, 2)))
    ax.annotate("required: 90 %", (90, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=16)  # fmt: skip
    ax.set_ylim(6.15, -0.6)
    ax.set_yticks([])
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("share of the 37 first frames that pass (%)", x=0.45)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.grid(axis="x")
    save(fig, "sam3_coverage")
    return Note(
        "In how many of the 37 first frames SAM 3 finds each part as required. Everything passes "
        "except the laptop on the main camera.",
        [f"`{rel(SAM3 / 'report.json')}`, entries `s5` and `r5` (WP 4.3)"],
        [
            "Main camera: robot 37 of 37, **laptop 25 of 37 (67.6 %), fails the 90 % line** "
            "(at least 34 of 37).",
            "Side camera: robot, laptop and lid 37 of 37 each. The lid is reported only: the "
            "90 % criterion (S5) covers robot and laptop.",
            "The 12 failures: 10 frames return the laptop and a piece of it, 2 return no laptop "
            "(episodes 31 and 37). Accepted as failed, not retuned (O44).",
            "37 = the 40 episodes without the 3 used to choose the prompts. On the side camera "
            "SAM 3 finds only the gripper and wrist at these frames; that counts as finding the "
            "robot.",
        ],
    )


def sam3_example() -> Note:
    episode = 6
    checked(f"first frame, episode {episode}")
    frame = plt.imread(FIRST_FRAMES / f"ep{episode:03d}_{MAIN}.png")[..., :3]
    index = json.loads((SAM3 / "masks/index.json").read_text())["images"]
    entry = next(e for e in index if e["image_id"] == f"laptop/ep{episode:03d}/{MAIN}/f0")
    if entry["flags"]:
        raise RuntimeError(f"episode {episode}: flags {entry['flags']}")
    with np.load(SAM3 / "masks" / entry["file"]) as z:
        masks = {p: z[p] for p in ("laptop", "robot")}
    colors = {"robot": ORANGE, "laptop": "#6a4ce2"}
    tinted = frame.astype(float).copy()
    for part, m in masks.items():
        tinted[m] = 0.5 * tinted[m] + 0.5 * np.array(matplotlib.colors.to_rgb(colors[part]))

    gap = 0.006
    w = (1 - gap) / 2
    height = w * WIDTH * 3 / 4
    fig = plt.figure(figsize=(WIDTH, height + 0.5))
    h = height / (height + 0.5)
    image_axes(fig, [0, 1 - h, w, h], frame)
    ax = image_axes(fig, [w + gap, 1 - h, w, h], np.clip(tinted, 0, 1))
    for part, m in masks.items():
        outline(ax, m, colors[part], 2.5, casing=1.5)
    y = 0.25 / (height + 0.5)
    fig.text(0.004, y, "main camera, first frame", fontsize=17, va="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[p]) for p in ("robot", "laptop")]
    fig.legend(handles, ["SAM 3: robot", "SAM 3: laptop"], loc="center left", ncol=2, fontsize=17,
               bbox_to_anchor=(w + gap - 0.008, y), handlelength=1.1)  # fmt: skip
    save(fig, "sam3_example")
    s = entry["scores"]
    return Note(
        f"The main camera's first frame of episode {episode}, as recorded and with SAM 3's robot "
        "and laptop masks.",
        [
            f"`{rel(FIRST_FRAMES)}/ep{episode:03d}_{MAIN}.png`",
            f"`{rel(SAM3 / 'masks' / entry['file'])}`",
        ],
        [
            f"SAM 3's scores: robot {s['robot']:.2f}, laptop {s['laptop']:.2f}. This is one of "
            "the 25 main-camera frames that pass.",
            "Nobody is visible (checked by eye, 11 Dec).",
        ],
    )


# --- camera fit -------------------------------------------------------------------------------


def fit_overlay(params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame, SAM 3's mask and the fitted twin's mask of the WP 3.3 overlay (episode 3, frame 86).

    The two masks' edges must be the stored overlay's coloured pixels exactly.
    """
    from twin import camera_fit as cf

    stored = plt.imread(FIT / "midterm/main_ep003_f86_fit_not_accepted.png")[..., :3]
    frame = plt.imread(FIT / f"step0b_run2/frames/ep003_{MAIN}_f86.png")[..., :3]
    with np.load(FIT / f"sets_{MAIN}.npz") as z:
        k = z["frames_held_out"].tolist().index([3, 86])
        seen, q = z["masks_held_out"][k], z["q_held_out"][k]
    with cf.SilhouetteRenderer(MAIN, cf.ROBOT_LINKS_SEEN[MAIN], q) as r:
        twin = r.masks(params)[0]
    again = frame.copy()
    for m, color in ((seen, (1, 0, 0)), (twin, (0, 1, 0))):
        inner = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
        again[m & ~inner] = color
    if not np.array_equal(again, stored):
        raise Mismatch(f"camera_fit: {np.any(again != stored, -1).sum()} px off the overlay")
    return frame, seen, twin


def camera_fit() -> Note:
    from twin import camera_fit as cf
    from twin.scene import LaptopGeometry, load_scene_config

    checked("episode 3, frame 86")
    fits = json.loads((FIT / f"part_b/{MAIN}.json").read_text())
    main = next(r for r in fits if r["init"] is None)
    ious = np.array(main["ious_held_out"])
    for what, x, (stated, dec) in zip(
        ("held-out", "fit set"), (ious, main["ious"]), STATED["b1"], strict=True
    ):
        check(f"B1, {what}", float(np.median(x)), stated, dec)

    def params(r):
        p = r["params"]
        return cf.CameraParams(np.array(p["T_WC"]), p["f"], p["cx"], p["cy"])

    points = cf.workspace_grid(LaptopGeometry.from_config(load_scene_config()))
    best = min(fits, key=lambda r: r["loss"])
    px = {
        str(r["init"]): float(np.median(cf.reprojection(params(best), params(r), points)))
        for r in fits
        if r is not best
    }
    b2 = np.sort(list(px.values()))
    for value, stated in zip(b2, sorted(STATED["b2"]), strict=True):
        check("B2", value, stated, 2)
    frame, seen, twin = fit_overlay(params(main))
    shown = float(np.count_nonzero(seen & twin) / np.count_nonzero(seen | twin))
    order = np.argsort(-ious)
    k = int(np.argmin(np.abs(ious[order] - shown)))

    fig = plt.figure(figsize=(WIDTH, 5.75))
    ax = image_axes(fig, [0.0, 0.095, 0.5205, 0.905], frame)
    outline(ax, seen, ORANGE, 4.2)
    outline(ax, twin, BLUE, 1.9)
    handles = [
        Line2D([], [], color=ORANGE, lw=4.2, label="SAM 3 mask"),
        Line2D([], [], color=BLUE, lw=1.9, label="twin, fitted camera (not accepted)"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.005, -0.012), ncol=2)
    grid = fig.add_gridspec(2, 1, left=0.615, right=0.985, top=0.975, bottom=0.125, hspace=0.5)

    ax = fig.add_subplot(grid[0])
    x = np.arange(1, len(ious) + 1)
    ax.axhline(0.85, color=INK, lw=1.8, ls=(0, (4, 2)))
    ax.plot(x, ious[order], "o", color=BLUE, ms=10)
    ax.plot(x[k], ious[order][k], "o", color=BLUE, ms=10, mec=INK, mew=2.2)
    ax.annotate("shown left", (x[k], ious[order][k]), xytext=(-8, 11), textcoords="offset points",
                fontsize=14)  # fmt: skip
    ax.text(0.45, 0.842, "median at least 0.85", va="top", fontsize=14)
    ax.text(16.6, 0.935, f"median {np.median(ious):.3f}", ha="right", fontsize=15,
            fontweight="bold")  # fmt: skip
    ax.set_ylim(0.74, 0.975)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95])
    ax.set_xlim(0.2, 16.8)
    ax.set_xticks([])
    ax.set_xlabel("16 held-out frames, best to worst")
    ax.set_ylabel("IoU")
    ax.grid(axis="y")

    ax = fig.add_subplot(grid[1])
    bad = b2 > 1.0
    x = np.arange(1, len(b2) + 1)
    ax.axhline(1.0, color=INK, lw=1.8, ls=(0, (4, 2)))
    ax.plot(x[~bad], b2[~bad], "o", color=BLUE, ms=10)
    ax.plot(x[bad], b2[bad], "X", color=RED, ms=12)
    for xi, value in zip(x[bad], b2[bad], strict=True):
        ax.annotate(f"{value:.2f}", (xi, value), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=15, fontweight="bold")  # fmt: skip
    ax.text(0.65, 1.06, "every fit at most 1.0 px", va="bottom", fontsize=14)
    ax.set_ylim(0, 2.05)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks([])
    ax.set_xlabel("10 repeated fits, closest to farthest")
    ax.set_ylabel("from best fit (px)")
    ax.grid(axis="y")
    fig.align_ylabels()
    save(fig, "camera_fit")
    return Note(
        "**The fit shown was not accepted.** Left: the robot as SAM 3 sees it and as the twin "
        "shows it through the fitted main camera. Right: the fit matches unseen frames well "
        "(top, passes), but fits from different starting points disagree by up to 1.6 px "
        "(bottom, fails).",
        [
            f"`{rel(FIT)}/part_b/{MAIN}.json` (WP 3.3, B1 and B2); B2's distances are recomputed "
            "from its stored cameras",
            f"`{rel(FIT)}/midterm/main_ep003_f86_fit_not_accepted.png`, redrawn: the same frame "
            "and masks (checked pixel by pixel), but its red and green outlines are hard to tell "
            "apart for colour-blind readers, so they are orange and blue, and thicker",
        ],
        [
            "B1 (passes): median IoU 0.891 on the 16 held-out frames, needed 0.85; 0.906 on the "
            "32 fit frames. The limit is on the median, so single frames below it are no failure.",
            "**B2 (fails):** 3 of 10 fits are more than 1.0 px from the best one: 1.06, 1.51 and "
            "1.61 px. The other seven: 0.36 to 0.73 px.",
            f"**The overlay is the best of the 16 frames** (IoU {shown:.3f}; the worst is "
            f"{ious.min():.3f}). Say so if you use it as an example.",
            "The side camera already failed on synthetic data and is not shown. Both cameras "
            "keep their placeholders.",
            "Nobody is visible (checked by eye, 10 and 11 Dec).",
        ],
    )


# --- stills and render ------------------------------------------------------------------------

STILLS = ((60, "before contact"), (120, "first contact"), (223, "lid closed"))
LABEL_ROWS = 42  # px: the video's own labels lie in these rows, which are cut off


def video_stills() -> Note:
    from twin import demo_data as dd
    from twin import replay as tp

    for frame, _ in STILLS:
        checked(f"video, episode 4, frame {frame}")
    path = VIDEOS / "ep004_side_by_side_measured.mp4"
    if not path.exists():
        raise FileNotFoundError(path)
    frames = tp.load_replay(VIDEOS / "ep004_replay.npz").frames
    reader = dd.FfmpegVideo(decoder=None)
    pairs = []
    for frame, _ in STILLS:
        (image,) = reader.iter_rgb(path, int(np.flatnonzero(frames == frame)[0]), 1)
        pairs.append((image[LABEL_ROWS:, :640], image[LABEL_ROWS:, 640:]))

    left, gap, top = 1.75, 0.07, 0.5  # inches
    w = (WIDTH - left - 2 * gap) / 3
    h = w * (480 - LABEL_ROWS) / 640
    total = top + 2 * h + gap
    fig = plt.figure(figsize=(WIDTH, total))
    for j, ((frame, name), pair) in enumerate(zip(STILLS, pairs, strict=True)):
        x = left + j * (w + gap)
        fig.text((x + w / 2) / WIDTH, 1 - top / 2 / total, f"{name} (frame {frame})", ha="center",
                 va="center", fontsize=18, fontweight="bold")  # fmt: skip
        for i, image in enumerate(pair):
            y = total - top - h - i * (h + gap)
            image_axes(fig, [x / WIDTH, y / total, w / WIDTH, h / total], image)
    labels = ("twin,\nplaceholder\ncamera (not\ncalibrated)", "real,\nmain camera")
    for i, label in enumerate(labels):
        y = total - top - h / 2 - i * (h + gap)
        fig.text(0.1 / WIDTH, y / total, label, va="center", fontsize=18, linespacing=1.0)
    save(fig, "video_stills")
    return Note(
        "The twin replaying episode 4 (top) and the real main camera (bottom) before contact, at "
        "first contact and with the lid closed. The twin's arm follows the measured joints; the "
        "lid moves by the simulated contact.",
        [f"`{rel(path)}`, with `{rel(VIDEOS / 'ep004_replay.npz')}` for the frame numbers"],
        [
            "Episode 4, frames 60, 120 and 223. Real lid (by eye): starts at 120, closed between "
            "212 and 223. Twin's lid: starts at 120, closed at 217.",
            "The twin's camera is a placeholder set by eye, so the two views do not line up.",
            "The video's labels are too small at this size, so the rows above them are cut and "
            "the same words stand on the left.",
            "Nobody is visible (checked by eye, 10 and 11 Dec).",
        ],
    )


RENDER_FRAME = 150  # of episode 4's replay: the gripper half-way through the closing
RENDER_ROWS = (30, 390)  # of 480: the 16:9 cut


def renderer() -> Note:
    import mujoco

    from twin import replay as tp
    from twin import scene as ts
    from twin.gripper import TAPE_GEOM
    from twin.render import TwinRenderer

    path = VIDEOS / "ep004_replay.npz"
    replay = tp.load_replay(path)
    scene = ts.LaptopScene(ts.load_scene_config())
    m, d = scene.model, scene.data
    if scene.robot_visual != "mesh" or mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, TAPE_GEOM
    ) < 0:  # fmt: skip
        raise RuntimeError("the scene has no mesh robot or no tape")
    tp.show_frame(m, d, replay.qpos[int(np.flatnonzero(replay.frames == RENDER_FRAME)[0])])
    # only for this picture: more light, a white background, 8x the camera's pixels
    scale, down = 8, 2
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.42, 0.58
    m.vis.global_.offheight, m.vis.global_.offwidth = 480 * scale, 640 * scale
    m.vis.quality.offsamples = 0
    with TwinRenderer(m, 480 * scale, 640 * scale) as r:
        image = r.render(d, MAIN).astype(float)
        image[r.geom_ids(d, MAIN) < 0] = 255.0
    image = image[RENDER_ROWS[0] * scale : RENDER_ROWS[1] * scale]
    h, w = image.shape[0] // down, image.shape[1] // down
    image = image.reshape(h, down, w, down, 3).mean(axis=(1, 3)) / 255

    fig = plt.figure(figsize=(WIDTH, WIDTH * h / w))
    image_axes(fig, [0, 0, 1, 1], image)
    save(fig, "renderer")
    return Note(
        "The digital twin: the UR5 and the gripper with its tape, closing the laptop. Synthetic "
        "only, no real image.",
        [f"`{rel(path)}`, frame {RENDER_FRAME}; `configs/twin_cameras.json`, main camera"],
        [
            "The camera is a placeholder set by eye; the image is its 640 × 480 view cut to 16:9.",
            "Brighter than the videos and on white, for this picture only. The tape is a grey "
            "block; the real one is yellow and larger.",
        ],
    )


# --- README and main --------------------------------------------------------------------------

FIGURES = {
    f.__name__: f
    for f in (
        controller,
        identifiability,
        sam3_coverage,
        sam3_example,
        camera_fit,
        video_stills,
        renderer,
    )
}


def write_readme(notes: dict[str, Note], skipped: dict[str, str]) -> Path:
    lines = [
        "# Midterm figures (17 Dec 2026)",
        "",
        "Made by `scripts/make_midterm_figures.py`. Local only: `outputs/` is gitignored.",
        "",
        "Each figure is a PNG (200 dpi) and a PDF, 13.33 in wide (a 16:9 slide). No text is under "
        "14 pt at that width, so shrinking a figure shrinks its text below that.",
    ]
    for name, note in notes.items():
        lines += ["", f"## {name}", "", f"Files: `{name}.png`, `{name}.pdf`", "", note.shows, ""]
        lines += ["Numbers to quote:", "", *(f"- {x}" for x in note.numbers), ""]
        lines += ["Sources:", "", *(f"- {x}" for x in note.sources)]
    if skipped:
        lines += ["", "## Skipped", "", *(f"- `{k}`: {why}" for k, why in skipped.items())]
    path = OUT / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    names = list(sys.argv[1:] if argv is None else argv)
    unknown = sorted(set(names) - set(FIGURES))
    if unknown:
        print(f"unknown: {', '.join(unknown)}; figures: {', '.join(FIGURES)}")
        return 2
    style()
    notes, skipped = {}, {}
    for name in names or FIGURES:
        try:
            notes[name] = FIGURES[name]()
            print(f"{name}: written")
        except FileNotFoundError as exc:
            skipped[name] = f"missing on disk: {exc.filename or exc}"
            print(f"{name}: SKIPPED, {skipped[name]}")
        except Mismatch as exc:
            print(f"{name}: STOPPED, a number differs from progress.md: {exc}")
            return 1
    if not names:
        print(write_readme(notes, skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
