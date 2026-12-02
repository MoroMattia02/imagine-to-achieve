"""Laptop placement from the robot's descent onto the lid (WP 6.3, roadmap section 7a; O2, O31).

The closed gripper closes the lid by descending onto it. Two facts of the lab data shape this
module (1 Dec, ``progress.md``):

- the fingers **slide along the lid** (top edge at first, near the middle at the end), so the TCP
  path is not an arc about the hinge;
- the descent **starts in the air**, 1.5-2 s before the fingers reach the lid, and the TCP path
  shows no kink at contact.

So the path shows neither the hinge nor the moment of contact. The hinge comes later from the
calibrated side camera (lid angle per frame, after WP 3.3, O31). What the path does show, per
episode, is measured here:

- the **descent segment** (``detect_descent``): the final descent of the TCP to its lowest point,
  with its start and end frames and points (the start is in the air, not the contact);
- the TCP **height and position with the lid closed** (the end of the descent);
- ``closed_lid_gap``: a consistency check of that height against the spec-sheet thickness, under
  stated assumptions on the table height and the TCP-to-fingertip offset (not a measurement);
- report only: when the lid starts moving in the side camera (``region_change``, ``lid_onset``),
  compared with the descent start.

The spread of these over the episodes and the split halves measures the placement variability.
All positions are in the UR5 base frame B (= W, V4), in metres: FK of the measured joints of the
joint backup (``twin.robot.fk``, TCP 0.18 m), with the home-target rows left out (V25).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from twin.demo_check import Split
from twin.demo_data import DemoData, frame_number, home_target_mask
from twin.robot import fk

SIDE_CAMERA = "observation.images.d405_1_rgb"
# x0, y0, x1, y1 [px] in the side camera: the lower half of the open lid, away from its top edge
# (where the gripper arrives) and from the background (where people walk). Fixed on 1 Dec before
# the first run. Its change lags the lid's first motion (a uniformly dark surface).
LID_BOX = (200, 220, 360, 340)
PLOT_EPISODES = (0, 2, 7)  # calibration; fit; fit and eval (fixed before the first run)

# Lenovo PSREF, ThinkPad T430 (most likely the lab laptop, O2): 340.5 x 232.0 x 29.8-29.9 mm.
T430_THICKNESS = (0.0298, 0.0299)


# --- the TCP path ------------------------------------------------------------------------------


@dataclass
class TcpPath:
    """FK of the measured joints of one episode, home rows left out."""

    episode: int
    frames: np.ndarray  # (N,) episode frame numbers
    p: np.ndarray  # (N, 3) TCP position in B [m]
    tool_z: np.ndarray  # (N, 3) tool z axis in B (points from the flange through the TCP)


def tcp_path(data: DemoData, episode: int) -> TcpPath:
    """The measured TCP path of ``episode`` (joint backup through ``twin.robot.fk``)."""
    if data.joint_state is None:
        raise ValueError("the joint backup is needed (measured joints)")
    rows = data.rows(episode)
    rows = rows[~home_target_mask(data)[rows]]
    T = fk(data.joint_state[rows, :6])
    return TcpPath(
        episode=episode,
        frames=data.frame_index[rows].astype(np.int64),
        p=T[:, :3, 3].copy(),
        tool_z=T[:, :3, 2].copy(),
    )


def smooth_path(p: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average over ``width`` frames (odd), the ends padded with the end values."""
    p = np.asarray(p, dtype=np.float64)
    if width <= 1:
        return p.copy()
    if width % 2 == 0:
        raise ValueError("width must be odd")
    h = width // 2
    padded = np.concatenate([np.repeat(p[:1], h, 0), p, np.repeat(p[-1:], h, 0)])
    c = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), padded]), axis=0)
    return (c[width:] - c[:-width]) / width


# --- the descent segment -----------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentRule:
    """How the descent is found on the TCP path (fixed on 1 Dec; the end fix of run 2 is in
    ``detect_descent``)."""

    smooth: int = 5  # frames, centred moving average of the path
    vel_half: int = 3  # frames: velocity from the smoothed path at n +- 3
    v_min: float = 0.015  # m/s; slower frames are pauses (neutral)
    max_tilt_deg: float = 45.0  # a descending frame moves within this angle of straight down
    closed_band: float = 0.002  # m; within this of the lowest smoothed height = lid closed
    min_drop: float = 0.05  # m
    min_frames: int = 10
    min_horizontal: float = 0.01  # m; shorter horizontal chords give no direction
    chord_frames: int = 5  # the direction joins 5-frame means at the start and the end


DEFAULT_RULE = SegmentRule()


@dataclass
class DescentSegment:
    """The descent on one TCP path. Indices refer to the path arrays, frames to the episode."""

    found: bool
    reason: str = ""
    start: int = -1
    end: int = -1  # first frame of the closed plateau
    plateau_end: int = -1  # last frame of the closed plateau
    lowest: int = -1
    start_frame: int = -1
    end_frame: int = -1
    p_start: np.ndarray | None = None  # TCP where the descent starts (in the air) [m]
    p_end: np.ndarray | None = None  # TCP where the lid is closed [m]
    z_closed: float = math.nan  # median TCP height over the closed plateau [m]
    z_lowest: float = math.nan  # lowest TCP height on the closed plateau (raw) [m]
    tool_lowest_z: float = math.nan  # z component of the tool axis at that frame
    drop: float = math.nan  # p_start z - z_closed [m]
    duration_s: float = math.nan
    tilt_deg: float = math.nan  # chord start -> end from straight down
    straightness_rms: float = math.nan  # RMS distance of the segment from its best line [m]
    horizontal_shift: float = math.nan  # horizontal chord length [m] (5-frame means)
    horizontal_dir: np.ndarray | None = None  # horizontal unit vector, start -> end


def detect_descent(
    frames: np.ndarray,
    p: np.ndarray,
    tool_z: np.ndarray | None = None,
    rule: SegmentRule = DEFAULT_RULE,
    *,
    fps: float = 30.0,
) -> DescentSegment:
    """The final descent of the TCP to its lowest point, which closes the lid.

    The path is smoothed (``rule.smooth``); the velocity of frame n is taken over n +- vel_half.
    A frame is *descending* if it moves at least ``v_min`` within ``max_tilt_deg`` of straight
    down, *paused* if slower than ``v_min``. The segment reaches back from the **last descending
    frame before the lowest smoothed point** over descending and paused frames; leading pauses
    are trimmed. (Run 1 walked back from the lowest point itself, which fails on the lab data's
    V-shaped bottom: there the velocity points sideways or up.) The segment ends at the first
    frame within ``closed_band`` of the lowest smoothed height (the lid is closed). Two heights:
    ``z_closed``, the median over that plateau (unbiased on a hold, but on a V-shaped bottom the
    plateau takes in both sides of the V and sits up to about ``closed_band`` high), and
    ``z_lowest``, the lowest raw height on the plateau (exact on noise-free joints; biased low
    by noise). The closed-lid check uses ``z_lowest``. The horizontal direction joins the mean of
    the first ``chord_frames`` frames of the segment and the mean of ``chord_frames`` frames
    centred on its end.

    The segment is a descent, not a contact: a descent through the air before the fingers reach
    the lid is part of it (in the lab data, 1.5-2 s), and a descent whose first frames move more
    than ``max_tilt_deg`` from straight down starts where it steepens.
    """
    frames = np.asarray(frames)
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    if tool_z is None:
        tool_z = np.tile([0.0, 0.0, -1.0], (n, 1))
    if n < max(rule.min_frames, 2 * rule.vel_half + 1):
        return DescentSegment(found=False, reason=f"path too short ({n} frames)")
    ps = smooth_path(p, rule.smooth)
    k = rule.vel_half
    v = np.full((n, 3), np.nan)
    v[k : n - k] = (ps[2 * k :] - ps[: n - 2 * k]) * fps / (2 * k)
    speed = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore"):
        cos_down = -v[:, 2] / speed
        down = (speed >= rule.v_min) & (cos_down >= math.cos(math.radians(rule.max_tilt_deg)))
    paused = ~(speed >= rule.v_min)  # NaN (path ends) counts as paused

    zs = ps[:, 2]
    lowest = int(np.argmin(zs))
    downs = np.flatnonzero(down[: lowest + 1])
    if downs.size == 0:
        return DescentSegment(
            found=False, reason="no descending frame before the lowest point", lowest=lowest
        )
    i = int(downs[-1])
    while i > 0 and (down[i - 1] or paused[i - 1]):
        i -= 1
    while not down[i]:
        i += 1
    start = i
    band = zs[lowest] + rule.closed_band
    end = start + int(np.argmax(zs[start : lowest + 1] <= band))
    j = end
    while j + 1 < n and zs[j + 1] <= band:
        j += 1

    seg = DescentSegment(found=False, start=start, end=end, plateau_end=j, lowest=lowest)
    seg.start_frame, seg.end_frame = int(frames[start]), int(frames[end])
    seg.p_start, seg.p_end = p[start].copy(), p[end].copy()
    seg.z_closed = float(np.median(p[end : j + 1, 2]))
    m = end + int(np.argmin(p[end : j + 1, 2]))
    seg.z_lowest, seg.tool_lowest_z = float(p[m, 2]), float(tool_z[m, 2])
    seg.drop = float(p[start, 2] - seg.z_closed)
    seg.duration_s = float((frames[end] - frames[start]) / fps)
    h = rule.chord_frames // 2
    a = p[start : min(start + rule.chord_frames, n)].mean(0)
    b = p[max(end - h, start) : min(end + h + 1, n)].mean(0)
    chord = b - a
    seg.tilt_deg = math.degrees(math.atan2(np.hypot(chord[0], chord[1]), -chord[2]))
    pts = p[start : end + 1]
    if len(pts) >= 3:
        _, sv, _ = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        seg.straightness_rms = float(np.sqrt(np.sum(sv[1:] ** 2) / len(pts)))
    seg.horizontal_shift = float(np.hypot(chord[0], chord[1]))
    if seg.horizontal_shift >= rule.min_horizontal:
        seg.horizontal_dir = np.array([chord[0], chord[1], 0.0]) / seg.horizontal_shift

    if seg.drop < rule.min_drop:
        seg.reason = f"drop {seg.drop * 1e3:.1f} mm < {rule.min_drop * 1e3:.0f} mm"
    elif end - start + 1 < rule.min_frames:
        seg.reason = f"{end - start + 1} frames < {rule.min_frames}"
    else:
        seg.found = True
    return seg


# --- the closed-lid consistency check ----------------------------------------------------------


@dataclass(frozen=True)
class LidAssumptions:
    """Assumptions of the closed-lid check [m]: spec sheet plus stated guesses."""

    thickness: float = sum(T430_THICKNESS) / 2  # closed laptop, table to lid top (PSREF)
    table_z: float = 0.0  # table top in B: robot base on the table, no plate (check, O2)
    tip_offset: float = 0.0  # TCP to the fingertip along the tool z axis (check)


DEFAULT_ASSUMPTIONS = LidAssumptions()


def closed_lid_gap(z_tcp: float, tool_z_z: float, a: LidAssumptions) -> float:
    """Fingertip height with the lid closed minus the closed lid's top, ``table_z + thickness``.

    ``z_tcp`` is the TCP height on the closed lid (``DescentSegment.z_lowest``) and ``tool_z_z``
    the z component of the tool axis there.
    The fingertip is the TCP moved by ``tip_offset`` along the tool z axis. A consistency check,
    not a measurement: zero if the table height, the laptop thickness and the TCP-to-fingertip
    offset are all as assumed (and the lid is not pressed in). It moves by -1 cm for +1 cm of
    ``table_z`` or (tool pointing down) of ``tip_offset``.
    """
    return float(z_tcp + a.tip_offset * tool_z_z - (a.table_z + a.thickness))


def gap_variants(a: LidAssumptions = DEFAULT_ASSUMPTIONS) -> dict[str, LidAssumptions]:
    """``base``, the table height and the tip offset each moved by +-1 cm, and the PSREF range
    of the thickness."""
    out = {"base": a}
    for name, f in (("table height", "table_z"), ("tip offset", "tip_offset")):
        for sign in (-1, 1):
            out[f"{name} {'+' if sign > 0 else '-'}1 cm"] = dataclasses.replace(
                a, **{f: getattr(a, f) + sign * 0.01}
            )
    out["thickness 29.8 mm"] = dataclasses.replace(a, thickness=T430_THICKNESS[0])
    out["thickness 29.9 mm"] = dataclasses.replace(a, thickness=T430_THICKNESS[1])
    return out


# --- the side camera (report only) -------------------------------------------------------------


class GrayStream(Protocol):
    def iter_gray(self, path: Path, box: tuple[int, int, int, int]) -> Iterator[np.ndarray]: ...


@dataclass(frozen=True)
class OnsetRule:
    """When the lid region starts changing in the side camera (fixed on 1 Dec before run 1)."""

    lead: int = 30  # reference frame = the descent start - lead
    baseline: int = 10  # frames after the reference that set the noise level
    factor: float = 3.0
    floor: float = 2.0  # gray levels
    sustain: int = 3  # frames above the threshold
    tail: int = 15  # frames read after the descent's end


DEFAULT_ONSET = OnsetRule()


def region_change(
    frames: Iterable[np.ndarray], windows: dict[int, tuple[int, int]]
) -> tuple[dict[int, np.ndarray], int]:
    """Change of the region against a reference frame, for each window, in one pass.

    ``windows[key] = (n_ref, n_last)``, decode indices. For n in ``[n_ref, n_last]``:
    ``D(n) = mean |(G_n - mean G_n) - (G_ref - mean G_ref)|``, so a global brightness change
    (auto exposure) does not count. Only the current frame and one reference per open window are
    held. Returns the signals and the number of frames read (the whole stream).
    """
    out = {k: np.full(b - a + 1, np.nan) for k, (a, b) in windows.items()}
    refs: dict[int, np.ndarray] = {}
    n_read = 0
    for n, g in enumerate(frames):
        n_read = n + 1
        active = [k for k, (a, b) in windows.items() if a <= n <= b]
        if not active:
            continue
        g = g.astype(np.float64)
        g -= g.mean()
        for k in active:
            a = windows[k][0]
            if n == a:
                refs[k] = g
            out[k][n - a] = float(np.mean(np.abs(g - refs[k])))
    return out, n_read


def lid_onset(signal: np.ndarray, rule: OnsetRule = DEFAULT_ONSET) -> tuple[int | None, float]:
    """First index after the baseline where ``signal`` stays above the threshold for
    ``rule.sustain`` frames; the threshold is ``max(factor * max(baseline), floor)``."""
    signal = np.asarray(signal, dtype=np.float64)
    base = signal[1 : 1 + rule.baseline]
    thr = max(rule.factor * float(np.nanmax(base)) if base.size else 0.0, rule.floor)
    above = signal > thr
    for i in range(1 + rule.baseline, len(signal) - rule.sustain + 1):
        if above[i : i + rule.sustain].all():
            return i, thr
    return None, thr


# --- the run -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Criteria:
    """The pass criterion on the real data (fixed on 1 Dec before run 1; the side-camera offset
    became report only after run 1, your decision)."""

    min_found: int = 35


CRITERIA = Criteria()


@dataclass
class CriterionCheck:
    name: str
    value: int
    limit: int
    ok: bool


@dataclass
class EpisodeDescent:
    episode: int
    half: str
    eval_episode: bool
    path: TcpPath
    segment: DescentSegment
    gaps: dict[str, float]  # closed-lid gap per assumption variant [m]
    onset_frame: int | None = None
    camera_offset: int | None = None  # onset frame - descent start [frames]
    camera_threshold: float = math.nan
    camera_signal: np.ndarray | None = None
    camera_first_frame: int | None = None  # episode frame of camera_signal[0]


@dataclass
class LidReport:
    assumptions: LidAssumptions
    rule: SegmentRule
    onset_rule: OnsetRule
    box: tuple[int, int, int, int]
    camera: str | None
    episodes: list[EpisodeDescent]
    groups: dict[str, dict[str, dict]]
    gap_sensitivity: dict[str, dict]
    criteria: list[CriterionCheck]
    video_frames_read: int | None = None
    video_frames_expected: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.criteria)

    def to_json(self) -> dict:
        def mm(x):
            return None if x is None else [float(v) * 1e3 for v in x]

        episodes = []
        for ep in self.episodes:
            s = ep.segment
            episodes.append(
                {
                    "episode": ep.episode,
                    "half": ep.half,
                    "eval": ep.eval_episode,
                    "found": s.found,
                    "reason": s.reason,
                    "start_frame": s.start_frame,
                    "end_frame": s.end_frame,
                    "lowest_frame": int(ep.path.frames[s.lowest]) if s.lowest >= 0 else None,
                    "duration_s": s.duration_s,
                    "p_start_mm": mm(s.p_start),
                    "p_end_mm": mm(s.p_end),
                    "z_closed_mm": s.z_closed * 1e3,
                    "z_lowest_mm": s.z_lowest * 1e3,
                    "drop_mm": s.drop * 1e3,
                    "tilt_deg": s.tilt_deg,
                    "straightness_rms_mm": s.straightness_rms * 1e3,
                    "horizontal_shift_mm": s.horizontal_shift * 1e3,
                    "descent_yaw_deg": _yaw_deg(s.horizontal_dir),
                    "closed_gap_mm": {k: v * 1e3 for k, v in ep.gaps.items()},
                    "camera": {
                        "onset_frame": ep.onset_frame,
                        "offset_frames": ep.camera_offset,
                        "threshold": ep.camera_threshold,
                    },
                }
            )
        return {
            "wp": "6.3",
            "what": (
                "Laptop placement from the robot's descent onto the lid: descent segment (starts "
                "in the air, not at contact), closed-lid TCP height and position, closed-lid "
                "consistency check (assumptions, not a measurement), side-camera onset (report "
                "only). No hinge estimate (O31)."
            ),
            "units": "mm, deg, s, frames (30 fps); positions in the UR5 base frame B",
            "assumptions": dataclasses.asdict(self.assumptions),
            "segment_rule": dataclasses.asdict(self.rule),
            "onset_rule": dataclasses.asdict(self.onset_rule),
            "side_camera": {"key": self.camera, "box_x0_y0_x1_y1": list(self.box)},
            "video_frames_read": self.video_frames_read,
            "video_frames_expected": self.video_frames_expected,
            "criteria": [dataclasses.asdict(c) for c in self.criteria],
            "ok": self.ok,
            "groups": self.groups,
            "gap_sensitivity": self.gap_sensitivity,
            "notes": self.notes,
            "episodes": episodes,
        }


def _yaw_deg(u: np.ndarray | None) -> float:
    return math.nan if u is None else math.degrees(math.atan2(u[1], u[0]))


def _stats(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if x.size == 0:
        nan = math.nan
        return {"n": 0, "mean": nan, "std": nan, "median": nan, "min": nan, "max": nan}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


# Pooled quantities that are directions in degrees: averaged on the circle (``circular_stats``).
CIRCULAR_KEYS = frozenset({"descent_yaw_deg"})


def circular_stats(x) -> dict:
    """Statistics of directions in degrees; ``None`` and NaN are left out (WP 6.3 fix, 2 Dec).

    Each direction is a unit vector (cos a, sin a); R is the length of their average (1 when all
    directions agree, 0 when they cancel). Returns ``n``; ``mean`` = atan2(mean sin, mean cos) in
    (-180, 180]; ``std`` = sqrt(-2 ln R), the circular standard deviation, in degrees; ``R``; and
    ``median``, ``min``, ``max`` of the directions unwrapped to ``mean`` +- 180, so they may lie
    outside (-180, 180] (e.g. 177 and 183 around a mean of 180). Linear statistics of directions
    near +-180 are meaningless: 179 and -179 average to 0.
    """
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        nan = math.nan
        return {"n": 0, "mean": nan, "std": nan, "R": nan, "median": nan, "min": nan, "max": nan}
    rad = np.radians(a)
    c, s = float(np.mean(np.cos(rad))), float(np.mean(np.sin(rad)))
    R = min(math.hypot(c, s), 1.0)
    mean = math.degrees(math.atan2(s, c))
    if mean <= -180.0:
        mean += 360.0
    std = math.degrees(math.sqrt(-2.0 * math.log(R))) if R > 0.0 else math.inf
    unwrapped = mean + (a - mean + 180.0) % 360.0 - 180.0
    return {
        "n": int(a.size),
        "mean": mean,
        "std": std,
        "R": R,
        "median": float(np.median(unwrapped)),
        "min": float(unwrapped.min()),
        "max": float(unwrapped.max()),
    }


def group_stats(values: list[dict[str, float | None]]) -> dict[str, dict]:
    """Pooled statistics per quantity over episodes (one dict of values per episode).

    Directions (``CIRCULAR_KEYS``) use ``circular_stats``; everything else is linear (``n``,
    ``mean``, ``std`` with ddof 1, ``median``, ``min``, ``max``). A missing key or ``None`` is
    left out.
    """
    keys = sorted({k for v in values for k in v})
    return {
        k: (circular_stats if k in CIRCULAR_KEYS else _stats)([v.get(k) for v in values])
        for k in keys
    }


def _episode_values(ep: EpisodeDescent) -> dict[str, float | None]:
    s = ep.segment
    vals: dict[str, float | None] = {"camera_offset_frames": ep.camera_offset}
    if s.found:
        vals |= {
            "start_x_mm": s.p_start[0] * 1e3,
            "start_y_mm": s.p_start[1] * 1e3,
            "start_z_mm": s.p_start[2] * 1e3,
            "end_x_mm": s.p_end[0] * 1e3,
            "end_y_mm": s.p_end[1] * 1e3,
            "z_closed_mm": s.z_closed * 1e3,
            "z_lowest_mm": s.z_lowest * 1e3,
            "closed_gap_mm": ep.gaps["base"] * 1e3,
            "drop_mm": s.drop * 1e3,
            "duration_s": s.duration_s,
            "tilt_deg": s.tilt_deg,
            "straightness_rms_mm": s.straightness_rms * 1e3,
            "horizontal_shift_mm": s.horizontal_shift * 1e3,
            "descent_yaw_deg": _yaw_deg(s.horizontal_dir),
        }
    return vals


def run_lid_geometry(
    data: DemoData,
    split: Split,
    *,
    video: GrayStream | None = None,
    rule: SegmentRule = DEFAULT_RULE,
    assumptions: LidAssumptions = DEFAULT_ASSUMPTIONS,
    onset_rule: OnsetRule = DEFAULT_ONSET,
    box: tuple[int, int, int, int] = LID_BOX,
    camera: str = SIDE_CAMERA,
    criteria: Criteria = CRITERIA,
) -> LidReport:
    """WP 6.3 on every episode: descent, closed-lid check, side-camera onset, pooled statistics.

    ``video`` (``FfmpegVideo`` or a fake) streams the side camera once per file; ``None`` skips
    the camera (report only). Groups: ``fit``, ``calibration`` (the stored split) and ``all``.
    """
    fps = float(data.info.get("fps", 30))
    variants = gap_variants(assumptions)
    episodes: list[EpisodeDescent] = []
    for e in data.episode_ids():
        path = tcp_path(data, e)
        seg = detect_descent(path.frames, path.p, path.tool_z, rule, fps=fps)
        gaps = (
            {k: closed_lid_gap(seg.z_lowest, seg.tool_lowest_z, a) for k, a in variants.items()}
            if seg.found
            else {}
        )
        episodes.append(
            EpisodeDescent(
                episode=e,
                half=split.half_of(e),
                eval_episode=e in split.eval_episodes,
                path=path,
                segment=seg,
                gaps=gaps,
            )
        )

    notes: list[str] = []
    frames_read = frames_expected = None
    if video is not None:
        frames_read, frames_expected = _camera_onsets(
            data, episodes, video, camera, box, onset_rule, fps
        )
        if frames_read != frames_expected:
            notes.append(f"side camera: {frames_read} frames streamed, {frames_expected} expected")

    groups = {}
    for group in ("fit", "calibration", "all"):
        eps = [ep for ep in episodes if group == "all" or ep.half == group]
        groups[group] = group_stats([_episode_values(ep) for ep in eps])
        groups[group]["episodes"] = {"n": len(eps), "found": sum(ep.segment.found for ep in eps)}

    found = [ep for ep in episodes if ep.segment.found]
    gap_sensitivity = {
        name: {
            "closed_gap_mm": _stats([ep.gaps[name] * 1e3 for ep in found]),
            "change_vs_base_mm": _stats([(ep.gaps[name] - ep.gaps["base"]) * 1e3 for ep in found]),
        }
        for name in variants
    }
    n_found = len(found)
    checks = [
        CriterionCheck("descent found", n_found, criteria.min_found, n_found >= criteria.min_found)
    ]
    return LidReport(
        assumptions=assumptions,
        rule=rule,
        onset_rule=onset_rule,
        box=tuple(box),
        camera=camera if video is not None else None,
        episodes=episodes,
        groups=groups,
        gap_sensitivity=gap_sensitivity,
        criteria=checks,
        video_frames_read=frames_read,
        video_frames_expected=frames_expected,
        notes=notes,
    )


def _camera_onsets(data, episodes, video, camera, box, rule, fps) -> tuple[int, int]:
    """Stream the side camera once per file; set each episode's onset and offset."""
    by_file: dict[Path, dict[int, tuple[int, int]]] = {}
    first: dict[int, int] = {}
    expected = 0
    for ep in episodes:
        e = ep.episode
        i = int(np.flatnonzero(data.episodes["episode_index"] == e)[0])
        t0 = float(data.episodes[f"videos/{camera}/from_timestamp"][i])
        n0 = frame_number(t0, int(round(fps)))  # decode index of episode frame 0
        length = len(data.rows(e))
        expected = max(expected, n0 + length)
        first[e] = n0
        if not ep.segment.found:
            continue
        f_ref = max(ep.segment.start_frame - rule.lead, 0)
        f_last = min(int(ep.path.frames[ep.segment.end]) + rule.tail, length - 1)
        by_file.setdefault(Path(data.video_path(camera, e)), {})[e] = (n0 + f_ref, n0 + f_last)
    read = 0
    for path, windows in by_file.items():
        signals, n = region_change(video.iter_gray(path, box), windows)
        read += n
        for ep in episodes:
            if ep.episode not in windows:
                continue
            sig = signals[ep.episode]
            ep.camera_signal = sig
            ep.camera_first_frame = windows[ep.episode][0] - first[ep.episode]
            idx, thr = lid_onset(sig, rule)
            ep.camera_threshold = thr
            if idx is not None:
                ep.onset_frame = ep.camera_first_frame + idx
                ep.camera_offset = ep.onset_frame - ep.segment.start_frame
    return read, expected
