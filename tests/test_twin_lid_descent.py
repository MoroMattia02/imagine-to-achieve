"""WP 6.3: laptop placement from the robot's descent onto the lid (roadmap section 7a; O2, O31).

The tests build a synthetic close in which the closed fingers slide along a rotating lid: a
non-contact approach, optionally a descent through the air, then the fingertip moves from the
lid's top edge to its end point on the closed lid while the lid follows, optionally a hold on the
closed lid, and a lift. They check the descent segment (start and end frames), the closed-lid TCP
height and the consistency check, the side-camera onset on fake frames, and the same end to end
through the real dataset layout (joints from IK, read back through FK).

Synthetic recovery criteria (fixed on 1 Dec before run 1, ``progress.md``): descent start and end
within 3 frames of the truth, closed TCP height within 0.5 mm, horizontal direction within 1 deg
(noise-free, tool tilted by 3 deg); with 1 mm noise per coordinate: 4 frames, 1 mm, 3 deg;
side-camera onset within 0-2 frames of the first lid motion, none from a brightness step. Added
for run 2 (your decision after run 1): the same without a hold at the bottom (the lab data's
V-shaped bottom), with 1.5 mm for the closed height.

The hinge model and its tests were dropped after run 1 (the path shows neither the hinge nor the
contact); the synthetic lid geometry below only shapes the path.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from twin import demo_data as dd
from twin import lid_descent as ld
from twin.demo_check import Split
from twin.ik import initial_configuration, track_path
from twin.transforms import make_T, rotvec_to_matrix

FPS = 30
BASE = ld.LidAssumptions()
R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # tool z straight down
HOME = dd.HOME_JOINTS
HINGE_XY = np.array([-0.30, -0.08])


@dataclass(frozen=True)
class SynthLid:
    """Geometry of the synthetic lid [m] (T430-like)."""

    depth: float = 0.232
    thickness: float = 0.02985
    hinge_height: float = 0.020
    table_z: float = 0.0
    tip_offset: float = 0.0


LID = SynthLid()


def synthetic_push(
    lid: SynthLid = LID,
    *,
    phi0: float = math.radians(65.0),
    yaw: float = math.radians(190.0),
    hinge_xy: np.ndarray = HINGE_XY,
    end_fraction: float = 0.65,
    n_approach: int = 40,
    n_push: int = 120,
    n_dwell: int = 20,
    n_lift: int = 30,
    free_descent: float = 0.0,
    pause: int = 0,
    driver: str = "operator",
    tool_tilt: float = math.radians(3.0),
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Frames, TCP positions, tool z axes and the truth of one synthetic close.

    The lid's outer surface turns about a horizontal hinge axis perpendicular to ``u``; closed,
    it lies at ``table_z + thickness``. The fingertip starts on the lid's top edge (lid angle
    ``phi0``) and ends on the closed lid at ``end_fraction * depth`` from the hinge, sliding along
    the lid in between:

    - ``driver="operator"`` (as in the lab data): the fingertip moves on a straight line and the
      lid follows (its surface passes through the fingertip);
    - ``driver="lid"``: the lid angle and the contact distance change linearly; the first frames
      then move mostly sideways along the lid's arc.

    The TCP is the fingertip minus ``tip_offset`` along the tool z axis. ``free_descent`` puts
    the approach that much higher, with a vertical descent to the edge; ``pause`` holds the TCP
    still where the push begins; ``n_dwell=0`` lifts at once from the closed lid (a V-shaped
    bottom, as in the lab data).
    """
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    axis = np.array([-u[1], u[0], 0.0])
    R_tool = rotvec_to_matrix(axis * tool_tilt) @ R_DOWN
    tool_z = R_tool[:, 2]
    t_off = lid.thickness - lid.hinge_height
    hinge = np.array([*hinge_xy, lid.table_z + lid.hinge_height])

    s = np.linspace(0.0, 1.0, n_push)[:, None]
    edge = hinge + lid.depth * (math.cos(phi0) * u + math.sin(phi0) * z)
    edge += t_off * (-math.sin(phi0) * u + math.cos(phi0) * z)
    closed = hinge + end_fraction * lid.depth * u + t_off * z
    if driver == "operator":
        contact = edge + s * (closed - edge)
    elif driver == "lid":
        phi = phi0 * (1.0 - s)
        r = lid.depth * (1.0 - (1.0 - end_fraction) * s)
        contact = hinge + r * (np.cos(phi) * u + np.sin(phi) * z)
        contact += t_off * (-np.sin(phi) * u + np.cos(phi) * z)
    else:
        raise ValueError(driver)
    push = contact - lid.tip_offset * tool_z

    start = push[0]
    corner = start + free_descent * z
    n_free = int(round(free_descent / 0.002))
    approach = np.linspace(corner + 0.12 * u, corner, n_approach + 1)[:-1]
    free = np.linspace(corner, start, n_free + 1)[:-1]
    hold = np.repeat(start[None], pause, axis=0)
    dwell = np.repeat(push[-1:], n_dwell, axis=0)
    lift = np.linspace(push[-1], push[-1] + 0.15 * z, n_lift + 1)[1:]
    p = np.concatenate([approach, free, hold, push, dwell, lift])
    if noise:
        p = p + np.random.default_rng(seed).normal(0.0, noise, p.shape)
    frames = 1 + np.arange(len(p))
    truth = {
        "start": n_approach + (pause if n_free == 0 else 0),  # first frame of the final descent
        "contact": n_approach + n_free + pause,
        "end": n_approach + n_free + pause + n_push - 1,
        "u": u,
        "z_closed": push[-1, 2],
        "R_tool": R_tool,
    }
    return frames, p, np.repeat(tool_z[None], len(p), axis=0), truth


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


# --- the descent segment -----------------------------------------------------------------------


def test_detect_descent_finds_the_segment():
    frames, p, tool_z, t = synthetic_push()
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found, seg.reason
    assert abs(seg.start - t["start"]) <= 3
    assert abs(seg.end - t["end"]) <= 3
    assert seg.start_frame == frames[seg.start] and seg.end_frame == frames[seg.end]
    assert seg.z_closed == pytest.approx(t["z_closed"], abs=5e-4)
    assert seg.z_lowest == pytest.approx(t["z_closed"], abs=1e-9)
    assert _angle_deg(seg.horizontal_dir, t["u"]) < 1.0
    assert seg.horizontal_dir[2] == 0.0
    assert seg.drop == pytest.approx(p[seg.start, 2] - seg.z_closed)


@pytest.mark.parametrize("seed", range(5))
def test_detect_descent_with_noise(seed):
    frames, p, tool_z, t = synthetic_push(noise=1e-3, seed=seed)
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found, seg.reason
    assert abs(seg.start - t["start"]) <= 4
    assert abs(seg.end - t["end"]) <= 4
    assert seg.z_closed == pytest.approx(t["z_closed"], abs=1e-3)
    assert _angle_deg(seg.horizontal_dir, t["u"]) < 3.0


@pytest.mark.parametrize(("noise", "seed"), [(0.0, 0)] + [(1e-3, s) for s in range(5)])
def test_a_v_shaped_bottom_without_a_hold(noise, seed):
    """As in the lab data: the TCP lifts as soon as the lid is closed (run 1 failed here).

    On a V the plateau median ``z_closed`` sits up to the 2 mm band high (both sides of the V are
    within it); ``z_lowest`` is exact without noise and up to about 2 sigma low with noise."""
    frames, p, tool_z, t = synthetic_push(n_dwell=0, noise=noise, seed=seed)
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found, seg.reason
    assert abs(seg.start - t["start"]) <= 4
    assert abs(seg.end - t["end"]) <= 4
    assert 0.0 <= seg.z_closed - t["z_closed"] <= 2e-3 + 3 * noise
    tol = 1e-9 if noise == 0 else 3 * noise
    assert seg.z_lowest == pytest.approx(t["z_closed"], abs=tol)


def test_a_pause_before_the_descent_is_not_part_of_it():
    frames, p, tool_z, t = synthetic_push(pause=20)
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found
    assert t["start"] == t["contact"] == 60
    assert abs(seg.start - t["start"]) <= 3


def test_a_descent_through_the_air_is_part_of_the_segment():
    """The path cannot tell a descent in the air from a push: the segment is a descent."""
    frames, p, tool_z, t = synthetic_push(free_descent=0.03)
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found
    assert t["contact"] - t["start"] == 15
    assert abs(seg.start - t["start"]) <= 3


def test_a_shallow_start_is_cut_where_the_descent_steepens():
    """A known limit of the rule: frames moving more than 45 deg from straight down are not
    counted, so a push that starts sideways along the lid's arc starts late."""
    frames, p, tool_z, t = synthetic_push(driver="lid")
    v0 = p[t["start"] + 1] - p[t["start"]]
    assert math.degrees(math.atan2(np.hypot(*v0[:2]), -v0[2])) > 45.0
    seg = ld.detect_descent(frames, p, tool_z)
    assert seg.found
    assert seg.start - t["start"] > 3
    assert abs(seg.end - t["end"]) <= 3


def test_no_descent_is_found_on_a_path_without_one():
    n = 200
    frames = 1 + np.arange(n)
    down = np.tile([0.0, 0.0, -1.0], (n, 1))
    flat = np.column_stack(
        [np.linspace(-0.5, -0.35, n), np.full(n, -0.1), 0.25 - 0.02 * np.sin(np.pi * frames / n)]
    )
    seg = ld.detect_descent(frames, flat, down)
    assert not seg.found and "descending" in seg.reason
    dip = np.column_stack([np.full(n, -0.4), np.full(n, -0.1), np.full(n, 0.25)])
    dip[80:110, 2] -= np.linspace(0.0, 0.03, 30)  # 3 cm straight down, then stays
    dip[110:, 2] -= 0.03
    seg = ld.detect_descent(frames, dip, down)
    assert not seg.found and "drop" in seg.reason


# --- the closed-lid check ----------------------------------------------------------------------


def test_closed_lid_gap_is_the_fingertip_height_above_the_closed_lid():
    lid = SynthLid(tip_offset=0.01)  # the TCP 1 cm above the fingertips
    frames, p, tool_z, t = synthetic_push(lid, tool_tilt=0.0)
    seg = ld.detect_descent(frames, p, tool_z)
    gap = ld.closed_lid_gap(seg.z_lowest, seg.tool_lowest_z, BASE)
    assert gap == pytest.approx(0.01, abs=1e-9)
    right = ld.LidAssumptions(thickness=lid.thickness, tip_offset=0.01)
    assert ld.closed_lid_gap(seg.z_lowest, seg.tool_lowest_z, right) == pytest.approx(0, abs=1e-9)
    # the offset acts along the tool axis: a tilted tool puts the tip less far below the TCP
    tilted = math.cos(math.radians(10.0))
    gap = ld.closed_lid_gap(t["z_closed"], -tilted, right)
    assert gap == pytest.approx(0.01 * (1.0 - tilted), abs=1e-12)


def test_gap_variants_move_one_assumption():
    variants = ld.gap_variants(BASE)
    assert variants["base"] == BASE and len(variants) == 7
    for name, a in variants.items():
        fields = ("thickness", "table_z", "tip_offset")
        changed = [f for f in fields if getattr(a, f) != getattr(BASE, f)]
        assert len(changed) == (0 if name == "base" else 1), name
    assert variants["table height +1 cm"].table_z == pytest.approx(BASE.table_z + 0.01)
    assert variants["thickness 29.8 mm"].thickness == 0.0298


# --- the side camera ---------------------------------------------------------------------------


def _fake_frames(n_total: int, starts: dict[int, int], *, steps: tuple[int, ...] = (), seed=0):
    """Gray 24x32 frames: noise, a dark lid whose edge moves 1 px per frame from each start, and
    global brightness steps (auto exposure) at ``steps``."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(60, 200, (24, 32))
    for n in range(n_total):
        img = base.copy()
        for s in starts.values():
            if s <= n < s + 25:
                img[:, : n - s + 1] = 20.0  # the edge has moved n - s + 1 columns at frame n
        img += 15.0 * sum(n >= k for k in steps)
        yield np.clip(img + rng.normal(0.0, 0.8, img.shape), 0, 255).astype(np.uint8)


def test_region_change_finds_the_lid_onset_in_each_window():
    lid = {0: 60, 1: 220}
    windows = {0: (20, 130), 1: (170, 280)}
    signals, n_read = ld.region_change(_fake_frames(300, lid, steps=(40, 190)), windows)
    assert n_read == 300
    for key, (n_ref, n_last) in windows.items():
        sig = signals[key]
        assert len(sig) == n_last - n_ref + 1 and sig[0] == 0.0
        idx, thr = ld.lid_onset(sig, ld.OnsetRule())
        assert idx is not None and thr >= ld.OnsetRule().floor
        assert 0 <= (n_ref + idx) - lid[key] <= 2


def test_no_onset_when_only_the_brightness_changes():
    signals, _ = ld.region_change(_fake_frames(200, {}, steps=(80,)), {0: (40, 190)})
    idx, _ = ld.lid_onset(signals[0], ld.OnsetRule())
    assert idx is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="system ffmpeg not found")
def test_iter_gray_streams_every_frame_with_the_crop(tmp_path):
    video = tmp_path / "test.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=30"]
        + ["-frames:v", "12", "-c:v", "ffv1", str(video)],
        check=True,
    )
    reader = dd.FfmpegVideo(decoder=None)
    full = list(reader.iter_gray(video, (0, 0, 64, 48)))
    crop = list(reader.iter_gray(video, (8, 4, 40, 36)))  # x0, y0, x1, y1
    assert len(full) == len(crop) == 12
    assert crop[0].shape == (32, 32) and crop[0].dtype == np.uint8
    for f, c in zip(full, crop, strict=True):
        np.testing.assert_array_equal(c, f[4:36, 8:40])
    assert not np.array_equal(full[0], full[-1])


# --- end to end in the real layout -------------------------------------------------------------

EPISODES = (
    {"phi0": math.radians(60.0), "yaw": math.radians(185.0), "hinge_xy": np.array([-0.30, -0.07])},
    {
        "phi0": math.radians(55.0),
        "yaw": math.radians(195.0),
        "hinge_xy": np.array([-0.31, -0.09]),
        "free_descent": 0.03,  # 15 frames in the air before contact: the camera sees it
        "n_dwell": 0,
    },
    {"phi0": math.radians(70.0), "yaw": math.radians(180.0), "hinge_xy": np.array([-0.29, -0.08])},
)


def _joints_for(p: np.ndarray, R_tool: np.ndarray) -> np.ndarray:
    T = make_T(np.repeat(R_tool[None], len(p), axis=0), p)
    q0 = initial_configuration(T[0], HOME)
    res = track_path(T[1:], q0, dt=1.0 / FPS)
    assert res.converged.all()
    return np.vstack([q0, res.q])


@pytest.fixture(scope="module")
def pushes():
    return [synthetic_push(**kw) for kw in EPISODES]


@pytest.fixture(scope="module")
def push_data(tmp_path_factory, pushes):
    """Three synthetic closes written in the lab layout; joints from IK, home rows added."""
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    from test_twin_demo_check import build_synthetic, write_synthetic

    lengths = tuple(len(p) + 3 for _, p, _, _ in pushes)  # + frame 0 and the last two (home)
    ds = build_synthetic(lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    for (_, p, _, t), s, n in zip(pushes, starts, lengths, strict=True):
        q = _joints_for(p, t["R_tool"])
        for key in ("observation.state", "action"):
            ds["joints"][key][s + 1 : s + n - 2, :6] = q
    return dd.load_demo_data(write_synthetic(tmp_path_factory.mktemp("lid"), ds))


class FakeStream:
    """``iter_gray`` over the whole side-camera file: the lid moves at each episode's contact."""

    def __init__(self, data: dd.DemoData, pushes):
        self.total = len(data.index)
        self.starts = {}  # decode index where the lid starts to move
        for e, (_, _, _, t) in enumerate(pushes):
            first = int(data.rows(e)[0])
            self.starts[e] = first + 1 + t["contact"]  # frame 0 is a home row: path index + 1
        self.paths: list[Path] = []

    def iter_gray(self, path, box):
        self.paths.append(Path(path))
        return _fake_frames(self.total, self.starts)


SPLIT = Split(fit=(0, 2), calibration=(1,), eval_episodes=(2,), seed=0)


def test_tcp_path_uses_the_measured_joints_without_home_rows(push_data, pushes):
    for e, (frames, p, _, _) in enumerate(pushes):
        path = ld.tcp_path(push_data, e)
        np.testing.assert_array_equal(path.frames, frames)
        np.testing.assert_allclose(path.p, p, atol=2e-6)
        assert path.tool_z.shape == p.shape


def test_run_recovers_each_episode_in_the_real_layout(push_data, pushes):
    stream = FakeStream(push_data, pushes)
    rep = ld.run_lid_geometry(push_data, SPLIT, video=stream)
    assert len(stream.paths) == 1  # one pass over the side-camera file
    assert stream.paths[0].parent.parent.name == ld.SIDE_CAMERA
    assert rep.video_frames_read == len(push_data.index)
    assert [ep.episode for ep in rep.episodes] == [0, 1, 2]
    for ep, (frames, _, _, t) in zip(rep.episodes, pushes, strict=True):
        assert ep.half == SPLIT.half_of(ep.episode)
        assert ep.segment.found
        assert abs(ep.segment.start_frame - frames[t["start"]]) <= 3
        assert ep.segment.z_lowest == pytest.approx(t["z_closed"], abs=1e-5)
        assert ep.gaps["base"] == pytest.approx(0.0, abs=1e-5)  # generated as assumed
        assert ep.gaps["table height +1 cm"] == pytest.approx(ep.gaps["base"] - 0.01)
        # the camera sees the lid move 0-2 frames after the contact
        assert ep.onset_frame is not None and 0 <= ep.onset_frame - frames[t["contact"]] <= 2
        late = t["contact"] - t["start"]  # frames in the air before contact
        assert late - 3 <= ep.camera_offset <= late + 5  # positive: the camera sees it later
    assert [c.name for c in rep.criteria] == ["descent found"]  # the camera is report only
    assert rep.criteria[0].value == 3 and rep.criteria[0].limit == 35
    assert not rep.ok  # 3 episodes cannot reach 35 of 40
    assert set(rep.groups) == {"fit", "calibration", "all"}
    assert rep.groups["fit"]["z_closed_mm"]["n"] == 2
    assert rep.groups["all"]["camera_offset_frames"]["n"] == 3
    blob = json.loads(json.dumps(rep.to_json()))
    assert blob["episodes"][1]["camera"]["offset_frames"] >= 12
    assert "table height +1 cm" in blob["gap_sensitivity"]
    assert blob["assumptions"]["thickness"] == BASE.thickness


def test_run_without_video_skips_the_camera(push_data):
    rep = ld.run_lid_geometry(push_data, SPLIT, video=None)
    assert all(ep.onset_frame is None for ep in rep.episodes)
    assert rep.camera is None and rep.criteria[0].value == 3


# --- WP 6.3 fix (2 Dec, wp23_scene_spec.md Step 0a): circular statistics of the descent yaw -----

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "laptop_geometry_from_demos.py"


def _wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def test_yaw_statistics_are_circular():
    """Yaws on both sides of +-180 deg: circular mean 180 deg, circular std about 2 deg (spec 0a).

    The linear mean of these four values is 0 deg.
    """
    values = [{"descent_yaw_deg": y} for y in (179.0, -179.0, 177.0, -177.0)]
    st = ld.group_stats(values)["descent_yaw_deg"]
    assert st["n"] == 4
    assert abs(_wrap180(st["mean"] - 180.0)) <= 0.01
    assert -180.0 < st["mean"] <= 180.0
    R = (math.cos(math.radians(1.0)) + math.cos(math.radians(3.0))) / 2  # mean resultant length
    assert st["R"] == pytest.approx(R, abs=1e-12)
    assert st["std"] == pytest.approx(math.degrees(math.sqrt(-2.0 * math.log(R))), abs=1e-9)
    assert 1.5 < st["std"] < 2.5  # "about 2 deg" (2.24)
    # median, min and max of the values unwrapped to the circular mean +- 180 deg
    assert st["median"] == pytest.approx(180.0, abs=1e-9)
    assert st["min"] == pytest.approx(177.0, abs=1e-9)
    assert st["max"] == pytest.approx(183.0, abs=1e-9)


def test_other_statistics_stay_linear():
    values = [{"start_x_mm": x, "descent_yaw_deg": x} for x in (179.0, -179.0, 177.0, -177.0)]
    st = ld.group_stats(values)
    assert st["start_x_mm"]["mean"] == pytest.approx(0.0, abs=1e-12)
    assert st["start_x_mm"]["min"] == -179.0 and st["start_x_mm"]["max"] == 179.0
    assert "R" not in st["start_x_mm"]
    assert abs(_wrap180(st["descent_yaw_deg"]["mean"] - 180.0)) <= 0.01


def test_circular_statistics_skip_missing_values():
    st = ld.circular_stats([170.0, None, math.nan, -170.0])
    assert st["n"] == 2
    assert abs(_wrap180(st["mean"] - 180.0)) <= 1e-9
    empty = ld.circular_stats([None, math.nan])
    assert empty["n"] == 0 and math.isnan(empty["mean"]) and math.isnan(empty["std"])
    one = ld.circular_stats([-90.0])
    assert one["n"] == 1 and one["mean"] == pytest.approx(-90.0) and one["std"] == 0.0


def test_run_reports_the_yaw_statistics_circular(push_data):
    rep = ld.run_lid_geometry(push_data, SPLIT, video=None)
    yaws = [ld._yaw_deg(ep.segment.horizontal_dir) for ep in rep.episodes if ep.segment.found]
    assert rep.groups["all"]["descent_yaw_deg"] == ld.circular_stats(yaws)
    assert rep.groups["all"]["start_x_mm"] == ld._stats(
        [ep.segment.p_start[0] * 1e3 for ep in rep.episodes if ep.segment.found]
    )


def _load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("laptop_geometry_from_demos", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_restat_recomputes_only_the_yaw_statistics_from_the_csv(push_data, tmp_path):
    """``--restat``: geometry.json's pooled statistics from episodes.csv, no detection re-run."""
    script = _load_script()
    rep = ld.run_lid_geometry(push_data, SPLIT, video=None)
    blob = rep.to_json()
    script.write_tables(tmp_path, blob)
    good = json.loads((tmp_path / "geometry.json").read_text())
    # the file as run 2 wrote it: linear yaw statistics
    for group in ("fit", "calibration", "all"):
        yaws = [
            e["descent_yaw_deg"]
            for e in blob["episodes"]
            if e["found"] and (group == "all" or e["half"] == group)
        ]
        blob["groups"][group]["descent_yaw_deg"] = ld._stats(yaws)
    (tmp_path / "geometry.json").write_text(json.dumps(blob, indent=1, allow_nan=True))

    changed = script.restat(tmp_path)
    fixed = json.loads((tmp_path / "geometry.json").read_text())
    assert changed == ["descent_yaw_deg"]
    assert fixed["groups"] == good["groups"]
    assert fixed["episodes"] == good["episodes"]
    assert any("restat" in n for n in fixed["notes"])


def test_restat_refuses_when_a_linear_statistic_differs(push_data, tmp_path):
    script = _load_script()
    blob = ld.run_lid_geometry(push_data, SPLIT, video=None).to_json()
    script.write_tables(tmp_path, blob)
    blob["groups"]["all"]["drop_mm"]["mean"] += 1.0  # the csv no longer matches the json
    (tmp_path / "geometry.json").write_text(json.dumps(blob, indent=1, allow_nan=True))
    before = (tmp_path / "geometry.json").read_text()
    with pytest.raises(ValueError, match="drop_mm"):
        script.restat(tmp_path)
    assert (tmp_path / "geometry.json").read_text() == before  # nothing written
