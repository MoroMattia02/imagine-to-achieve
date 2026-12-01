"""WP 6.1: data checker and T2 demo check (roadmap section 7a, items 2-3; G2, V14, V24, V25).

Every test runs on a synthetic dataset written in the layout of the real laptop dataset
(LeRobot v3: ``meta/info.json``, ``meta/episodes``, ``data/chunk-000/file-000.parquet`` and the
joint backup). The synthetic episodes copy the real data's peculiarities: EEF poses with |r| near
pi (unwrapped, so |r| > pi occurs), gripper k/255, home-target rows at frame 0 and the last two
frames, measured joints lagging the commanded ones, a constant tool-frame offset of the recorded
state, and one episode whose state rotation vector sits on the other branch.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")  # the policy's pose_utils (third_party/cosmos_framework)
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from twin import demo_check as dc  # noqa: E402
from twin import demo_data as dd  # noqa: E402
from twin.actions import AdapterConfig  # noqa: E402
from twin.conformal import split_fit_calibration, split_fit_calibration_stratified  # noqa: E402
from twin.repo_import import POLICY_DATASET_PATH, load_policy_window_methods  # noqa: E402
from twin.robot import fk  # noqa: E402
from twin.transforms import make_T, rotvec_to_matrix, so3_log  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FPS = 30
LAG = 5
LENGTHS = (194, 240, 170)  # 194: a chunk at 128 would end on frame 192, a home row
OTHER_BRANCH_EPISODE = 1
HOME = np.array([0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
HOME_EEF_ROTVEC = np.array([-2.172, -2.172, 0.0])  # the real home rows' conversion artefact (V25)
CAMS = dd.CAMERA_KEYS
EEF_NAMES = list(dd.EEF_NAMES)
JOINT_NAMES = [f"joint_{i}" for i in range(6)] + ["gripper_qpos"]


# --- the synthetic dataset -------------------------------------------------------------------


def _closest_branch(r: np.ndarray, ref: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(r)
    unit = r / n if n > 1e-12 else np.zeros(3)
    cands = [r, r - 2 * np.pi * unit, r + 2 * np.pi * unit]
    return min(cands, key=lambda c: float(np.sum((c - ref) ** 2)))


def _continuous_rotvecs(R: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = np.empty((len(R), 3))
    for i, Ri in enumerate(R):
        out[i] = ref = _closest_branch(so3_log(Ri), ref)
    return out


def _episode(e: int, length: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(100 + e)
    t = np.arange(length) / FPS
    q_start = HOME + rng.uniform(-0.04, 0.04, 6)
    amp = rng.uniform(0.05, 0.12, 6) * rng.choice([-1.0, 1.0], 6)
    freq = rng.uniform(0.05, 0.12, 6)
    motion = q_start + amp * (1 - np.cos(2 * np.pi * freq * t[:, None])) / 2
    home = [0, length - 2, length - 1]
    q_cmd = motion.copy()
    q_cmd[home] = HOME
    q_meas = motion[np.clip(np.arange(length) - LAG, 1, length - 3)]

    T_cmd = fk(q_cmd)
    offset = make_T(rotvec_to_matrix(np.array([0.0, 0.01, 0.0])), np.array([7e-4, 5e-4, 9e-4]))
    T_state = fk(q_meas) @ offset
    r_action = _continuous_rotvecs(T_cmd[:, :3, :3], np.array([-2.2, -2.2, 0.0]))
    r_action[home] = HOME_EEF_ROTVEC
    state_ref = (
        np.array([2.2, 2.2, 0.0]) if e == OTHER_BRANCH_EPISODE else np.array([-2.2, -2.2, 0])
    )
    r_state = _continuous_rotvecs(T_state[:, :3, :3], state_ref)

    g_action = np.ones(length)
    g_state = np.full(length, 229 / 255)
    return {
        "action": np.column_stack([T_cmd[:, :3, 3], r_action, g_action]),
        "state": np.column_stack([T_state[:, :3, 3], r_state, g_state]),
        "joint_action": np.column_stack([q_cmd, g_action]),
        "joint_state": np.column_stack([q_meas, g_state]),
    }


def _features(names: list[str]) -> dict:
    vec = {"dtype": "float32", "shape": [7], "names": {"waypoint": names}}
    video = {
        "dtype": "video",
        "shape": [480, 640, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.height": 480,
            "video.width": 640,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": 30,
            "video.channels": 3,
            "has_audio": False,
        },
    }
    scalar = {"dtype": "int64", "shape": [1], "names": None}
    feats = {"action": dict(vec), "observation.state": copy.deepcopy(vec)}
    feats["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    for cam in CAMS:
        feats[cam] = copy.deepcopy(video)
    feats["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for k in ("frame_index", "episode_index", "index", "task_index"):
        feats[k] = dict(scalar)
    return feats


def build_synthetic(lengths=LENGTHS) -> dict:
    """The dataset as Python objects; ``write_synthetic`` writes it. Tests mutate it in between."""
    eps = [_episode(e, n) for e, n in enumerate(lengths)]
    ep_index = np.concatenate([np.full(n, e) for e, n in enumerate(lengths)])
    frame = np.concatenate([np.arange(n) for n in lengths])
    rows = {
        "action": np.concatenate([x["action"] for x in eps]),
        "observation.state": np.concatenate([x["state"] for x in eps]),
        "next.done": np.concatenate([np.arange(n) == n - 1 for n in lengths]),
        "timestamp": (frame / FPS).astype(np.float32),
        "frame_index": frame,
        "episode_index": ep_index,
        "index": np.arange(len(frame)),
        "task_index": np.zeros(len(frame), dtype=np.int64),
    }
    joints = dict(rows)
    joints["action"] = np.concatenate([x["joint_action"] for x in eps])
    joints["observation.state"] = np.concatenate([x["joint_state"] for x in eps])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    episodes = {
        "episode_index": np.arange(len(lengths)),
        "tasks": [["Close the laptop"]] * len(lengths),
        "length": np.array(lengths),
        "dataset_from_index": starts,
        "dataset_to_index": starts + np.array(lengths),
    }
    for cam in CAMS:
        episodes[f"videos/{cam}/chunk_index"] = np.zeros(len(lengths), dtype=np.int64)
        episodes[f"videos/{cam}/file_index"] = np.zeros(len(lengths), dtype=np.int64)
        episodes[f"videos/{cam}/from_timestamp"] = starts / FPS
        episodes[f"videos/{cam}/to_timestamp"] = (starts + np.array(lengths)) / FPS
    info = {
        "codebase_version": "v3.0",
        "robot_type": "ur5",
        "total_episodes": len(lengths),
        "total_frames": int(sum(lengths)),
        "total_tasks": 1,
        "fps": FPS,
        "splits": {"train": f"0:{len(lengths)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": _features(EEF_NAMES),
    }
    info_joints = copy.deepcopy(info)
    for key in ("action", "observation.state"):
        info_joints["features"][key]["names"] = {"waypoint": JOINT_NAMES}
    return {
        "rows": rows,
        "joints": joints,
        "episodes": episodes,
        "info": info,
        "info_joints": info_joints,
    }


def _to_table(cols: dict) -> pa.Table:
    arrays = {}
    for name, v in cols.items():
        if isinstance(v, list):
            arrays[name] = pa.array(v)
        elif v.ndim == 2:
            flat = pa.array(v.astype(np.float32).ravel())
            arrays[name] = pa.FixedSizeListArray.from_arrays(flat, v.shape[1])
        else:
            arrays[name] = pa.array(v)
    return pa.table(arrays)


def write_synthetic(root: Path, ds: dict) -> Path:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(ds["info"], indent=1))
    (root / f"meta/info.json{dd.JOINT_BACKUP_SUFFIX}").write_text(json.dumps(ds["info_joints"]))
    pq.write_table(_to_table(ds["episodes"]), root / "meta/episodes/chunk-000/file-000.parquet")
    data = root / "data/chunk-000/file-000.parquet"
    pq.write_table(_to_table(ds["rows"]), data)
    pq.write_table(_to_table(ds["joints"]), Path(f"{data}{dd.JOINT_BACKUP_SUFFIX}"))
    png = root / f"images/{CAMS[0]}/episode-000000/frame-000000.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"")  # the fake video tools below never read it
    return root


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory) -> Path:
    return write_synthetic(tmp_path_factory.mktemp("laptop"), build_synthetic())


@pytest.fixture(scope="module")
def data(synthetic_root) -> dd.DemoData:
    return dd.load_demo_data(synthetic_root)


EXPECTED = dd.ExpectedLayout(n_episodes=len(LENGTHS))


def test_the_synthetic_dataset_looks_like_the_real_one(data):
    """Guards the fixture itself: |r| crosses pi but stays in the real range [2.93, 3.30]."""
    r = np.linalg.norm(data.action[:, 3:6], axis=1)
    keep = ~dd.home_target_mask(data)
    assert r[keep].max() > np.pi and r[keep].min() > 2.9 and r[keep].max() < 3.31
    assert np.all(data.action[:, 3][keep] < 0)  # every action on the rx < 0 branch
    assert data.joint_action is not None and data.joint_state is not None


# --- data checker ----------------------------------------------------------------------------


def test_checker_accepts_the_synthetic_layout(data):
    report = dd.check_layout(data, EXPECTED)
    assert report.ok, report.errors
    assert report.facts["fps"] == FPS
    assert report.facts["home_rows"] == 3 * len(LENGTHS)
    assert report.facts["rotvec_norm_max"] > math.pi
    assert report.facts["other_branch_episodes"] == [OTHER_BRANCH_EPISODE]


def _set_row(ds, key, e, f, col, value, *, joints=False):
    table = ds["joints" if joints else "rows"]
    row = int(np.flatnonzero((table["episode_index"] == e) & (table["frame_index"] == f))[0])
    table[key] = table[key].copy()
    table[key][row, col] = value


MUTATIONS = {
    "fps": (lambda ds: ds["info"].update(fps=15), "fps"),
    "gripper": (lambda ds: _set_row(ds, "observation.state", 0, 10, 6, 0.5013), "k/255"),
    "camera_alignment": (
        lambda ds: ds["episodes"][f"videos/{CAMS[2]}/from_timestamp"].__setitem__(1, 7.0),
        "from_timestamp",
    ),
    "state_names": (
        lambda ds: ds["info"]["features"]["observation.state"]["names"].update(
            waypoint=["x", "y", "z", "qx", "qy", "qz", "qw"]
        ),
        "names",
    ),
    "missing_camera": (lambda ds: ds["info"]["features"].pop(CAMS[1]), "camera"),
    "home_rows": (
        lambda ds: [_set_row(ds, "action", 0, 5, j, HOME[j], joints=True) for j in range(6)],
        "home",
    ),
    "timestamp": (
        lambda ds: ds["rows"].__setitem__(
            "timestamp", ds["rows"]["timestamp"] + np.float32(0.01) * (ds["rows"]["index"] == 7)
        ),
        "timestamp",
    ),
    "rotvec_norm": (lambda ds: _set_row(ds, "action", 2, 40, 3, -3.6), "rotvec"),
    "fk": (lambda ds: _set_row(ds, "action", 1, 50, 2, 0.4, joints=True), "FK"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_checker_flags_layout_errors(tmp_path, name):
    mutate, needle = MUTATIONS[name]
    ds = build_synthetic()
    mutate(ds)
    report = dd.check_layout(dd.load_demo_data(write_synthetic(tmp_path, ds)), EXPECTED)
    assert not report.ok
    assert any(needle in e for e in report.errors), report.errors


class FakeVideo:
    """Stands in for ffprobe/ffmpeg: every camera file is AV1 640x480 at 30 fps."""

    def __init__(self, total_frames: int, swap_channels: bool = False):
        self.total = total_frames
        self.swap = swap_channels
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 256, (480, 640, 3)).astype(np.float64)
        self.calls: list[tuple[str, int]] = []

    def probe(self, path: Path) -> dict:
        return {
            "codec_name": "av1",
            "width": 640,
            "height": 480,
            "r_frame_rate": "30/1",
            "nb_frames": str(self.total),
            "pix_fmt": "yuv420p",
        }

    def read_frame(self, path: Path, n: int) -> np.ndarray:
        self.calls.append((Path(path).parent.parent.name, n))
        return self.frame[..., ::-1] if self.swap else self.frame

    def read_png(self, path: Path) -> np.ndarray:
        return self.frame


def test_video_checks_pass_with_matching_frames(data):
    video = FakeVideo(len(data.timestamp))
    report = dd.check_layout(data, EXPECTED, video=video)
    assert report.ok, report.errors
    assert video.calls == [(CAMS[0], 0)]  # episode 0, frame 0 -> decode index 0
    assert report.facts["rgb_mse"] == 0.0


def test_video_checks_flag_swapped_channels_and_wrong_codec(data):
    report = dd.check_layout(data, EXPECTED, video=FakeVideo(len(data.timestamp), True))
    assert not report.ok and any("RGB" in e for e in report.errors), report.errors

    class Wrong(FakeVideo):
        def probe(self, path):
            return {**super().probe(path), "codec_name": "h264", "r_frame_rate": "15/1"}

    report = dd.check_layout(data, EXPECTED, video=Wrong(len(data.timestamp)))
    assert any("codec" in e for e in report.errors) and any("fps" in e for e in report.errors)


def test_home_rows_are_frame_0_and_the_last_two(data):
    mask = dd.home_target_mask(data)
    for e, n in enumerate(LENGTHS):
        rows = data.rows(e)
        assert np.flatnonzero(mask[rows]).tolist() == [0, n - 2, n - 1]
    # Without the joint backup the EEF position of FK(home) finds the same rows.
    no_joints = dd.load_demo_data(data.root, joint_backup=None)
    assert np.array_equal(dd.home_target_mask(no_joints), mask)


def test_branch_report_compares_by_geodesic_angle(data):
    report = dd.rotvec_branches(data)
    assert report.episodes == [OTHER_BRANCH_EPISODE]
    rows = report.rows
    assert rows.sum() > 0 and np.all(data.episode_index[rows] == OTHER_BRANCH_EPISODE)
    # Same rotation (up to the 0.01 rad state offset and the lag), far apart as vectors.
    assert np.all(report.euclidean[rows] > np.pi)
    assert np.all(report.geodesic[rows] < 0.1)


# --- the policy's 10-D actions ---------------------------------------------------------------


def test_policy_windows_run_the_production_methods(data):
    methods = load_policy_window_methods()
    for fn in (
        methods.build_index,
        methods.select_observation_rows,
        methods.build_relative_eef_action,
    ):
        assert fn.__code__.co_filename == str(POLICY_DATASET_PATH)

    win = dc.policy_windows(data, 0)
    n = LENGTHS[0]
    assert win.starts.tolist() == list(range(n - 64))  # t + 32/15 s <= last timestamp
    assert np.array_equal(win.rows - win.rows[:, :1], np.tile(2 * np.arange(33), (len(win), 1)))
    assert win.actions.shape == (n - 64, 32, 10) and win.actions.dtype == np.float32

    # The same window built directly from pose_utils (as scripts/validate_push_t_demo_chain.py).
    from twin.repo_import import load_pose_utils

    pu = load_pose_utils()
    rows = data.rows(0)[win.rows[7]]
    anchor, future = data.state[rows[0]].astype(np.float32), data.action[rows[1:]]
    way = np.concatenate([anchor[None], future.astype(np.float32)])
    poses = pu.build_abs_pose_from_components(way[:, :3], way[:, 3:6], "axisangle")
    rel = pu.pose_abs_to_rel(poses, rotation_format="rot6d", pose_convention="backward_framewise")
    expected = np.concatenate([rel, future[:, 6:7]], axis=-1).astype(np.float32)
    assert np.array_equal(win.actions[7], expected)


def test_round_trip_recovers_the_waypoints_to_float32(data):
    home = dd.home_target_mask(data)
    for e in range(len(LENGTHS)):
        rt = dc.round_trip(data, dc.policy_windows(data, e), home)
        t = dc.THRESHOLDS
        assert rt.pos_err[rt.valid].max() <= t.round_trip_pos_max
        assert rt.rot_err[rt.valid].max() <= t.round_trip_rot_max
        assert np.median(rt.rot_err[rt.valid]) <= t.round_trip_rot_median
        assert rt.grip_err[rt.valid].max() <= t.round_trip_gripper_max
        # Home targets (the last two frames) never enter the statistics.
        target_rows = data.rows(e)[rt.windows.rows[:, 1:]]
        assert not np.any(rt.valid & home[target_rows])


@pytest.mark.parametrize("change", [{"translation_frame": "world"}, {"rotation_mode": "world"}])
def test_round_trip_catches_a_wrong_convention(data, change):
    rt = dc.round_trip(
        data, dc.policy_windows(data, 0), dd.home_target_mask(data), adapter=AdapterConfig(**change)
    )
    worst = max(rt.pos_err[rt.valid].max(), rt.rot_err[rt.valid].max())
    assert worst > 1e-3


def test_conditioning_keeps_the_anchor_and_puts_targets_on_the_short_branch(data):
    """V24: what production hands Ctrl-World for a first frame on the other branch."""
    win = dc.policy_windows(data, OTHER_BRANCH_EPISODE)
    cb = dc.conditioning_branches(data, win)
    anchors = data.state[data.rows(OTHER_BRANCH_EPISODE)[win.starts], 3:6].astype(np.float32)
    assert np.allclose(cb.first_rotvec, anchors, atol=0)  # passed through unchanged
    assert np.all(anchors[:, 0] > 0)
    assert cb.target_norm_max <= np.pi + 1e-5  # quaternion -> axis-angle keeps |r| <= pi
    # A converted target lands on the other branch from the recorded one exactly when the
    # recorded |r| is above pi, so the conditioning jumps where the targets cross |r| = pi.
    assert cb.flipped_vs_recorded == pytest.approx(cb.above_pi_recorded, abs=1e-3)
    assert 0 < cb.windows_with_jump < len(win)
    same = dc.conditioning_branches(data, dc.policy_windows(data, 0))
    assert same.flipped_vs_recorded == pytest.approx(same.above_pi_recorded, abs=1e-3)


# --- tracking and lag ------------------------------------------------------------------------


def test_tracking_follows_the_commanded_joints(data):
    home = dd.home_target_mask(data)
    for e, n in enumerate(LENGTHS):
        tr = dc.track_episode(data, e)
        assert tr.n_chunks == (n - 3) // 64
        assert len(tr.frames) == 64 * tr.n_chunks
        assert not home[data.rows(e)[tr.frames]].any()
        assert np.all(tr.converged)
        assert np.median(tr.pos_err) < dc.THRESHOLDS.tracking_pos_median
        # Even frames are recorded waypoints: tracked to IK precision.
        even = (tr.frame_in_chunk % 2) == 0
        assert tr.pos_err[even].max() < 1e-5


def test_lag_fit_recovers_the_synthetic_lag(data):
    fit = dc.fit_lag(data, [0, 1, 2], max_lag=10)
    assert fit.lag == LAG
    assert fit.curve.shape == (11,) and int(np.argmin(fit.curve)) == LAG
    err = dc.lag_errors(data, [0, 1, 2], fit.lag)
    assert np.median(err.pos) < 1e-9


# --- split and report ------------------------------------------------------------------------


def test_stratified_split_keeps_each_stratum_balanced():
    train = [i for i in range(40) if i not in (6, 7, 14, 20, 26, 31, 32, 37)]
    evals = [6, 7, 14, 20, 26, 31, 32, 37]
    fit, cal = split_fit_calibration_stratified([train, evals], seed=3)
    assert len(fit) == len(cal) == 20
    assert len(set(fit) & set(evals)) == len(set(cal) & set(evals)) == 4
    assert sorted(fit + cal) == list(range(40)) and not set(fit) & set(cal)
    assert (fit, cal) == split_fit_calibration_stratified([train, evals], seed=3)
    assert (fit, cal) != split_fit_calibration_stratified([train, evals], seed=4)
    # Each stratum is split exactly as split_fit_calibration splits it.
    tf, tc = split_fit_calibration(train, seed=3)
    assert set(tf) <= set(fit) and set(tc) <= set(cal)
    with pytest.raises(ValueError):
        split_fit_calibration_stratified([[1, 2], [2, 3]], seed=0)


def test_the_stored_close_split():
    from rlinf_modified.tasks import _CLOSE_EVAL

    split = dc.load_split(REPO / "configs/close_twin_split.json")
    assert len(split.fit) == len(split.calibration) == 20
    assert sorted(split.fit + split.calibration) == list(range(40))
    assert tuple(split.eval_episodes) == _CLOSE_EVAL
    for half in (split.fit, split.calibration):
        assert len(set(half) & set(_CLOSE_EVAL)) == 4
    assert split.half_of(6) in ("fit", "calibration")
    assert isinstance(split.seed, int)


def test_summary_statistics():
    s = dc.summarize(np.arange(101.0))
    assert s == {"n": 101, "median": 50.0, "p95": 95.0, "max": 100.0}
    assert dc.summarize(np.array([]))["n"] == 0


def test_demo_check_report_end_to_end(data):
    split = dc.Split(fit=(0, 2), calibration=(1,), eval_episodes=(1,), seed=0)
    report = dc.run_demo_check(data, split, max_lag=10)
    assert report.passed, [c for c in report.checks if not c.passed]
    assert report.lag.lag == LAG
    assert [r.episode for r in report.episodes] == [0, 1, 2]
    assert [r.half for r in report.episodes] == ["fit", "calibration", "fit"]
    assert report.episodes[1].other_branch and report.episodes[1].eval_episode
    for group in ("fit", "calibration", "all"):
        for metric in dc.METRICS:
            assert report.distributions[group][metric]["n"] > 0, (group, metric)
        d = report.distributions[group]
        assert d["tracking_pos_waypoint_m"]["max"] < 1e-5  # recorded waypoints: IK precision
        assert (
            d["tracking_pos_waypoint_m"]["n"]
            + d["tracking_pos_interp_m"]["n"]
            + d["tracking_pos_frame1_m"]["n"]
        ) == d["tracking_pos_m"]["n"]
    json.dumps(report.to_json())  # serialisable
    # A threshold that cannot be met is reported as failed, not relaxed.
    strict = dc.Thresholds(tracking_pos_median=1e-12)
    report = dc.run_demo_check(data, split, thresholds=strict, max_lag=10)
    failed = [c for c in report.checks if not c.passed]
    assert not report.passed and {c.name for c in failed} == {"tracking_pos_median"}
