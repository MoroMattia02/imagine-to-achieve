"""T2 demo check on the recorded laptop demonstrations (WP 6.1; V14 as re-specified on 30 Nov).

The recorded ``action`` is not a policy action: it is an absolute EEF waypoint at 30 Hz. The check
therefore runs the whole chain the policy and the twin share:

1. **The policy's 10-D actions**, built exactly as the Cosmos policy's dataset builds them
   (``UR5EEFLeRobotDataset._build_index``, ``_select_observation_rows`` and
   ``_build_relative_eef_action``, compiled from the vendored source by
   ``twin.repo_import.load_policy_window_methods``): anchor = recorded **state** at the window
   start, targets = recorded **action** waypoints at t + i/15 s, i = 1..32, ``backward_framewise``
   relative poses with rot6d -> ``policy_windows``.
2. **Round trip**: ``twin.actions.actions_to_eef_targets`` (the production conversion, float32)
   turns them back into 15 Hz waypoints, which must equal the recorded ones to float32 precision
   -> ``round_trip``. Rotations are compared by geodesic angle only (|r| > pi occurs, and
   production returns the short rotation vector, |r| <= pi).
3. **Tracking**: ``ActionsToJoints`` (W = B, so ``T_WB`` is the identity, V4) solves IK for the
   64 targets at 30 Hz of each rollout-aligned chunk (starts 0, 64, 128, ... of an episode, as a
   rollout would cut it); the joints are compared with the **commanded** joints of the joint
   backup -> ``track_episode``.
4. **Lag**: an integer shift between commanded and **measured** joints, fitted on the fitting
   half -> ``fit_lag``; then commanded vs measured and twin vs measured at that lag.

Home-target rows (frame 0 and the last two frames, V25) are never a target: windows that reach
them are masked, and tracked chunks stop before them. ``run_demo_check`` reports per episode and
as distributions (median, p95, max) for the fitting half, the calibration half and all, and
compares them with ``Thresholds`` fixed before the real run (``docs/thesis/progress.md``).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from twin.actions import ActionsToJoints, AdapterConfig, EEFTargets, actions_to_eef_targets
from twin.demo_data import (
    ACTION_KEY,
    STATE_KEY,
    DemoData,
    home_target_mask,
    rotvec_branches,
)
from twin.repo_import import load_policy_window_methods
from twin.robot import fk
from twin.transforms import geodesic_angle, rotvec_to_matrix

POLICY_FPS = 15.0  # UR5EEFLeRobotDataset(fps=15.0), the policy's action rate
CHUNK = 32  # actions per policy chunk (chunk_length)
CTRL_STEPS = 64  # 30 Hz targets per chunk
POSE_CONVENTION = "backward_framewise"
# UR5EEFLeRobotDataset's defaults; the production policy config (F2, not delivered) may set
# other values (check).
WINDOW_TOLERANCE_S = 2e-4
SAMPLE_STRIDE = 1

# Production conversion settings. The gripper clip needs Ctrl-World's stat.json (F5, missing);
# the round trip compares the unclipped command, which is what the policy's actions encode.
DEMO_ADAPTER = AdapterConfig()


@dataclass(frozen=True)
class Thresholds:
    """Pass thresholds, fixed on 1 Dec 2026 before the first run on the real data.

    Round trip (10-D -> 15 Hz waypoints, every policy window, home targets excluded): float32
    precision. Position: 32 chained float32 steps on coordinates below 1 m stay below about
    4e-6 m. Rotation: about 1e-6 rad away from pi; near pi the production rotation-vector
    extraction (``_rotation_matrix_to_quat``: ``sqrt(1 + trace)`` in float32, clamped at 1e-8)
    loses precision, up to about 5e-4 rad, so the max gets 1e-3 rad and the median 1e-5 rad.
    The gripper is a float32 passthrough. Tracking: the twin's joints against the commanded
    joints, median EEF position error below 1 mm.
    """

    round_trip_pos_max: float = 1e-5  # m
    round_trip_rot_max: float = 1e-3  # rad
    round_trip_rot_median: float = 1e-5  # rad
    round_trip_gripper_max: float = 1e-6
    tracking_pos_median: float = 1e-3  # m, strict "<"


THRESHOLDS = Thresholds()


# --- the split (O25, V15) --------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    fit: tuple[int, ...]
    calibration: tuple[int, ...]
    eval_episodes: tuple[int, ...]
    seed: int
    rule: str = ""

    def half_of(self, episode: int) -> str:
        if episode in self.fit:
            return "fit"
        if episode in self.calibration:
            return "calibration"
        raise KeyError(f"episode {episode} is in neither half")


def load_split(path: Path | str) -> Split:
    """The stored fit/calibration split (``configs/close_twin_split.json``)."""
    d = json.loads(Path(path).read_text())
    return Split(
        fit=tuple(int(e) for e in d["fit"]),
        calibration=tuple(int(e) for e in d["calibration"]),
        eval_episodes=tuple(int(e) for e in d["eval_episodes"]),
        seed=int(d["seed"]),
        rule=d.get("rule", ""),
    )


# --- 1. the policy's 10-D actions ------------------------------------------------------------


@dataclass
class PolicyWindows:
    """Policy training windows of one episode. Frames are local (0 = the episode's frame 0)."""

    episode: int
    starts: np.ndarray  # (W,) anchor frame of each window
    rows: np.ndarray  # (W, 33) frames: anchor, then the 32 targets
    actions: np.ndarray  # (W, 32, 10) float32, as the policy is trained on them

    def __len__(self) -> int:
        return len(self.starts)


def _dataset_view(data: DemoData, episode: int) -> SimpleNamespace:
    """The attributes the dataset's window methods read, for one episode."""
    rows = data.rows(episode)
    items = [
        {
            "timestamp": float(np.float32(data.timestamp[r])),
            STATE_KEY: data.state[r].astype(np.float32),
            ACTION_KEY: data.action[r].astype(np.float32),
            "episode_index": episode,
            "frame": i,
        }
        for i, r in enumerate(rows)
    ]
    return SimpleNamespace(
        _rows_by_episode={episode: items},
        _timestamps_by_episode={episode: np.asarray([x["timestamp"] for x in items])},
        _chunk_length=CHUNK,
        _fps=POLICY_FPS,
        _pose_convention=POSE_CONVENTION,
        _sample_stride=SAMPLE_STRIDE,
        _tolerance_s=WINDOW_TOLERANCE_S,
    )


def policy_windows(data: DemoData, episode: int, starts=None) -> PolicyWindows:
    """The policy's windows of ``episode``: every start its dataset indexes, or ``starts``."""
    m = load_policy_window_methods()
    view = _dataset_view(data, episode)
    if starts is None:
        starts = [local for _, local in m.build_index(view)]
    selected = [m.select_observation_rows(view, episode, int(s)) for s in starts]
    actions = [m.build_relative_eef_action(view, rows)[0].numpy() for rows in selected]
    frames = np.array([[row["frame"] for row in rows] for rows in selected], dtype=np.int64)
    return PolicyWindows(
        episode=episode,
        starts=np.asarray(starts, dtype=np.int64),
        rows=frames.reshape(len(selected), CHUNK + 1),
        actions=np.asarray(actions, dtype=np.float32).reshape(len(selected), CHUNK, 10),
    )


def _targets(data: DemoData, windows: PolicyWindows, adapter: AdapterConfig) -> EEFTargets:
    anchors = data.state[data.rows(windows.episode)[windows.starts]]
    return actions_to_eef_targets(anchors, windows.actions, adapter)


# --- 2. round trip ---------------------------------------------------------------------------


@dataclass
class RoundTrip:
    windows: PolicyWindows
    pos_err: np.ndarray  # (W, 32) m
    rot_err: np.ndarray  # (W, 32) rad, geodesic
    grip_err: np.ndarray  # (W, 32)
    valid: np.ndarray  # (W, 32) bool: target is not a home row
    eef: EEFTargets


def round_trip(
    data: DemoData,
    windows: PolicyWindows,
    home: np.ndarray,
    adapter: AdapterConfig = DEMO_ADAPTER,
) -> RoundTrip:
    """10-D actions -> 15 Hz waypoints (production conversion) vs the recorded waypoints."""
    eef = _targets(data, windows, adapter)
    target_rows = data.rows(windows.episode)[windows.rows[:, 1:]]
    rec = data.action[target_rows]
    out = eef.policy_states
    return RoundTrip(
        windows=windows,
        pos_err=np.linalg.norm(out[..., :3] - rec[..., :3], axis=-1),
        rot_err=geodesic_angle(rotvec_to_matrix(out[..., 3:6]), rotvec_to_matrix(rec[..., 3:6])),
        grip_err=np.abs(out[..., 6] - rec[..., 6]),
        valid=~home[target_rows],
        eef=eef,
    )


@dataclass
class ConditioningBranches:
    """Rotation vectors of Ctrl-World's conditioning for these windows (V24, roadmap 7a item 3)."""

    n_windows: int
    first_rotvec: np.ndarray  # (W, 3) first conditioning state = the anchor, as passed in
    target_norm_max: float  # max |r| over the converted targets
    jump: np.ndarray  # (W,) bool: consecutive conditioning rotvecs more than pi apart
    windows_with_jump: int
    above_pi_recorded: float  # share of recorded 15 Hz targets with |r| > pi
    flipped_vs_recorded: float  # share of converted targets > pi away from the recorded vector


def conditioning_branches(
    data: DemoData,
    windows: PolicyWindows,
    adapter: AdapterConfig = DEMO_ADAPTER,
    eef: EEFTargets | None = None,
) -> ConditioningBranches:
    """What production feeds Ctrl-World, as rotation vectors.

    ``state_to_ctrl_world_eef_state`` passes the anchor's rotation vector through unchanged, and
    the converted targets come out of ``_rotation_matrix_to_axis_angle`` with |r| <= pi; no
    ``_match_axis_angle_branch`` is applied on this path. A jump is a step of more than pi
    between consecutive conditioning states (a branch change, not a motion).
    """
    eef = _targets(data, windows, adapter) if eef is None else eef
    cond = np.concatenate([eef.ctrl_condition, eef.next_state[:, None]], axis=1)
    steps = np.linalg.norm(np.diff(cond[..., 3:6], axis=1), axis=-1)
    jump = (steps > np.pi).any(axis=1)
    rec = data.action[data.rows(windows.episode)[windows.rows[:, 1:]], 3:6]
    out = eef.policy_states[..., 3:6]
    return ConditioningBranches(
        n_windows=len(windows),
        first_rotvec=eef.ctrl_condition[:, 0, 3:6],
        target_norm_max=float(np.linalg.norm(eef.ctrl_states[..., 3:6], axis=-1).max()),
        jump=jump,
        windows_with_jump=int(jump.sum()),
        above_pi_recorded=float(np.mean(np.linalg.norm(rec, axis=-1) > np.pi)),
        flipped_vs_recorded=float(np.mean(np.linalg.norm(out - rec, axis=-1) > np.pi)),
    )


# --- 3. tracking -----------------------------------------------------------------------------


@dataclass
class Tracking:
    """The twin's IK along the rollout-aligned chunks of one episode (frames are local)."""

    episode: int
    starts: np.ndarray  # (K,) chunk start frames: 0, 64, ...
    frames: np.ndarray  # (64 K,) target frames
    frame_in_chunk: np.ndarray  # (64 K,) 1..64
    q_twin: np.ndarray  # (64 K, 6)
    q_cmd: np.ndarray  # (64 K, 6) commanded joints (joint backup)
    pos_err: np.ndarray  # (64 K,) m, FK(q_twin) vs FK(q_cmd)
    rot_err: np.ndarray  # (64 K,) rad
    joint_err: np.ndarray  # (64 K,) rad, max over joints
    converged: np.ndarray  # (64 K,) bool
    speed_violation: np.ndarray  # (64 K,) bool
    branch_switch: np.ndarray  # (64 K,) bool
    feasible: np.ndarray  # (K,) bool, PathIKResult.feasible per chunk
    action_warnings: list[str] = field(default_factory=list)

    @property
    def n_chunks(self) -> int:
        return len(self.starts)


def chunk_starts(length: int) -> np.ndarray:
    """Rollout-aligned chunk starts whose 64 targets avoid the last two (home) frames."""
    return np.arange(0, max(length - 3 - CTRL_STEPS + 1, 0), CTRL_STEPS, dtype=np.int64)


def track_episode(
    data: DemoData,
    episode: int,
    adapter: AdapterConfig = DEMO_ADAPTER,
    a2j: ActionsToJoints | None = None,
) -> Tracking:
    """Convert and track every full chunk of ``episode``.

    Each chunk's 10-D actions are built from its window (anchor = recorded state); the first IK
    seed is the measured joints at frame 0 of the first chunk, later chunks start from the
    twin's own last solution.
    """
    if data.joint_action is None or data.joint_state is None:
        raise ValueError("tracking needs the joint backup (commanded and measured joints)")
    a2j = ActionsToJoints(T_WB=None, adapter=adapter) if a2j is None else a2j  # W = B (V4)
    rows = data.rows(episode)
    starts = chunk_starts(len(rows))
    windows = policy_windows(data, episode, starts)
    q = data.joint_state[rows[starts[0]], :6] if len(starts) else np.zeros(6)
    parts: dict[str, list] = {k: [] for k in ("q", "conv", "speed", "branch", "feasible")}
    warnings: list[str] = []
    for k, s in enumerate(starts):
        chunk = a2j.step_chunk(data.state[rows[s]], windows.actions[k], q)
        q = chunk.q[-1]
        parts["q"].append(chunk.q)
        parts["conv"].append(chunk.ik.converged)
        parts["speed"].append(chunk.ik.speed_violation)
        parts["branch"].append(chunk.ik.branch_switch)
        parts["feasible"].append(chunk.ik.feasible)
        warnings += [f"chunk at frame {s}: {w}" for w in chunk.action_check.warnings]
    frames = (starts[:, None] + np.arange(1, CTRL_STEPS + 1)[None]).ravel()
    q_twin = np.concatenate(parts["q"]) if parts["q"] else np.zeros((0, 6))
    q_cmd = data.joint_action[rows[frames], :6]
    T_twin, T_cmd = fk(q_twin), fk(q_cmd)

    def cat(key: str, dtype=bool) -> np.ndarray:
        return np.concatenate(parts[key]) if parts[key] else np.zeros(0, dtype=dtype)

    return Tracking(
        episode=episode,
        starts=starts,
        frames=frames,
        frame_in_chunk=np.tile(np.arange(1, CTRL_STEPS + 1), len(starts)),
        q_twin=q_twin,
        q_cmd=q_cmd,
        pos_err=np.linalg.norm(T_twin[:, :3, 3] - T_cmd[:, :3, 3], axis=-1),
        rot_err=geodesic_angle(T_twin[:, :3, :3], T_cmd[:, :3, :3]),
        joint_err=np.abs(q_twin - q_cmd).max(axis=-1) if len(frames) else np.zeros(0),
        converged=cat("conv"),
        speed_violation=cat("speed"),
        branch_switch=cat("branch"),
        feasible=np.asarray(parts["feasible"], dtype=bool),
        action_warnings=warnings,
    )


# --- 4. lag ----------------------------------------------------------------------------------


@dataclass
class LagErrors:
    episode: np.ndarray  # (n,)
    frame: np.ndarray  # (n,) local frame t of the command
    pos: np.ndarray  # (n,) m, FK(q_cmd(t)) vs FK(q_meas(t + lag))
    joint: np.ndarray  # (n,) rad, max over joints


@dataclass
class LagFit:
    lag: int  # frames at 30 Hz
    curve: np.ndarray  # (max_lag + 1,) median position error per lag, fitting episodes
    episodes: tuple[int, ...]


def _lag_pairs(data: DemoData, episode: int, lag: int, home: np.ndarray):
    rows = data.rows(episode)
    t = np.arange(len(rows) - 3 - lag + 1) if len(rows) - 3 - lag >= 0 else np.arange(0)
    t = t[~home[rows[t]]]
    return rows, t


def lag_errors(data: DemoData, episodes, lag: int, *, fk_cache=None) -> LagErrors:
    """Commanded joints at t against measured joints at t + lag (home rows and the last two
    frames excluded)."""
    if data.joint_action is None or data.joint_state is None:
        raise ValueError("the lag needs the joint backup")
    home = home_target_mask(data)
    T_cmd, T_meas = (
        fk_cache
        if fk_cache is not None
        else (fk(data.joint_action[:, :6]), fk(data.joint_state[:, :6]))
    )
    out: dict[str, list] = {k: [] for k in ("episode", "frame", "pos", "joint")}
    for e in episodes:
        rows, t = _lag_pairs(data, e, lag, home)
        a, b = rows[t], rows[t + lag]
        out["episode"].append(np.full(len(t), e))
        out["frame"].append(t)
        out["pos"].append(np.linalg.norm(T_cmd[a, :3, 3] - T_meas[b, :3, 3], axis=-1))
        out["joint"].append(np.abs(data.joint_action[a, :6] - data.joint_state[b, :6]).max(axis=-1))
    return LagErrors(**{k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()})


def fit_lag(data: DemoData, episodes, max_lag: int = 10) -> LagFit:
    """The integer lag in 0..max_lag with the smallest median position error on ``episodes``."""
    cache = (fk(data.joint_action[:, :6]), fk(data.joint_state[:, :6]))
    curve = np.array(
        [np.median(lag_errors(data, episodes, k, fk_cache=cache).pos) for k in range(max_lag + 1)]
    )
    return LagFit(lag=int(np.argmin(curve)), curve=curve, episodes=tuple(int(e) for e in episodes))


# --- report ----------------------------------------------------------------------------------


def summarize(x: np.ndarray) -> dict:
    """``n``, ``median``, ``p95`` and ``max`` of ``x`` (NaN when empty)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {"n": 0, "median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }


@dataclass(frozen=True)
class ThresholdCheck:
    name: str
    group: str
    value: float
    limit: float
    op: str  # "<=" or "<"

    @property
    def passed(self) -> bool:
        return bool(self.value <= self.limit if self.op == "<=" else self.value < self.limit)


@dataclass
class EpisodeResult:
    episode: int
    half: str
    eval_episode: bool
    other_branch: bool
    length: int
    n_windows: int
    round_trip_pos_max_m: float
    round_trip_rot_max_rad: float
    round_trip_gripper_max: float
    conditioning_jump_windows: int
    n_chunks: int
    n_chunks_feasible: int
    n_not_converged: int
    n_speed_flags: int
    n_branch_switches: int
    tracking_pos_median_m: float
    tracking_pos_p95_m: float
    tracking_pos_max_m: float
    tracking_joint_max_rad: float
    cmd_meas_pos_median_m: float
    cmd_meas_pos_p95_m: float
    cmd_meas_pos_max_m: float
    twin_meas_pos_median_m: float


METRICS = (
    "round_trip_pos_m",
    "round_trip_rot_rad",
    "round_trip_gripper",
    "tracking_pos_m",
    "tracking_rot_rad",
    "tracking_joint_rad",
    "tracking_pos_frame1_m",  # first 30 Hz target: halfway from the measured anchor
    "tracking_pos_waypoint_m",  # even targets: the recorded 15 Hz waypoints themselves
    "tracking_pos_interp_m",  # odd targets after the first: slerp between two waypoints
    "cmd_meas_pos_m",
    "cmd_meas_joint_rad",
    "twin_meas_pos_m",
)
GROUPS = ("fit", "calibration", "all")


@dataclass
class DemoCheckReport:
    lag: LagFit
    lag_curve_calibration: np.ndarray
    episodes: list[EpisodeResult]
    distributions: dict[str, dict[str, dict]]
    checks: list[ThresholdCheck]
    passed: bool
    conditioning: dict
    thresholds: Thresholds
    policy_source_sha256: str

    def to_json(self) -> dict:
        return {
            "passed": self.passed,
            "thresholds": dataclasses.asdict(self.thresholds),
            "checks": [{**dataclasses.asdict(c), "passed": c.passed} for c in self.checks],
            "lag": {
                "frames": self.lag.lag,
                "fit_episodes": list(self.lag.episodes),
                "median_pos_m_by_lag_fit": self.lag.curve.tolist(),
                "median_pos_m_by_lag_calibration": self.lag_curve_calibration.tolist(),
            },
            "distributions": self.distributions,
            "conditioning": self.conditioning,
            "episodes": [dataclasses.asdict(r) for r in self.episodes],
            "policy_dataset_sha256": self.policy_source_sha256,
        }


def run_demo_check(
    data: DemoData,
    split: Split,
    *,
    thresholds: Thresholds = THRESHOLDS,
    max_lag: int = 10,
    adapter: AdapterConfig = DEMO_ADAPTER,
    keep: dict | None = None,
) -> DemoCheckReport:
    """The whole check on every episode of ``split``. ``keep`` (a dict) receives the per-episode
    ``Tracking`` and ``RoundTrip`` objects, for plots."""
    home = home_target_mask(data)
    other = set(rotvec_branches(data).episodes)
    episodes = data.episode_ids()
    halves = {e: split.half_of(e) for e in episodes}
    lag = fit_lag(data, [e for e in episodes if halves[e] == "fit"], max_lag)
    calib_eps = [e for e in episodes if halves[e] == "calibration"]
    cache = (fk(data.joint_action[:, :6]), fk(data.joint_state[:, :6]))
    lag_curve_cal = np.array(
        [
            np.median(lag_errors(data, calib_eps, k, fk_cache=cache).pos) if calib_eps else np.nan
            for k in range(max_lag + 1)
        ]
    )
    pools = {g: {m: [] for m in METRICS} for g in GROUPS}
    results: list[EpisodeResult] = []
    cond = {
        "windows": 0,
        "windows_with_jump": 0,
        "target_norm_max": 0.0,
        "above_pi_recorded": [],
        "flipped_vs_recorded": [],
        "jump_windows_by_episode": {},
    }
    for e in episodes:
        win = policy_windows(data, e)
        rt = round_trip(data, win, home, adapter)
        cb = conditioning_branches(data, win, adapter, eef=rt.eef)
        tr = track_episode(data, e, adapter)
        le = lag_errors(data, [e], lag.lag, fk_cache=cache)
        rows = data.rows(e)
        ok = tr.frames + lag.lag <= len(rows) - 3
        T_twin = fk(tr.q_twin[ok])
        T_meas = cache[1][rows[tr.frames[ok] + lag.lag]]
        twin_meas = np.linalg.norm(T_twin[:, :3, 3] - T_meas[:, :3, 3], axis=-1)
        values = {
            "round_trip_pos_m": rt.pos_err[rt.valid],
            "round_trip_rot_rad": rt.rot_err[rt.valid],
            "round_trip_gripper": rt.grip_err[rt.valid],
            "tracking_pos_m": tr.pos_err,
            "tracking_rot_rad": tr.rot_err,
            "tracking_joint_rad": tr.joint_err,
            "tracking_pos_frame1_m": tr.pos_err[tr.frame_in_chunk == 1],
            "tracking_pos_waypoint_m": tr.pos_err[tr.frame_in_chunk % 2 == 0],
            "tracking_pos_interp_m": tr.pos_err[
                (tr.frame_in_chunk % 2 == 1) & (tr.frame_in_chunk > 1)
            ],
            "cmd_meas_pos_m": le.pos,
            "cmd_meas_joint_rad": le.joint,
            "twin_meas_pos_m": twin_meas,
        }
        for g in (halves[e], "all"):
            for m, v in values.items():
                pools[g][m].append(v)
        s_tr, s_le = summarize(tr.pos_err), summarize(le.pos)
        results.append(
            EpisodeResult(
                episode=e,
                half=halves[e],
                eval_episode=e in split.eval_episodes,
                other_branch=e in other,
                length=len(rows),
                n_windows=len(win),
                round_trip_pos_max_m=summarize(values["round_trip_pos_m"])["max"],
                round_trip_rot_max_rad=summarize(values["round_trip_rot_rad"])["max"],
                round_trip_gripper_max=summarize(values["round_trip_gripper"])["max"],
                conditioning_jump_windows=cb.windows_with_jump,
                n_chunks=tr.n_chunks,
                n_chunks_feasible=int(tr.feasible.sum()),
                n_not_converged=int((~tr.converged).sum()),
                n_speed_flags=int(tr.speed_violation.sum()),
                n_branch_switches=int(tr.branch_switch.sum()),
                tracking_pos_median_m=s_tr["median"],
                tracking_pos_p95_m=s_tr["p95"],
                tracking_pos_max_m=s_tr["max"],
                tracking_joint_max_rad=summarize(tr.joint_err)["max"],
                cmd_meas_pos_median_m=s_le["median"],
                cmd_meas_pos_p95_m=s_le["p95"],
                cmd_meas_pos_max_m=s_le["max"],
                twin_meas_pos_median_m=summarize(twin_meas)["median"],
            )
        )
        cond["windows"] += cb.n_windows
        cond["windows_with_jump"] += cb.windows_with_jump
        cond["target_norm_max"] = max(cond["target_norm_max"], cb.target_norm_max)
        cond["above_pi_recorded"].append((cb.above_pi_recorded, cb.n_windows))
        cond["flipped_vs_recorded"].append((cb.flipped_vs_recorded, cb.n_windows))
        cond["jump_windows_by_episode"][str(e)] = cb.windows_with_jump
        if keep is not None:
            keep[e] = {"tracking": tr, "round_trip": rt, "conditioning": cb}
    for key in ("above_pi_recorded", "flipped_vs_recorded"):
        share = sum(s * n for s, n in cond[key]) / max(cond["windows"], 1)
        cond[key] = share
    distributions = {
        g: {m: summarize(np.concatenate(v) if v else np.zeros(0)) for m, v in pools[g].items()}
        for g in GROUPS
    }
    t = thresholds
    checks: list[ThresholdCheck] = []
    for g in GROUPS:
        d = distributions[g]
        checks += [
            ThresholdCheck(
                "round_trip_pos_max", g, d["round_trip_pos_m"]["max"], t.round_trip_pos_max, "<="
            ),
            ThresholdCheck(
                "round_trip_rot_max", g, d["round_trip_rot_rad"]["max"], t.round_trip_rot_max, "<="
            ),
            ThresholdCheck(
                "round_trip_rot_median",
                g,
                d["round_trip_rot_rad"]["median"],
                t.round_trip_rot_median,
                "<=",
            ),
            ThresholdCheck(
                "round_trip_gripper_max",
                g,
                d["round_trip_gripper"]["max"],
                t.round_trip_gripper_max,
                "<=",
            ),
            ThresholdCheck(
                "tracking_pos_median", g, d["tracking_pos_m"]["median"], t.tracking_pos_median, "<"
            ),
        ]
    return DemoCheckReport(
        lag=lag,
        lag_curve_calibration=lag_curve_cal,
        episodes=results,
        distributions=distributions,
        checks=checks,
        passed=all(c.passed for c in checks),
        conditioning=cond,
        thresholds=thresholds,
        policy_source_sha256=load_policy_window_methods().source_sha256,
    )
