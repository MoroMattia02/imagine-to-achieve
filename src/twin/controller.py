"""The controller model between commanded and actual joints (WP 3.4 + 6.2; proposal Step 3, M3).

``docs/thesis/wp34_62_spec.md`` section 2. Per 30 Hz frame t after a reset at frame 0:

    q_hat(t) = q_hat(t-1) + K * (q_cmd(t-d) - q_hat(t-1))   for t > d,
    q_hat(t) = q0                                          for t <= d,

a delay of d frames (an integer in 0..10), then a first-order lag with gain K in (0, 1] per joint
(elementwise). M0 is the delay only (K = 1, computed as q_hat(t) = q_cmd(t - d) exactly, so M0 with
d = 0 passes the commands through bit for bit); M1 has one shared K; M2 has K per joint.

The twin's chain (``twin.session``): actions -> ``ActionsToJoints`` (q_cmd) -> ``ControllerModel``
(q_hat) -> ``LaptopScene.step_chunk(q_hat, ...)``. ``ControllerModel`` carries its state across
chunks (the last d commands and q_hat): stepping a trajectory in 64-frame chunks equals stepping it
at once, bit for bit (C5). ``reset(q0)`` starts an episode.

Fit (sections 2.2-2.3): a grid over d; for each d, K by least squares on the joints (output error:
the model runs from the reset), first on a grid of K in steps of 0.01, then by golden-section
search in the best grid cell; for M2 each joint on its own (the joints do not interact in the
model). Frames fitted and evaluated, fixed on 4 Dec before the first fit: per episode t in
[11, L - 3] (``EVAL_START`` = ``MAX_DELAY`` + 1), the same frames for every model. That leaves out
frame 0 and the last two frames (home rows, as in WP 6.1), and the first frames, where the arm
still answers commands sent before the recording started and frame 0's measured state sits about
4 mm off frame 1 (median over the 40 demos, checked on 4 Dec). Error measure (WP 6.1's): the TCP
position error between FK(q_hat) and FK(q_meas). Model selection: the lowest calibration-half
median; a simpler model wins if it is within 0.05 mm of the best.

The fitted parameters live in ``configs/twin_controller.json`` (source, episodes, split, date),
written by ``scripts/fit_twin_controller.py``; nothing is hard-coded here.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twin.robot import fk

MAX_DELAY = 10  # frames at 30 Hz (spec section 2.1)
EVAL_START = MAX_DELAY + 1  # first frame fitted and evaluated
MODELS = ("M0", "M1", "M2")  # simplest first
SELECTION_TOL = 0.05e-3  # m: a simpler model wins within 0.05 mm of the best median
CHUNK_FRAMES = 64  # a policy chunk: 32 actions at 15 Hz = 64 frames at 30 Hz
K_GRID = np.arange(1, 101) / 100.0  # 0.01 ... 1.00
GOLDEN_ITERATIONS = 24
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "twin_controller.json"
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


# --- the model ----------------------------------------------------------------------------------


def _check_gain(gain) -> np.ndarray:
    k = np.broadcast_to(np.asarray(gain, dtype=np.float64), (6,)).copy()
    if not (np.all(k > 0.0) and np.all(k <= 1.0)):
        raise ValueError(f"gains must lie in (0, 1], got {k}")
    return k


def _check_delay(delay) -> int:
    if isinstance(delay, bool) or int(delay) != delay or not 0 <= int(delay) <= MAX_DELAY:
        raise ValueError(f"delay must be an integer in 0..{MAX_DELAY}, got {delay!r}")
    return int(delay)


def _update(q: np.ndarray, u: np.ndarray, K: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """One frame of the lag: q + K (u - q); exactly u where K == 1 (shared by every path)."""
    return np.where(exact, u, q + K * (u - q))


@dataclass(frozen=True)
class ControllerParams:
    """One fitted model: ``model`` in M0/M1/M2, ``delay`` in frames, ``gain`` per joint (6)."""

    model: str
    delay: int
    gain: tuple[float, ...]

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        object.__setattr__(self, "delay", _check_delay(self.delay))
        if len(self.gain) != 6:
            raise ValueError(f"6 gains expected, got {len(self.gain)}")
        gain = tuple(float(k) for k in _check_gain(self.gain))
        object.__setattr__(self, "gain", gain)
        if self.model == "M0" and any(k != 1.0 for k in gain):
            raise ValueError("M0 is the delay only: K = 1 on every joint")
        if self.model == "M1" and len(set(gain)) != 1:
            raise ValueError("M1 has one shared K")


class ControllerModel:
    """Delay d then a first-order lag K (spec section 2.1), stepped chunk by chunk.

    ``reset(q0)`` starts an episode at frame 0; ``step(q_cmd)`` takes the commands of the next
    frames ``(H, 6)`` and returns q_hat for the same frames. The state (the last d commands and
    q_hat) is carried across calls.
    """

    def __init__(self, delay: int, gain=1.0):
        self.delay = _check_delay(delay)
        self.gain = _check_gain(gain)
        self._exact = self.gain == 1.0
        self._pending: deque[np.ndarray] = deque()
        self._q: np.ndarray | None = None

    @classmethod
    def from_params(cls, params: ControllerParams) -> ControllerModel:
        return cls(params.delay, params.gain)

    def reset(self, q0: np.ndarray) -> None:
        self._q = np.asarray(q0, dtype=np.float64).reshape(6).copy()
        self._pending.clear()

    def step(self, q_cmd: np.ndarray) -> np.ndarray:
        if self._q is None:
            raise RuntimeError("call reset() first")
        q_cmd = np.asarray(q_cmd, dtype=np.float64)
        if q_cmd.ndim != 2 or q_cmd.shape[1] != 6:
            raise ValueError(f"q_cmd must be (H, 6), got {q_cmd.shape}")
        out = np.empty_like(q_cmd)
        for t in range(len(q_cmd)):
            self._pending.append(q_cmd[t].copy())
            if len(self._pending) > self.delay:  # this frame receives the command of t - d
                self._q = _update(self._q, self._pending.popleft(), self.gain, self._exact)
            out[t] = self._q
        return out


def simulate(q_cmd: np.ndarray, q0: np.ndarray, delay: int, gains: np.ndarray) -> np.ndarray:
    """The model for a batch of episodes and gain vectors, each from its reset.

    ``q_cmd (E, T, 6)`` are the commands of frames 1..T, ``q0 (E, 6)``, ``gains (G, 6)``;
    returns q_hat ``(E, G, T, 6)`` for frames 1..T, bit for bit what ``ControllerModel`` gives.
    """
    delay = _check_delay(delay)
    q_cmd = np.asarray(q_cmd, dtype=np.float64)
    K = np.asarray(gains, dtype=np.float64)[None]
    exact = K == 1.0
    E, T, _ = q_cmd.shape
    q = np.broadcast_to(np.asarray(q0, dtype=np.float64)[:, None, :], (E, K.shape[1], 6)).copy()
    out = np.empty((E, K.shape[1], T, 6))
    for t in range(T):
        if t >= delay:  # frame t + 1 > d
            q = _update(q, q_cmd[:, None, t - delay, :], K, exact)
        out[:, :, t] = q
    return out


# --- data ---------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class EpisodeJoints:
    """Commanded and measured joints of one episode, frames 0..L-1 (joint backup)."""

    episode: int
    q_cmd: np.ndarray  # (L, 6); frame 0 and the last two frames are home rows (never used)
    q_meas: np.ndarray  # (L, 6)


def episode_joints(data, episodes) -> list[EpisodeJoints]:
    """``EpisodeJoints`` of ``episodes`` from a ``DemoData`` with the joint backup."""
    if data.joint_action is None or data.joint_state is None:
        raise ValueError("the controller needs the joint backup (commanded and measured joints)")
    out = []
    for e in episodes:
        rows = data.rows(int(e))
        out.append(EpisodeJoints(int(e), data.joint_action[rows, :6], data.joint_state[rows, :6]))
    return out


def eval_mask(length: int, start: int = EVAL_START) -> np.ndarray:
    """Frames of an episode of ``length`` that are fitted and evaluated: [start, length - 3]."""
    t = np.arange(length)
    return (t >= start) & (t <= length - 3)


def _stack(episodes: list[EpisodeJoints], start: int):
    """Padded arrays for frames 1..T: commands, measured joints, q0, the evaluation mask."""
    T = max(len(e.q_cmd) for e in episodes) - 1
    E = len(episodes)
    cmd, meas = np.zeros((E, T, 6)), np.zeros((E, T, 6))
    mask = np.zeros((E, T), dtype=bool)
    q0 = np.zeros((E, 6))
    for i, e in enumerate(episodes):
        n = len(e.q_cmd) - 1
        cmd[i, :n], cmd[i, n:] = e.q_cmd[1:], e.q_cmd[-1]
        meas[i, :n], meas[i, n:] = e.q_meas[1:], e.q_meas[-1]
        mask[i, :n] = eval_mask(n + 1, start)[1:]
        q0[i] = e.q_meas[0]
    return cmd, meas, q0, mask


def _sse(cmd, meas, q0, mask, delay: int, gains: np.ndarray) -> np.ndarray:
    """Squared joint error summed over the masked frames: ``(G, 6)`` per gain vector and joint."""
    K = np.asarray(gains, dtype=np.float64)[None]
    exact = K == 1.0
    E, T, _ = cmd.shape
    q = np.broadcast_to(q0[:, None, :], (E, K.shape[1], 6)).copy()
    total = np.zeros((K.shape[1], 6))
    w = mask.astype(np.float64)
    for t in range(T):
        if t >= delay:
            q = _update(q, cmd[:, None, t - delay, :], K, exact)
        d = q - meas[:, None, t, :]
        total += np.einsum("e,egj->gj", w[:, t], d * d)
    return total


# --- the fit ------------------------------------------------------------------------------------


@dataclass
class ControllerFit:
    params: ControllerParams
    sse_by_delay: np.ndarray  # (MAX_DELAY + 1,) rad^2: the best joint SSE at each delay
    gain_by_delay: np.ndarray  # (MAX_DELAY + 1, 6): the best gains at each delay
    episodes: tuple[int, ...]
    n_frames: int  # frames fitted (per joint)


def _refine(f, k0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Golden-section search of ``f(K (6,)) -> SSE (6,)`` per joint around the grid optimum."""
    a = np.maximum(k0 - 0.01, 1e-6)
    b = np.minimum(k0 + 0.01, 1.0)
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(GOLDEN_ITERATIONS):
        left = fc < fd  # the minimum lies in [a, d]
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        new = np.where(left, b - _GOLDEN * (b - a), a + _GOLDEN * (b - a))
        fn = f(new)
        c, d, fc, fd = (
            np.where(left, new, d),
            np.where(left, c, new),
            np.where(left, fn, fd),
            np.where(left, fc, fn),
        )
    return np.where(fc < fd, c, d), np.minimum(fc, fd)


def fit_controller(episodes: list[EpisodeJoints], model: str) -> ControllerFit:
    """Fit ``model`` (M0, M1, M2) by least squares on the joints (see the module docstring)."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    cmd, meas, q0, mask = _stack(episodes, EVAL_START)
    sse_d = np.zeros(MAX_DELAY + 1)
    gain_d = np.ones((MAX_DELAY + 1, 6))
    ones = np.ones((1, 6))
    for d in range(MAX_DELAY + 1):
        if model == "M0":
            sse_d[d] = _sse(cmd, meas, q0, mask, d, ones).sum()
            continue
        grid = _sse(cmd, meas, q0, mask, d, np.repeat(K_GRID[:, None], 6, axis=1))  # (100, 6)
        if model == "M1":
            k0 = np.full(6, K_GRID[int(np.argmin(grid.sum(axis=1)))])
            k, s = _refine(
                lambda K, d=d: np.full(6, _sse(cmd, meas, q0, mask, d, K[None]).sum()), k0
            )
            g, best = np.full(6, k[0]), float(s[0])
            grid_best = float(grid.sum(axis=1).min())
            if grid_best < best:
                g, best = k0, grid_best
        else:
            k0 = K_GRID[np.argmin(grid, axis=0)]
            k, s = _refine(lambda K, d=d: _sse(cmd, meas, q0, mask, d, K[None])[0], k0)
            g_min = grid.min(axis=0)
            g = np.where(g_min < s, k0, k)
            best = float(np.minimum(g_min, s).sum())
        sse_d[d], gain_d[d] = best, g
    d_best = int(np.argmin(sse_d))
    return ControllerFit(
        params=ControllerParams(model, d_best, tuple(float(k) for k in gain_d[d_best])),
        sse_by_delay=sse_d,
        gain_by_delay=gain_d,
        episodes=tuple(e.episode for e in episodes),
        n_frames=int(mask.sum()),
    )


def fit_on_split(data, split, models=MODELS) -> dict[str, ControllerFit]:
    """Fit each model on the fitting half of ``split`` only (``split.fit``)."""
    episodes = episode_joints(data, split.fit)
    return {m: fit_controller(episodes, m) for m in models}


def select_model(medians: dict[str, float], tol: float = SELECTION_TOL) -> str:
    """The simplest model whose median is within ``tol`` of the lowest (spec section 2.3)."""
    best = min(medians.values())
    return next(m for m in MODELS if m in medians and medians[m] <= best + tol)


# --- errors -------------------------------------------------------------------------------------


def predict(episode: EpisodeJoints, params: ControllerParams) -> np.ndarray:
    """q_hat for frames 0..L-1: reset at the measured frame 0, then the commands of 1..L-1."""
    model = ControllerModel.from_params(params)
    model.reset(episode.q_meas[0])
    return np.vstack([episode.q_meas[:1], model.step(episode.q_cmd[1:])])


@dataclass
class TrackingErrors:
    """Per evaluated frame: FK(q_hat) vs FK(q_meas); frames are local to the episode."""

    episode: np.ndarray  # (n,)
    frame: np.ndarray  # (n,)
    pos: np.ndarray  # (n,) m, TCP position error
    joint: np.ndarray  # (n, 6) rad, |q_hat - q_meas| per joint
    first_in_chunk: np.ndarray  # (n,) bool: frame 1 of a rollout-aligned 64-frame chunk


def errors_from(episode_ids, frames, q_hat, q_meas) -> TrackingErrors:
    """``TrackingErrors`` from stacked per-frame arrays (FK of both, the frame type)."""
    frames = np.asarray(frames, dtype=np.int64)
    pos = np.linalg.norm(fk(q_hat)[:, :3, 3] - fk(q_meas)[:, :3, 3], axis=-1)
    return TrackingErrors(
        episode=np.asarray(episode_ids, dtype=np.int64),
        frame=frames,
        pos=pos,
        joint=np.abs(q_hat - q_meas),
        first_in_chunk=(frames - 1) % CHUNK_FRAMES == 0,
    )


def tcp_errors(
    episodes: list[EpisodeJoints], params: ControllerParams, *, start: int = EVAL_START
) -> TrackingErrors:
    """The model on recorded commands vs the measured joints, frames [start, L - 3]."""
    ids, frames, qh, qm = [], [], [], []
    for ep in episodes:
        f = np.flatnonzero(eval_mask(len(ep.q_cmd), start))
        ids.append(np.full(len(f), ep.episode))
        frames.append(f)
        qh.append(predict(ep, params)[f])
        qm.append(ep.q_meas[f])
    return errors_from(np.concatenate(ids), np.concatenate(frames), np.vstack(qh), np.vstack(qm))


# --- the config file ----------------------------------------------------------------------------


def load_controller_config(path: Path | str = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text())


def load_controller_params(path: Path | str = CONFIG_PATH, model: str | None = None):
    """The chosen model of ``configs/twin_controller.json`` (or ``model``) as ControllerParams."""
    raw = load_controller_config(path)
    name = raw["chosen"] if model is None else model
    entry = raw["models"][name]
    return ControllerParams(name, int(entry["delay"]), tuple(float(k) for k in entry["gain"]))
