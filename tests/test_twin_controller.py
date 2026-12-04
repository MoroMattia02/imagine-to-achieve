"""WP 3.4 + 6.2, Part B: the controller model (``docs/thesis/wp34_62_spec.md`` sections 2 and 4).

Model (section 2.1): a delay of d frames, then a first-order lag with gain K per 30 Hz frame,
q_hat(t) = q_hat(t-1) + K * (q_cmd(t-d) - q_hat(t-1)), q_hat(t) = q0 for t <= d; M0 delay only
(K = 1), M1 one shared K, M2 K per joint.

Criteria fixed before the first run (2 Dec; C5 corrected to 64-frame chunks on 4 Dec):
- C4: synthetic recovery on the real commanded joints of the fitting half, d in {0, 3, 6, 10} x
  K in {0.3, 0.6, 1.0}, shared and per joint, Gaussian noise 1e-4 rad: d exact in every case, K
  within +-0.05;
- C5: one 192-frame trajectory stepped in three 64-frame chunks (a policy chunk is 32 actions at
  15 Hz = 64 frames at 30 Hz) equals stepping it at once, bitwise;
- C7: the chosen model's calibration-half median TCP error <= 1.61 mm (WP 6.1's plain 6-frame
  shift on the same half) and p95 <= 5 mm (half the 1 cm probe scale, O22);
- the calibration half never enters the fit (the dedicated split test).

The synthetic "measured" joints come from ``_reference`` below, written independently of
``twin.controller``, so a bug shared by the model and its fit (a delay off by one, K applied to
the command instead of the gap) is still caught. Frames fitted and evaluated, fixed on 4 Dec
before the first fit: per episode t in [11, L - 3] (after the largest delay; frame 0 is a home
row whose measured state sits about 4 mm off frame 1, and the last two frames are home rows).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from twin import controller as tc

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
MM = 1e-3
NOISE = 1e-4  # rad, spec section 2.2
DELAYS = (0, 3, 6, 10)
GAINS = (0.3, 0.6, 1.0)
PER_JOINT = tuple(
    tuple(GAINS[(j + s) % 3] for j in range(6)) for s in range(3)
)  # (0.3, 0.6, 1.0, 0.3, 0.6, 1.0) and its two rotations
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")


def _reference(q_cmd: np.ndarray, q0: np.ndarray, d: int, K) -> np.ndarray:
    """Section 2.1 written out; ``q_cmd[t]`` is frame t's command (row 0 is never used)."""
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), (6,))
    out = np.empty_like(q_cmd)
    out[0] = q0
    for t in range(1, len(q_cmd)):
        out[t] = q0 if t <= d else out[t - 1] + K * (q_cmd[t - d] - out[t - 1])
    return out


def _synthetic_measured(episodes, d, K, seed):
    rng = np.random.default_rng(seed)
    out = []
    for ep in episodes:
        q = _reference(ep.q_cmd, ep.q_meas[0], d, K)
        out.append(dataclasses.replace(ep, q_meas=q + rng.normal(0.0, NOISE, q.shape)))
    return out


def _staircase_episodes(n=12, length=300, seed=0):
    """Commands like the demos': a staircase updated every 1-4 frames, with ramps and pauses."""
    rng = np.random.default_rng(seed)
    out = []
    for e in range(n):
        speed = np.cumsum(rng.normal(0, 0.004, (length, 6)), axis=0)
        speed *= rng.uniform(0, 1, (length, 1)) > 0.2  # pauses
        path = np.cumsum(speed, axis=0) * 0.05
        updates = np.cumsum(np.r_[0, rng.integers(1, 5, length)])  # frames where it changes
        last = updates[np.searchsorted(updates, np.arange(length), side="right") - 1]
        q_cmd = path[last]  # held between updates
        out.append(tc.EpisodeJoints(episode=e, q_cmd=q_cmd, q_meas=np.tile(q_cmd[1], (length, 1))))
    return out


@pytest.fixture(scope="module")
def data():
    from twin import demo_data as dd

    return dd.load_demo_data(DATASET)


@pytest.fixture(scope="module")
def split():
    from twin.demo_check import load_split

    return load_split(SPLIT)


# --- the model (section 2.1) --------------------------------------------------------------------


def test_eval_frames_are_fixed_before_the_fit():
    assert tc.EVAL_START == tc.MAX_DELAY + 1 == 11
    mask = tc.eval_mask(40)
    assert np.flatnonzero(mask).tolist() == list(range(11, 38))  # [11, L - 3]


def test_m0_is_an_exact_shift():
    rng = np.random.default_rng(1)
    q_cmd, q0 = rng.normal(size=(100, 6)), rng.normal(size=6)
    out = tc.ControllerModel(6, 1.0)
    out.reset(q0)
    q = out.step(q_cmd)  # frames 1..100
    assert np.array_equal(q[:6], np.tile(q0, (6, 1)))  # frames 1..6
    assert np.array_equal(q[6:], q_cmd[:-6])  # frame t gets the command of frame t - 6


def test_model_matches_the_reference():
    rng = np.random.default_rng(2)
    q_cmd = np.cumsum(rng.normal(0, 0.01, (150, 6)), axis=0)
    for d, K in [(0, 0.5), (3, 0.3), (10, PER_JOINT[1])]:
        m = tc.ControllerModel(d, K)
        m.reset(q_cmd[0])
        np.testing.assert_allclose(m.step(q_cmd[1:]), _reference(q_cmd, q_cmd[0], d, K)[1:])


@pytest.mark.parametrize(
    "d,K",
    [(0, 1.0), (6, 1.0), (4, 0.3), (10, PER_JOINT[0]), (3, (1.0, 0.25, 0.5, 0.75, 0.9, 0.4))],
)
def test_c5_state_is_carried_across_64_frame_chunks(d, K):
    """C5: 192 frames in three 64-frame chunks = at once, bitwise; also = the batch ``simulate``."""
    rng = np.random.default_rng(d)
    q_cmd = np.cumsum(rng.normal(0, 0.02, (192, 6)), axis=0)
    q0 = q_cmd[0] + 0.01
    whole = tc.ControllerModel(d, K)
    whole.reset(q0)
    at_once = whole.step(q_cmd)
    parts = tc.ControllerModel(d, K)
    parts.reset(q0)
    chunked = np.vstack([parts.step(q_cmd[i : i + 64]) for i in (0, 64, 128)])
    assert chunked.shape == (192, 6)
    assert np.array_equal(chunked, at_once)
    batch = tc.simulate(q_cmd[None], q0[None], d, np.broadcast_to(np.asarray(K, float), (1, 6)))
    assert np.array_equal(batch[0, 0], at_once)
    # reset starts a new episode
    parts.reset(q0)
    assert np.array_equal(parts.step(q_cmd[:64]), at_once[:64])


def test_controller_params_are_validated():
    tc.ControllerParams("M0", 6, (1.0,) * 6)
    tc.ControllerParams("M1", 2, (0.3,) * 6)
    tc.ControllerParams("M2", 0, PER_JOINT[0])
    for bad in [
        ("M0", 6, (0.9,) * 6),  # M0 has K = 1
        ("M1", 2, PER_JOINT[0]),  # M1 shares one K
        ("M2", 11, (1.0,) * 6),  # d in 0..10
        ("M2", -1, (1.0,) * 6),
        ("M2", 2, (0.0,) + (1.0,) * 5),  # K in (0, 1]
        ("M2", 2, (1.01,) + (1.0,) * 5),
        ("M3", 2, (1.0,) * 6),
    ]:
        with pytest.raises(ValueError):
            tc.ControllerParams(*bad)


# --- C4: synthetic recovery ---------------------------------------------------------------------


def _recover(episodes, seed):
    """Every C4 case: (case, d, K true, d fitted, K fitted); fitted with M1 (shared) or M2."""
    rows = []
    for i, (d, K) in enumerate(itertools.product(DELAYS, GAINS)):
        fit = tc.fit_controller(_synthetic_measured(episodes, d, K, seed + i), "M1")
        rows.append(("shared", d, np.full(6, K), fit.params.delay, np.asarray(fit.params.gain)))
    for i, (d, K) in enumerate(itertools.product(DELAYS, PER_JOINT)):
        fit = tc.fit_controller(_synthetic_measured(episodes, d, K, seed + 100 + i), "M2")
        rows.append(("per joint", d, np.asarray(K), fit.params.delay, np.asarray(fit.params.gain)))
    return rows


def _check_recovery(rows, label):
    worst = max(float(np.abs(k_fit - k).max()) for _, _, k, _, k_fit in rows)
    print(f"\nC4 ({label}): {len(rows)} cases; largest K error {worst:.2e}")
    for case, d, k, d_fit, k_fit in rows:
        assert d_fit == d, (case, d, k, d_fit)
        assert np.abs(k_fit - k).max() <= 0.05, (case, d, k, k_fit)


def test_c4_recovery_on_a_synthetic_staircase():
    """C4's check on a demo-like synthetic command, so it also runs without the dataset."""
    _check_recovery(_recover(_staircase_episodes(), seed=1000), "synthetic staircase")


@needs_data
def test_c4_recovery_on_the_real_commands_of_the_fitting_half(data, split):
    """C4: the real commanded joints of the fitting half, so the test signal has the real steps."""
    episodes = tc.episode_joints(data, split.fit)
    assert [e.episode for e in episodes] == list(split.fit)
    _check_recovery(_recover(episodes, seed=2000), "real commands, fitting half")


def test_fit_m0_finds_the_delay():
    episodes = _synthetic_measured(_staircase_episodes(n=6), 4, 1.0, seed=7)
    fit = tc.fit_controller(episodes, "M0")
    assert fit.params.delay == 4 and fit.params.gain == (1.0,) * 6
    assert fit.sse_by_delay.shape == (tc.MAX_DELAY + 1,)
    assert int(np.argmin(fit.sse_by_delay)) == 4


# --- C7 and the split ---------------------------------------------------------------------------


def test_selection_prefers_the_simpler_model_within_0_05_mm():
    assert tc.select_model({"M0": 1.50e-3, "M1": 1.46e-3, "M2": 1.40e-3}) == "M2"
    assert tc.select_model({"M0": 1.50e-3, "M1": 1.44e-3, "M2": 1.40e-3}) == "M1"
    assert tc.select_model({"M0": 1.44e-3, "M1": 1.42e-3, "M2": 1.40e-3}) == "M0"
    assert tc.select_model({"M0": 1.30e-3, "M1": 1.42e-3, "M2": 1.40e-3}) == "M0"


@needs_data
def test_m0_at_6_frames_reproduces_wp61_lag_errors(data, split):
    """The error measure is WP 6.1's: M0 with d = 6 on WP 6.1's frames gives its 1.61 mm."""
    from twin.demo_check import lag_errors

    ref = lag_errors(data, split.calibration, 6).pos
    m0 = tc.ControllerParams("M0", 6, (1.0,) * 6)
    ours = tc.tcp_errors(tc.episode_joints(data, split.calibration), m0, start=7)
    np.testing.assert_allclose(ours.pos, ref, rtol=0, atol=1e-12)
    print(f"\nM0 d=6, WP 6.1 frames, calibration half: median {np.median(ours.pos) / MM:.4f} mm")
    assert round(float(np.median(ours.pos)) / MM, 2) == 1.61


@needs_data
def test_split_the_calibration_half_never_enters_the_fit(data, split):
    """Calibration-half joints set to NaN: the fit is unchanged (and reads the fitting half)."""
    cal_rows = np.concatenate([data.rows(e) for e in split.calibration])
    ja, js = data.joint_action.copy(), data.joint_state.copy()
    ja[cal_rows], js[cal_rows] = np.nan, np.nan
    poisoned = dataclasses.replace(data, joint_action=ja, joint_state=js)
    a = tc.fit_on_split(data, split, models=("M1",))["M1"]
    b = tc.fit_on_split(poisoned, split, models=("M1",))["M1"]
    assert a.episodes == tuple(split.fit)
    assert a.params == b.params
    assert np.array_equal(a.sse_by_delay, b.sse_by_delay)


@needs_data
def test_c7_real_fit_on_the_calibration_half(data, split):
    """C7: the chosen model's calibration-half median <= 1.61 mm and p95 <= 5 mm."""
    fits = tc.fit_on_split(data, split)
    cal = tc.episode_joints(data, split.calibration)
    errs = {m: tc.tcp_errors(cal, fit.params) for m, fit in fits.items()}
    medians = {m: float(np.median(e.pos)) for m, e in errs.items()}
    chosen = tc.select_model(medians)
    pos = errs[chosen].pos
    print(
        "\nC7:",
        {m: (f.params.delay, tuple(round(k, 4) for k in f.params.gain)) for m, f in fits.items()},
        {m: round(v / MM, 4) for m, v in medians.items()},
        f"chosen {chosen}: median {np.median(pos) / MM:.4f} mm, "
        f"p95 {np.percentile(pos, 95) / MM:.4f} mm, max {pos.max() / MM:.4f} mm",
    )
    assert np.median(pos) <= 1.61 * MM
    assert np.percentile(pos, 95) <= 5.0 * MM
    # the stored config is this fit, not a hand-edited number
    stored = json.loads(tc.CONFIG_PATH.read_text())
    assert stored["chosen"] == chosen
    assert tc.load_controller_params() == fits[chosen].params
    for m, fit in fits.items():
        assert tc.load_controller_params(model=m) == fit.params
    assert stored["fit_episodes"] == list(split.fit)
    assert stored["evaluation_episodes"] == list(split.calibration)
    for key in ("source", "split", "date", "frames", "selection_rule", "model_family"):
        assert stored[key], key
