"""WP 3.4 + 6.2, C1: theta_snap, the lid falling shut near closed (O33).

``docs/thesis/wp34_62_spec.md`` section 0 (your decision of 2 Dec) and C1 (fixed before the first
run): the default psi (theta_snap = 0) gives WP 2.3's rollouts bitwise; with theta_snap = 15 deg a
lid released at 10 deg closes (<= 1 deg) within 2 s, and one released at 20 deg holds (A2's
1e-6 m). Below theta_snap a closing torque frictionloss + m g l_c acts on the lid (placeholder);
a draw's hold condition applies on [theta_snap, theta0].

Your decision of 4 Dec: theta_snap is drawn only by the opt-in prior ``ParamPrior(cfg,
snap=True)`` (theta_snap is its last draw); ``ParamPrior(cfg)`` stays WP 2.3's prior bit for bit,
so WP 2.3's tests and results stay comparable. Theta for verdicts must use ``snap=True``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import platform
import sys

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin import scene as ts  # noqa: E402

DEG = math.pi / 180.0

# sha256 of (qpos, qvel) of WP 2.3's scripted close (default psi; and the first draw of
# ParamPrior(cfg) with seed 4, A4's seed) and of the 50 draws of seed 3 (7 floats each), recorded
# on 4 Dec 2026 from the code of commit 2f78a23 (WP 2.3, before this WP) on the lab PC. Bitwise
# digests depend on the platform and the library versions, so they are checked only there.
WP23_PLATFORM = ("linux", "x86_64", "4.0.1", "2.4.6")
WP23_DIGESTS = {
    "default_close": "8b574c8d832d15c91e667ca570f4a11aa222eeff75b1f5bebfa0286fa03df3b7",
    "seed4_draw0_close": "e05d7237c93756c4cb63f2a1df81030358527ab413240bd1235d3a4a26304502",
    "seed3_50_draws": "7c351131e405ff7fccdb66dc07d253c334e3db2078c51c181473bbeb6b533246",
}
_ON_WP23_PLATFORM = (
    sys.platform,
    platform.machine(),
    mujoco.__version__,
    np.__version__,
) == WP23_PLATFORM


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


@pytest.fixture(scope="module")
def geometry(cfg):
    return ts.LaptopGeometry.from_config(cfg)


@pytest.fixture(scope="module")
def close(cfg):
    return ts.scripted_close(cfg)


@pytest.fixture(scope="module")
def default_params(cfg, geometry):
    return ts.PhysicsParams.from_config(cfg, geometry)


def _digest(r) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(r.qpos).tobytes())
    h.update(np.ascontiguousarray(r.qvel).tobytes())
    return h.hexdigest()


def _null(cfg, params, state, seconds):
    scene = ts.LaptopScene(cfg, params=params)
    scene.reset(state)
    x0 = scene.point_positions()
    n = int(round(seconds * 30))
    r = scene.step_chunk(np.tile(state.q, (n, 1)), np.full(n, state.gripper))
    return float(np.linalg.norm(scene.point_positions() - x0, axis=1).max()), r


# --- the default psi is WP 2.3's ---------------------------------------------------------------


def test_default_theta_snap_is_zero_from_the_config(cfg, default_params):
    leaf = cfg.entry("physics.theta_snap")
    assert leaf["value"] == 0.0 and leaf["unit"] == "deg" and leaf["item"] == "O33"
    assert default_params.theta_snap == 0.0
    prior = cfg.entry("prior.theta_snap")
    assert prior["value"] == [0.0, 20.0] and prior["dist"] == "uniform" and prior["unit"] == "deg"
    assert prior["source"] == "placeholder" and prior["item"] == "O33"


def test_c1_default_psi_never_applies_the_snap_torque(cfg, close):
    """theta_snap = 0 means no effect, even where the soft joint limit lets the lid go below 0."""
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    r = scene.step_chunk(close.q, close.gripper)
    assert r.lid_angle.min() < 0.0  # the lid does go below 0 (V31), so "< theta_snap" alone fires
    assert not r.snap_active.any()
    assert not scene.data.qfrc_applied.any()


@pytest.mark.skipif(not _ON_WP23_PLATFORM, reason=f"digests recorded on {WP23_PLATFORM}")
def test_c1_default_psi_gives_wp23_rollouts_bitwise(cfg, close):
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    assert _digest(scene.step_chunk(close.q, close.gripper)) == WP23_DIGESTS["default_close"]

    p = ts.ParamPrior(cfg).sample(np.random.default_rng(4))
    assert p.theta_snap == 0.0
    scene = ts.LaptopScene(cfg, params=p)
    scene.reset(close.reset_state)
    assert _digest(scene.step_chunk(close.q, close.gripper)) == WP23_DIGESTS["seed4_draw0_close"]

    prior, rng, h = ts.ParamPrior(cfg), np.random.default_rng(3), hashlib.sha256()
    for _ in range(50):
        d = prior.sample(rng)
        h.update(
            np.array(
                [
                    d.hinge_frictionloss,
                    d.hinge_damping,
                    d.lid_mass,
                    d.lid_com_fraction,
                    d.base_mass,
                    d.mu_finger_lid,
                    d.mu_base_table,
                ]
            ).tobytes()
        )
    assert h.hexdigest() == WP23_DIGESTS["seed3_50_draws"]


# --- the snap torque (C1) ------------------------------------------------------------------------


def test_snap_torque_is_frictionloss_plus_m_g_lc(geometry, default_params):
    p = dataclasses.replace(default_params, theta_snap=15 * DEG)
    lc = p.lid_com_fraction * geometry.lid_depth
    expect = p.hinge_frictionloss + p.lid_mass * ts.GRAVITY * lc
    assert ts.snap_torque(geometry, p) == pytest.approx(expect, rel=1e-12)


def test_c1_lid_released_below_theta_snap_closes_within_2_s(cfg, close, default_params):
    """Released at 10 deg with theta_snap = 15 deg: <= 1 deg 2 s after the release.

    The release is the reset (its 0.5 s settle included, with the torque acting), so the lid is
    read 1.5 s into the null action, and must stay closed to the end of 2 s.
    """
    params = dataclasses.replace(default_params, theta_snap=15 * DEG)
    state = dataclasses.replace(close.reset_state, lid_angle=10 * DEG)
    _, r = _null(cfg, params, state, 2.0)
    at_2s = int(round((2.0 - cfg.value("numerical.settle_time")) * 30)) - 1
    print(
        f"\nC1: released at 10 deg: lid at 2 s {math.degrees(r.lid_angle[at_2s]):.4f} deg, "
        f"max after {math.degrees(r.lid_angle[at_2s:].max()):.4f} deg; snap frames "
        f"{int(r.snap_active.sum())}/{len(r.snap_active)}"
    )
    assert r.snap_active.any()
    assert math.degrees(r.lid_angle[at_2s:].max()) <= 1.0


def test_c1_lid_released_above_theta_snap_holds(cfg, close, default_params):
    """Released at 20 deg with theta_snap = 15 deg: every body <= 1e-6 m in 5 s (A2)."""
    params = dataclasses.replace(default_params, theta_snap=15 * DEG)
    state = dataclasses.replace(close.reset_state, lid_angle=20 * DEG)
    moved, r = _null(cfg, params, state, 5.0)
    print(f"\nC1: released at 20 deg: largest motion in 5 s {moved:.3e} m")
    assert not r.snap_active.any()
    assert moved <= 1e-6


# --- the hold range and the opt-in prior ---------------------------------------------------------


def test_hold_range_starts_at_theta_snap_when_positive(geometry, default_params):
    assert ts.hold_range_low(geometry, 0.0) == geometry.theta_hold_min
    assert ts.hold_range_low(geometry, 5 * DEG) == 5 * DEG
    assert ts.hold_range_low(geometry, 18 * DEG) == 18 * DEG
    # default psi (theta_snap = 0): WP 2.3's requirement on [theta_hold_min, theta0]
    assert ts.hold_requirement(geometry, 0.5, 0.5) == ts.hold_requirement(
        geometry, 0.5, 0.5, theta_low=geometry.theta_hold_min
    )
    m, c = default_params.lid_mass, default_params.lid_com_fraction
    req5 = ts.hold_requirement(geometry, m, c, theta_low=5 * DEG)
    lc, beta = c * geometry.lid_depth, geometry.base_tilt
    assert req5 == pytest.approx(m * ts.GRAVITY * lc * math.cos(5 * DEG - beta), rel=1e-12)
    snap5 = dataclasses.replace(default_params, theta_snap=5 * DEG)
    assert ts.hold_ok(geometry, dataclasses.replace(snap5, hinge_frictionloss=req5))
    assert not ts.hold_ok(geometry, dataclasses.replace(snap5, hinge_frictionloss=0.99 * req5))


def test_default_prior_has_no_snap(cfg):
    draws = [ts.ParamPrior(cfg).sample(np.random.default_rng(s)) for s in range(20)]
    assert all(p.theta_snap == 0.0 for p in draws)


def test_snap_prior_draws_theta_snap_last_and_holds_on_its_own_range(cfg, geometry):
    plain = ts.ParamPrior(cfg).sample(np.random.default_rng(11))
    snap_prior = ts.ParamPrior(cfg, snap=True)
    first = snap_prior.sample(np.random.default_rng(11))
    # theta_snap is the last draw: every other drawn field matches the plain prior's first draw
    for name in (
        "hinge_damping",
        "lid_mass",
        "lid_com_fraction",
        "base_mass",
        "mu_finger_lid",
        "mu_base_table",
    ):
        assert getattr(first, name) == getattr(plain, name), name
    rng = np.random.default_rng(12)
    draws = [snap_prior.sample(rng) for _ in range(200)]
    again_rng = np.random.default_rng(12)
    again = [ts.ParamPrior(cfg, snap=True).sample(again_rng) for _ in range(200)]
    assert draws == again
    snaps = np.array([p.theta_snap for p in draws])
    assert snaps.min() >= 0.0 and snaps.max() <= 20 * DEG
    assert (snaps > 15 * DEG).any() and (snaps < 5 * DEG).any()
    for p in draws:
        assert ts.hold_ok(geometry, p)
        low = ts.hold_range_low(geometry, p.theta_snap)
        req = ts.hold_requirement(geometry, p.lid_mass, p.lid_com_fraction, theta_low=low)
        assert 1.0 - 1e-12 <= p.hinge_frictionloss / req <= 5.0 + 1e-12
    assert snap_prior.rejection_rate == 0.0


def test_param_prior_docstring_says_theta_needs_snap():
    """Your addition of 4 Dec: Theta for verdicts (T7, WP 5.1) must be built with snap=True."""
    doc = ts.ParamPrior.__doc__
    assert "snap=True" in doc and "Theta" in doc
