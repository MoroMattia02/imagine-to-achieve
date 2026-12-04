"""WP 3.4 + 6.2, Part A: sensitivity of the twin to psi (``docs/thesis/wp34_62_spec.md`` section 1).

Fixed before the first run (2 Dec, and your answers of 4 Dec):
- scenarios S1-S3 (scripted close at theta0 = 45, 35, 55 deg, the path re-derived from theta0 as
  in WP 2.3) and S4 (off-demo: S1 stopped where the default lid reaches 10 deg, the TCP lifts
  5 cm in 0.5 s and holds 2 s);
- columns: psi main (hinge frictionloss, hinge damping, mu finger-lid, mu base-table), psi extra
  (lid mass, lid COM fraction, base mass, theta_snap), geometry for comparison (theta0 +-5 deg,
  hinge setback and height +-1 cm, laptop yaw +-10 deg; the robot path fixed, the base fixed,
  the yaw about the hinge middle);
- global sweep: 5 points over each column's prior range (log-spaced for log-uniform priors);
  local: central differences in ln p (x1.1 and /1.1) at the default and at 10 snap-prior draws;
- classification (C3 reproducibility; the rule): visible in demos if the sweep moves theta(t) by
  >= 1 deg at some frame or the base by >= 2 mm in S1, S2 or S3; off-demo only if not, but in S4;
  invisible otherwise; a confounded pair has |cosine| >= 0.95 at the default and in >= 8 of 10
  draws (on the stacked S1-S3 matrix).

Deliberate breaks this file must catch: the output taken from the TCP instead of the lid (the
analytic lid-mass column below), the classification computed from the local measure instead of
the global sweep (the threshold test), and the snap prior silently off in S4 (your addition).
"""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from twin import scene as ts  # noqa: E402
from twin import sensitivity as tsens  # noqa: E402
from twin.robot import fk  # noqa: E402

DEG = math.pi / 180.0
MM = 1e-3


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


@pytest.fixture(scope="module")
def geometry(cfg):
    return ts.LaptopGeometry.from_config(cfg)


@pytest.fixture(scope="module")
def columns(cfg):
    return {c.name: c for c in tsens.all_columns(cfg)}


@pytest.fixture(scope="module")
def scenarios(cfg):
    return tsens.build_scenarios(cfg)


@pytest.fixture(scope="module")
def plan(cfg):
    return tsens.default_plan(cfg)


# --- the plan: columns and scenarios ----------------------------------------------------------


def test_columns_follow_the_prior_and_the_spec(cfg, geometry, columns):
    assert list(columns) == [*tsens.MAIN_PSI, *tsens.EXTRA_PSI, *tsens.GEOMETRY]
    main = ("hinge_frictionloss", "hinge_damping", "mu_finger_lid", "mu_base_table")
    assert tsens.MAIN_PSI == main
    assert tsens.EXTRA_PSI == ("lid_mass", "lid_com_fraction", "base_mass", "theta_snap")
    assert tsens.GEOMETRY == ("theta0", "hinge_setback", "hinge_height", "laptop_yaw")
    req = ts.hold_requirement(geometry, 0.5, 0.5)
    expect = {
        "hinge_frictionloss": (1.5 * req, 1.0 * req, 5.0 * req, "log-uniform"),
        "hinge_damping": (0.1, 0.01, 1.0, "log-uniform"),
        "mu_finger_lid": (0.6, 0.2, 1.0, "uniform"),
        "mu_base_table": (0.6, 0.3, 0.9, "uniform"),
        "lid_mass": (0.5, 0.35, 0.65, "uniform"),
        "lid_com_fraction": (0.5, 0.4, 0.6, "uniform"),
        "base_mass": (2.0, 1.5, 3.0, "log-uniform"),
        "theta_snap": (0.0, 0.0, 20 * DEG, "uniform"),
        "theta0": (0.0, -5 * DEG, 5 * DEG, "uniform"),
        "hinge_setback": (0.0, -0.01, 0.01, "uniform"),
        "hinge_height": (0.0, -0.01, 0.01, "uniform"),
        "laptop_yaw": (0.0, -10 * DEG, 10 * DEG, "uniform"),
    }
    for name, (default, lo, hi, dist) in expect.items():
        c = columns[name]
        assert c.dist == dist, name
        assert (c.default, c.lo, c.hi) == pytest.approx((default, lo, hi), rel=1e-12, abs=1e-15)
        pts = c.points(5)
        assert len(pts) == 5 and pts[0] == pytest.approx(lo) and pts[-1] == pytest.approx(hi)
        if dist == "log-uniform":
            np.testing.assert_allclose(np.diff(np.log(pts)), np.log(hi / lo) / 4)
        else:
            np.testing.assert_allclose(np.diff(pts), (hi - lo) / 4)
    assert {c.group for c in columns.values()} == {"main", "extra", "geometry"}


def test_scenarios_s1_to_s3_are_the_scripted_close_at_three_start_angles(cfg, scenarios):
    for name, theta0 in (("S1", 45.0), ("S2", 35.0), ("S3", 55.0)):
        sc = scenarios[name]
        raw = copy.deepcopy(cfg.raw)
        raw["laptop"]["lid_angle0"]["value"] = theta0
        close = ts.scripted_close(ts.SceneConfig(raw))
        assert sc.kind == "demo"
        assert sc.reset_state.lid_angle == pytest.approx(theta0 * DEG)
        assert sc.geometry.lid_angle0 == pytest.approx(theta0 * DEG)
        assert np.array_equal(sc.q, close.q)
        np.testing.assert_array_equal(sc.reset_state.laptop_xy, close.reset_state.laptop_xy)


def test_scenario_s4_stops_at_10_deg_then_lifts_5_cm_and_holds(cfg, scenarios):
    s1, s4 = scenarios["S1"], scenarios["S4"]
    assert s4.kind == "off-demo"
    sim = tsens.SceneSimulator(cfg, scenarios)
    lid = sim("S1", {}).lid
    k = int(np.flatnonzero(lid <= 10 * DEG)[0])
    assert s4.stop_frame == k
    assert np.array_equal(s4.q[: k + 1], s1.q[: k + 1])
    assert len(s4.q) == k + 1 + 15 + 60  # 0.5 s lift, 2 s hold at 30 Hz
    p = fk(s4.q)[:, :3, 3]
    lift = p[-1] - fk(s1.q[k])[:3, 3]
    np.testing.assert_allclose(lift, [0.0, 0.0, 0.05], atol=1e-6)
    np.testing.assert_allclose(p[-60:], np.tile(p[-1], (60, 1)), atol=1e-9)


def test_s4_runs_with_snap_draws(cfg, scenarios, plan, columns):
    """Your addition (4 Dec): the snap prior cannot be silently off where it matters (S4)."""
    assert "S4" in plan.scenarios and plan.snap_prior
    assert len(plan.draws) == 10
    snaps = np.array([d["theta_snap"] for d in plan.draws])
    print(f"\nPart A draws: theta_snap {np.round(np.degrees(snaps), 2)} deg")
    assert snaps.max() > 10 * DEG
    assert columns["theta_snap"].points(plan.n_points).max() > 10 * DEG
    sim = tsens.SceneSimulator(cfg, scenarios)
    draw = next(d for d in plan.draws if d["theta_snap"] > 10 * DEG)
    snapped = sim("S4", draw)
    plain = sim("S4", {})
    assert snapped.snap_active.any() and math.degrees(snapped.lid[-1]) <= 1.0
    assert not plain.snap_active.any() and math.degrees(plain.lid[-1]) > 5.0


def test_draws_are_the_snap_prior(cfg, plan):
    prior = ts.ParamPrior(cfg, snap=True)
    rng = np.random.default_rng(plan.draw_seed)
    for d in plan.draws:
        p = prior.sample(rng)
        assert d == {name: getattr(p, name) for name in tsens.PSI}


# --- C3: reproducibility ----------------------------------------------------------------------


def test_c3_sweeps_and_matrices_are_bitwise_reproducible(cfg, scenarios, columns, plan):
    sim = tsens.SceneSimulator(cfg, {"S1": scenarios["S1"]})
    cols = [columns["hinge_damping"], columns["mu_finger_lid"]]
    points = [{}, plan.draws[0]]
    runs = []
    for workers in (1, 2):
        sweep = tsens.global_sweep(cols, ["S1"], sim, n_points=2, workers=workers)
        local = tsens.local_sensitivity(cols, ["S1"], sim, points, workers=workers)
        runs.append((sweep, local))
    (s1, l1), (s2, l2) = runs
    assert np.array_equal(s1.lid_dev, s2.lid_dev) and np.array_equal(s1.base_dev, s2.base_dev)
    assert np.array_equal(l1.S["S1"], l2.S["S1"])
    assert tsens.digest(s1, l1) == tsens.digest(s2, l2)
    assert np.abs(l1.S["S1"]).max() > 0


# --- the output is the lid: a known analytic column -------------------------------------------


def test_lid_mass_column_matches_the_analytic_free_fall(cfg, geometry, scenarios, columns):
    """A lid released at rest at 30 deg with frictionloss below its gravity torque, no damping.

    Early in the fall the lid's acceleration is alpha = (m g r - F) / (m k^2 + a), with r the
    COM's lever (l_c cos(phi) - t/2 sin(phi), phi = theta - beta), k^2 the lid's inertia about the
    hinge per unit mass, a the armature. MuJoCo's semi-implicit Euler from rest gives
    theta_n = theta_0 - alpha h^2 n (n + 1) / 2 after n substeps, so the lid-mass column is
    d theta / d ln m = -h^2 n (n + 1) / 2 * m (g r a + F k^2) / (m k^2 + a)^2. The arm does not
    move, so a sensitivity taken from the TCP would be zero.
    """
    F, theta0 = 0.25, 30 * DEG
    state = dataclasses.replace(scenarios["S1"].reset_state, lid_angle=theta0)
    sc = tsens.Scenario(
        name="free_fall",
        kind="test",
        q=np.tile(state.q, (2, 1)),
        gripper=np.ones(2),
        reset_state=state,
        geometry=geometry,
        release_angle=theta0,
    )
    sim = tsens.SceneSimulator(
        cfg, {"free_fall": sc}, base={"hinge_frictionloss": F, "hinge_damping": 0.0}
    )
    local = tsens.local_sensitivity([columns["lid_mass"]], ["free_fall"], sim, [{}])
    S = local.S["free_fall"][0][:, 0]  # deg per unit ln m, frames 1 and 2

    m, c, L, t = 0.5, 0.5, geometry.lid_depth, geometry.lid_thickness
    phi = theta0 - geometry.base_tilt
    r = c * L * math.cos(phi) - t / 2 * math.sin(phi)
    k2 = (L * L + t * t) / 12 + (c * L) ** 2 + (t / 2) ** 2
    a = cfg.value("numerical.hinge_armature")
    h = 1.0 / (30 * cfg.value("numerical.substeps"))
    dalpha = m * (ts.GRAVITY * r * a + F * k2) / (m * k2 + a) ** 2
    n = np.array([16, 32])
    expect = np.degrees(-(h**2) * n * (n + 1) / 2 * dalpha)
    print(f"\nlid-mass column, frames 1-2: simulated {S} deg, analytic {expect} deg")
    assert S[0] == pytest.approx(expect[0], rel=0.05)
    assert S[1] == pytest.approx(expect[1], rel=0.10)


# --- the classification rule (toy simulators) -------------------------------------------------


class _Toy:
    """theta(t) and the base as known functions of the columns (module level: picklable)."""

    T = 10

    def __call__(self, scenario: str, values) -> tsens.Outputs:
        v = {"p": 1.0, "q": 1.0, "s": 1.0, "b": 1.0, "a": 1.0, "c": 1.0, **values}
        t = np.arange(1, self.T + 1, dtype=float)
        lid = np.zeros(self.T)
        base = np.zeros((self.T, 2))
        if scenario in ("S1", "S2", "S3"):
            lid += 5 * DEG * max(0.0, 0.5 - v["p"]) * t  # matters only below p = 0.5
            lid += 0.01 * DEG * math.log(v["s"]) * t  # far below 1 deg over its range
            base[:, 0] += 3 * MM * math.log(v["b"]) * t / self.T  # the base only
            lid += 2 * DEG * math.log(v["a"] * v["c"]) * t  # a and c confounded
        else:
            lid += 2 * DEG * math.log(v["q"]) * t  # matters in S4 only
        return tsens.Outputs(
            lid=lid,
            base_xy=base,
            base_yaw=np.zeros(self.T),
            finger_lid_force=np.zeros(self.T),
            tcp_yield=np.zeros(self.T),
            snap_active=np.zeros(self.T, dtype=bool),
        )


def _col(name, lo, hi, dist="log-uniform", default=1.0, group="main"):
    return tsens.Column(name=name, group=group, default=default, lo=lo, hi=hi, dist=dist, unit="1")


def test_threshold_parameter_is_classified_by_the_global_sweep():
    """p matters only below 0.5: zero locally at the default (1.0), visible in the sweep."""
    cols = [_col("p", 0.1, 2.0), _col("s", 0.5, 2.0), _col("b", 0.5, 2.0), _col("q", 0.5, 2.0)]
    scen = ["S1", "S2", "S3", "S4"]
    sweep = tsens.global_sweep(cols, scen, _Toy())
    local = tsens.local_sensitivity(cols, scen, _Toy(), [{}])
    assert not local.S["S1"][0][:, 0].any()  # the local measure misses the threshold
    table = tsens.classify(sweep, local)
    assert table["p"].visibility == "visible in demos"
    assert table["s"].visibility == "invisible"
    assert table["b"].visibility == "visible in demos"  # through the base (>= 2 mm)
    assert table["q"].visibility == "off-demo only"


def test_confounded_pair_needs_the_default_and_8_of_10_draws():
    cols = [_col("a", 0.5, 2.0), _col("c", 0.5, 2.0), _col("p", 0.1, 2.0)]
    scen = ["S1", "S2", "S3"]
    sweep = tsens.global_sweep(cols, scen, _Toy())
    draws = [{"a": 1.2, "c": 0.9, "p": 0.3 + 0.01 * i} for i in range(10)]
    local = tsens.local_sensitivity(cols, scen, _Toy(), [{}, *draws])
    table = tsens.classify(sweep, local)
    assert table["a"].confounded_with == ("c",) and table["c"].confounded_with == ("a",)
    assert table["p"].confounded_with == ()
    cos = local.cosines(0, scen)
    assert cos[0, 1] == pytest.approx(1.0)
    # 7 of 10 draws are not enough
    weak = tsens.LocalResult(
        columns=local.columns,
        scenarios=local.scenarios,
        points=local.points,
        S={k: [s.copy() for s in v] for k, v in local.S.items()},
    )
    for i in (1, 2, 3):  # draws 0-2 (points 1-3): break the a-c alignment
        for k in scen:
            weak.S[k][i][:, 1] = np.where(np.arange(len(weak.S[k][i])) % 2, 1.0, -1.0)
    assert tsens.classify(sweep, weak)["a"].confounded_with == ()


def test_rule_thresholds_are_the_spec_values():
    r = tsens.RULE
    assert (r.lid_deg, r.base_m, r.cosine, r.min_draws) == (1.0, 2e-3, 0.95, 8)
    assert r.demo == ("S1", "S2", "S3") and r.off_demo == ("S4",)


def test_recovery_reaches_the_target_on_a_toy():
    cols = [_col("a", 0.5, 2.0)]
    targets = [{"a": 1.37}, {"a": 0.61}]
    res = tsens.recover(cols, ["S1", "S2", "S3"], _Toy(), targets, n_random=50, seed=0)
    for row in res:
        assert row.success and row.max_error_deg <= 0.5
        assert row.fitted["a"] == pytest.approx(row.target["a"], rel=0.02)
