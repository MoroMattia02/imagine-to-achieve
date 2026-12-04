"""Sensitivity of the twin to psi: which parameters the cameras could see (WP 3.4, Part A).

``docs/thesis/wp34_62_spec.md`` section 1, on the WP 2.3 scene (``twin.scene``). Fixed before the
first run (2 Dec, and your answers of 4 Dec):

- **Scenarios**: S1-S3, the scripted close at theta0 = 45, 35, 55 deg (the path and the laptop
  placement re-derived from theta0 as in WP 2.3; demo-like); S4, off-demo: S1 stopped at the frame
  where the default lid first reaches 10 deg, then the TCP lifts 5 cm in 0.5 s (min-jerk) and
  holds 2 s (what an RL policy could do).
- **Columns**: psi main (proposal Step 1: hinge frictionloss, hinge damping, mu finger-lid, mu
  base-table), psi extra (lid mass, lid COM fraction, base mass, theta_snap), and geometry for
  comparison only (not psi): theta0 +-5 deg, hinge setback and hinge height +-1 cm, laptop yaw
  +-10 deg, as offsets. A geometry offset keeps the robot path and the base where they are: the
  setback and height move the hinge (and the lid) relative to the base, the yaw turns the laptop
  about the hinge middle, theta0 changes the start lid angle only.
- **Outputs per frame**: the lid angle theta(t) and the base pose (hinge middle x, y and yaw,
  relative to the run's own settled start), what a calibrated camera could see; report only: the
  finger-lid force and the TCP yield (TCP vs FK of the targets), which no camera sees.
- **Global sweep** (``global_sweep``): each column over its prior range at 5 points (log-spaced
  for log-uniform priors), the others at the default; max_t |theta - theta_default| and the max
  base displacement difference per scenario.
- **Local** (``local_sensitivity``): central differences in ln p (p x 1.1 and p / 1.1) at the
  default psi and at 10 draws of the snap prior (``ParamPrior(snap=True)``, fixed seed), giving
  S_tj = d theta(t) / d ln p_j [deg per unit ln p_j]; column norms, pairwise cosines and the
  condition number of the stacked S1-S3 matrix. theta_snap is 0 at the default, so its local
  column there is exactly zero (a factor of 0 is 0): the matrix is singular at the default and the
  condition number is reported with and without that column.
- **Classification** (``classify``, ``RULE``): visible in demos if the global sweep moves theta(t)
  by >= 1 deg at some frame or the base by >= 2 mm in S1, S2 or S3; off-demo only if not, but in
  S4; invisible otherwise; a confounded pair has |cosine| >= 0.95 on the stacked S1-S3 matrix at
  the default and in >= 8 of the 10 draws (a zero column has no cosine). The global sweep decides
  visibility because the local measure misses threshold effects. 1 deg and 2 mm are provisional
  (WP 3.3 gives the side camera's real precision).
- **Synthetic recovery** (``recover``), only for the psi columns visible in demos: 5 targets (the
  default psi with those columns drawn from their column ranges, hold test as rejection); theta(t)
  of S1-S3 fitted back by random search (500 draws) plus a pattern-search refine; success means
  every frame within 0.5 deg.

Runs are independent and deterministic, so a process pool (``workers``) maps them in order and
the results are bitwise the same for any number of workers (C3).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import multiprocessing as mp
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from twin import scene as ts
from twin.robot import fk

MAIN_PSI = ("hinge_frictionloss", "hinge_damping", "mu_finger_lid", "mu_base_table")
EXTRA_PSI = ("lid_mass", "lid_com_fraction", "base_mass", "theta_snap")
PSI = MAIN_PSI + EXTRA_PSI
GEOMETRY = ("theta0", "hinge_setback", "hinge_height", "laptop_yaw")
DEG = math.pi / 180.0
# geometry offsets of the global sweep: lengths +-1 cm, theta0 +-5 deg, yaw +-10 deg (4 Dec)
GEOMETRY_RANGE = {
    "theta0": (5.0 * DEG, "rad"),
    "hinge_setback": (0.01, "m"),
    "hinge_height": (0.01, "m"),
    "laptop_yaw": (10.0 * DEG, "rad"),
}
SCENARIO_THETA0 = {"S1": 45.0, "S2": 35.0, "S3": 55.0}  # deg
S4_STOP_ANGLE = 10.0 * DEG
S4_LIFT, S4_LIFT_TIME, S4_HOLD_TIME = 0.05, 0.5, 2.0  # m, s, s
N_POINTS = 5
REL_STEP = 0.1  # local: p x 1.1 and p / 1.1
N_DRAWS = 10
DRAW_SEED = 20261204  # the date the plan was fixed
N_TARGETS, N_RANDOM = 5, 500
RECOVERY_SEED = 20261205
RECOVERY_TOL_DEG = 0.5
REFINE_STEP0, REFINE_STEP_MIN, REFINE_ITERS = 0.05, 1.0 / 512.0, 40


@dataclass(frozen=True)
class Rule:
    """The classification rule of spec section 1, fixed before any run."""

    lid_deg: float = 1.0
    base_m: float = 2e-3
    cosine: float = 0.95
    min_draws: int = 8
    demo: tuple[str, ...] = ("S1", "S2", "S3")
    off_demo: tuple[str, ...] = ("S4",)


RULE = Rule()


# --- columns ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One varied quantity: its default, range [lo, hi] and distribution (prior or offset)."""

    name: str
    group: str  # "main", "extra" (psi) or "geometry"
    default: float
    lo: float
    hi: float
    dist: str  # "uniform" or "log-uniform"
    unit: str

    def points(self, n: int = N_POINTS) -> np.ndarray:
        """``n`` sweep points over [lo, hi]: log-spaced for a log-uniform prior, else linear."""
        if self.dist == "log-uniform":
            return np.exp(np.linspace(math.log(self.lo), math.log(self.hi), n))
        return np.linspace(self.lo, self.hi, n)

    def to_unit(self, x: float) -> float:
        if self.dist == "log-uniform":
            return (math.log(x) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (x - self.lo) / (self.hi - self.lo)

    def from_unit(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0)
        if self.dist == "log-uniform":
            return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + u * (self.hi - self.lo)


def psi_columns(cfg: ts.SceneConfig) -> list[Column]:
    """The 8 psi columns, ranges from ``prior.*`` of the scene config, defaults = default psi.

    The hinge friction's range is the prior's factor range times the default lid's hold
    requirement (absolute N m); the lid mass's is the prior's factor range times its default.
    """
    g = ts.LaptopGeometry.from_config(cfg)
    p = ts.PhysicsParams.from_config(cfg, g)
    req = ts.hold_requirement(g, p.lid_mass, p.lid_com_fraction)
    v = cfg.value

    def prior(name, scale=1.0):
        lo, hi = v(f"prior.{name}")
        return lo * scale, hi * scale, cfg.entry(f"prior.{name}")["dist"]

    out = []
    for name, group, unit, src, scale in (
        ("hinge_frictionloss", "main", "N m", "hinge_frictionloss_factor", req),
        ("hinge_damping", "main", "N m s/rad", "hinge_damping", 1.0),
        ("mu_finger_lid", "main", "1", "mu_finger_lid", 1.0),
        ("mu_base_table", "main", "1", "mu_base_table", 1.0),
        ("lid_mass", "extra", "kg", "lid_mass_factor", v("laptop.lid_mass")),
        ("lid_com_fraction", "extra", "1", "lid_com_fraction", 1.0),
        ("base_mass", "extra", "kg", "base_mass", 1.0),
        ("theta_snap", "extra", "rad", "theta_snap", 1.0),
    ):
        lo, hi, dist = prior(src, scale)
        out.append(Column(name, group, float(getattr(p, name)), lo, hi, dist, unit))
    return out


def geometry_columns(cfg: ts.SceneConfig) -> list[Column]:
    """The 4 geometry offsets (for comparison only; not psi)."""
    return [
        Column(name, "geometry", 0.0, -d, d, "uniform", unit)
        for name, (d, unit) in GEOMETRY_RANGE.items()
    ]


def all_columns(cfg: ts.SceneConfig) -> list[Column]:
    return psi_columns(cfg) + geometry_columns(cfg)


# --- scenarios and the simulator ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Scenario:
    """A fixed robot path (joint targets at 30 Hz) and the laptop's reset state."""

    name: str
    kind: str  # "demo", "off-demo" or "test"
    q: np.ndarray  # (N, 6) joint targets
    gripper: np.ndarray  # (N,)
    reset_state: ts.SceneState
    geometry: ts.LaptopGeometry
    stop_frame: int | None = None  # S4: the S1 frame where the push stops
    release_angle: float | None = None  # after the settle, the lid is set here at rest (tests)


@dataclass(eq=False)
class Outputs:
    """Per frame of one run: what a camera could see, and the report-only quantities."""

    lid: np.ndarray  # (N,) rad
    base_xy: np.ndarray  # (N, 2) m, hinge middle relative to the settled start
    base_yaw: np.ndarray  # (N,) rad, relative to the settled start
    finger_lid_force: np.ndarray  # (N,) N (report only)
    tcp_yield: np.ndarray  # (N,) m, |TCP - FK(target)| (report only)
    snap_active: np.ndarray  # (N,) bool


def _with_theta0(cfg: ts.SceneConfig, theta0_deg: float) -> ts.SceneConfig:
    if cfg.raw["laptop"]["lid_angle0"]["value"] == theta0_deg:
        return cfg
    raw = copy.deepcopy(cfg.raw)
    raw["laptop"]["lid_angle0"]["value"] = theta0_deg
    return ts.SceneConfig(raw, cfg.path)


class SceneSimulator:
    """``simulate(scenario, values) -> Outputs``: one run of the scene (picklable for a pool).

    ``values`` maps column names to values; a missing column takes ``base`` or else its default
    (the default psi of the config; geometry offsets 0). ``numerical`` overrides the simulator
    settings.
    """

    def __init__(
        self,
        cfg: ts.SceneConfig,
        scenarios: Mapping[str, Scenario],
        *,
        base: Mapping[str, float] | None = None,
        numerical: ts.NumericalSettings | None = None,
    ):
        self.cfg = cfg
        self.scenarios = dict(scenarios)
        self.base = dict(base or {})
        self.numerical = numerical
        self.default_params = ts.PhysicsParams.from_config(cfg, ts.LaptopGeometry.from_config(cfg))

    def params(self, values: Mapping[str, float]) -> ts.PhysicsParams:
        v = {**self.base, **values}
        return dataclasses.replace(self.default_params, **{k: v[k] for k in PSI if k in v})

    def admissible(self, values: Mapping[str, float], scenario: str = "S1") -> bool:
        """The analytic hold test (``hold_ok``) of the psi these values give."""
        return ts.hold_ok(self.scenarios[scenario].geometry, self.params(values))

    def __call__(self, scenario: str, values: Mapping[str, float]) -> Outputs:
        sc = self.scenarios[scenario]
        v = {**self.base, **values}
        g, st = sc.geometry, sc.reset_state
        ds, dh = v.get("hinge_setback", 0.0), v.get("hinge_height", 0.0)
        hinge_xy = st.laptop_xy
        if ds or dh:  # move the hinge relative to the base, keep the base where it is
            R, p = ts.laptop_base_pose(g, st.laptop_xy, st.laptop_yaw)
            g = dataclasses.replace(
                g, hinge_setback=g.hinge_setback + ds, hinge_height=g.hinge_height + dh
            )
            hinge_xy = p[:2] + (R @ g.hinge_point)[:2]
        state = dataclasses.replace(
            st,
            laptop_xy=np.array(hinge_xy, dtype=np.float64),
            laptop_yaw=st.laptop_yaw + v.get("laptop_yaw", 0.0),
            lid_angle=st.lid_angle + v.get("theta0", 0.0),
        )
        scene = ts.LaptopScene(
            self.cfg, params=self.params(v), geometry=g, numerical=self.numerical
        )
        scene.reset(state)
        if sc.release_angle is not None:
            scene.data.qpos[scene._lid_q] = sc.release_angle
            scene.data.qvel[scene._lid_v] = 0.0
            scene._mj.mj_forward(scene.model, scene.data)
        start = scene.get_state()
        r = scene.step_chunk(sc.q, sc.gripper)
        yaw = r.base_pose[:, 2] - start.laptop_yaw
        return Outputs(
            lid=r.lid_angle,
            base_xy=r.base_pose[:, :2] - start.laptop_xy,
            base_yaw=np.angle(np.exp(1j * yaw)),
            finger_lid_force=r.finger_lid_force,
            tcp_yield=np.linalg.norm(r.tcp - fk(sc.q)[:, :3, 3], axis=1),
            snap_active=r.snap_active,
        )


def build_scenarios(cfg: ts.SceneConfig) -> dict[str, Scenario]:
    """S1-S4 of spec section 1 (S4 needs one default run of S1 to find its stop frame)."""
    from twin.ik import track_path

    out = {}
    for name, theta0 in SCENARIO_THETA0.items():
        c = _with_theta0(cfg, theta0)
        close = ts.scripted_close(c)
        out[name] = Scenario(
            name,
            "demo",
            close.q,
            close.gripper,
            close.reset_state,
            ts.LaptopGeometry.from_config(c),
        )
    s1 = out["S1"]
    lid = SceneSimulator(cfg, {"S1": s1})("S1", {}).lid
    reached = np.flatnonzero(lid <= S4_STOP_ANGLE)
    if not reached.size:
        raise RuntimeError("S1's default lid never reaches 10 deg")
    k = int(reached[0])
    rate = cfg.value("numerical.frame_rate")
    n_lift, n_hold = int(round(S4_LIFT_TIME * rate)), int(round(S4_HOLD_TIME * rate))
    tau = np.arange(1, n_lift + 1) / n_lift
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    T0 = fk(s1.q[k])
    T = np.tile(T0, (n_lift + n_hold, 1, 1))
    T[:, 2, 3] = T0[2, 3] + S4_LIFT * np.r_[s, np.ones(n_hold)]
    path = track_path(T, s1.q[k], dt=1.0 / rate)
    if not np.all(path.converged):
        raise RuntimeError("S4: IK did not converge on the lift")
    q = np.vstack([s1.q[: k + 1], path.q])
    out["S4"] = Scenario(
        "S4", "off-demo", q, np.ones(len(q)), s1.reset_state, s1.geometry, stop_frame=k
    )
    return out


# --- parallel runs ------------------------------------------------------------------------------

_WORKER_SIMULATE: Callable | None = None


def _init_worker(simulate: Callable) -> None:
    global _WORKER_SIMULATE
    _WORKER_SIMULATE = simulate


def _run_task(task):
    return _WORKER_SIMULATE(*task)


def run_many(simulate: Callable, tasks: Sequence[tuple[str, dict]], workers: int = 1) -> list:
    """``[simulate(name, values) for (name, values) in tasks]``, in order; a pool if workers > 1."""
    if workers <= 1 or len(tasks) <= 1:
        return [simulate(name, values) for name, values in tasks]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(simulate,),
    ) as ex:
        return list(ex.map(_run_task, tasks, chunksize=max(1, len(tasks) // (8 * workers))))


# --- the global sweep ---------------------------------------------------------------------------


@dataclass(eq=False)
class SweepResult:
    """One run per (column, point, scenario), compared with the default run of the scenario."""

    columns: tuple[Column, ...]
    scenarios: tuple[str, ...]
    points: np.ndarray  # (n_cols, n_points)
    lid_dev_deg: np.ndarray  # (n_cols, n_points, n_scen): max_t |theta - theta_default|
    base_dev: np.ndarray  # (n_cols, n_points, n_scen) m: max_t |base_xy - base_xy_default|
    yaw_dev_deg: np.ndarray  # (n_cols, n_points, n_scen)
    max_force: np.ndarray  # (n_cols, n_points, n_scen) N (report only)
    max_yield: np.ndarray  # (n_cols, n_points, n_scen) m (report only)
    default: dict  # scenario -> Outputs of the default run

    @property
    def lid_dev(self) -> np.ndarray:
        return self.lid_dev_deg


def global_sweep(
    columns: Sequence[Column],
    scenarios: Sequence[str],
    simulate: Callable,
    *,
    n_points: int = N_POINTS,
    workers: int = 1,
) -> SweepResult:
    """One-at-a-time sweep of each column over its range (spec section 1, measure 1)."""
    columns, scenarios = tuple(columns), tuple(scenarios)
    points = np.array([c.points(n_points) for c in columns])
    tasks = [(s, {}) for s in scenarios] + [
        (s, {c.name: float(x)})
        for c, pts in zip(columns, points, strict=True)
        for x in pts
        for s in scenarios
    ]
    outs = run_many(simulate, tasks, workers)
    default = dict(zip(scenarios, outs[: len(scenarios)], strict=True))
    shape = (len(columns), n_points, len(scenarios))
    arr = {k: np.zeros(shape) for k in ("lid", "base", "yaw", "force", "yield")}
    it = iter(outs[len(scenarios) :])
    for i in range(len(columns)):
        for j in range(n_points):
            for k, s in enumerate(scenarios):
                o, d = next(it), default[s]
                arr["lid"][i, j, k] = math.degrees(float(np.abs(o.lid - d.lid).max()))
                arr["base"][i, j, k] = float(np.linalg.norm(o.base_xy - d.base_xy, axis=1).max())
                dyaw = np.angle(np.exp(1j * (o.base_yaw - d.base_yaw)))
                arr["yaw"][i, j, k] = math.degrees(float(np.abs(dyaw).max()))
                arr["force"][i, j, k] = float(o.finger_lid_force.max())
                arr["yield"][i, j, k] = float(o.tcp_yield.max())
    return SweepResult(
        columns,
        scenarios,
        points,
        arr["lid"],
        arr["base"],
        arr["yaw"],
        arr["force"],
        arr["yield"],
        default,
    )


# --- the local measure --------------------------------------------------------------------------


@dataclass(eq=False)
class LocalResult:
    """S_tj = d theta(t) / d ln p_j [deg per unit ln p_j] per scenario and point."""

    columns: tuple[Column, ...]
    scenarios: tuple[str, ...]
    points: tuple[dict, ...]  # point 0 is the default; the others are the draws
    S: dict  # scenario -> list over points of (T, n_cols)

    def matrix(self, i: int, scenarios: Sequence[str]) -> np.ndarray:
        """The stacked matrix of point ``i`` over ``scenarios`` (rows: their frames)."""
        return np.vstack([self.S[s][i] for s in scenarios])

    def norms(self, i: int, scenarios: Sequence[str]) -> np.ndarray:
        return np.linalg.norm(self.matrix(i, scenarios), axis=0)

    def cosines(self, i: int, scenarios: Sequence[str]) -> np.ndarray:
        """Cosine between every pair of columns; NaN where a column is zero."""
        M = self.matrix(i, scenarios)
        n = np.linalg.norm(M, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (M.T @ M) / np.outer(n, n)

    def condition(
        self, i: int, scenarios: Sequence[str], columns: Sequence[str] | None = None
    ) -> float:
        """Largest over smallest singular value (inf if a combination has no effect at all)."""
        M = self.matrix(i, scenarios)
        if columns is not None:
            M = M[:, [j for j, c in enumerate(self.columns) if c.name in columns]]
        s = np.linalg.svd(M, compute_uv=False)
        return float(s[0] / s[-1]) if s[-1] > 0 else math.inf


def local_sensitivity(
    columns: Sequence[Column],
    scenarios: Sequence[str],
    simulate: Callable,
    points: Sequence[Mapping[str, float]],
    *,
    rel_step: float = REL_STEP,
    workers: int = 1,
) -> LocalResult:
    """Central differences in ln p at each point (spec section 1, measure 2).

    A point's value of a column is ``point[name]``, else the column's default; it is multiplied
    and divided by (1 + rel_step), so the step in ln p is h = ln(1 + rel_step) each way.
    """
    columns, scenarios = tuple(columns), tuple(scenarios)
    points = tuple(dict(p) for p in points)
    h = math.log1p(rel_step)
    tasks = []
    for p in points:
        for c in columns:
            x = p.get(c.name, c.default)
            for s in scenarios:
                tasks += [
                    (s, {**p, c.name: x * (1 + rel_step)}),
                    (s, {**p, c.name: x / (1 + rel_step)}),
                ]
    outs = iter(run_many(simulate, tasks, workers))
    cols = {s: [[None] * len(columns) for _ in points] for s in scenarios}
    for i in range(len(points)):
        for j in range(len(columns)):
            for s in scenarios:
                up, down = next(outs), next(outs)
                cols[s][i][j] = np.degrees(up.lid - down.lid) / (2 * h)
    S = {s: [np.column_stack(cols[s][i]) for i in range(len(points))] for s in scenarios}
    return LocalResult(columns, scenarios, points, S)


# --- the classification -------------------------------------------------------------------------


@dataclass
class Verdict:
    name: str
    group: str
    visibility: str  # "visible in demos", "off-demo only", "invisible"
    lid_dev_deg: dict  # scenario -> max over the sweep points
    base_dev_mm: dict
    confounded_with: tuple[str, ...]


def classify(sweep: SweepResult, local: LocalResult | None = None, rule: Rule = RULE) -> dict:
    """The identifiability table: visibility from the global sweep, confounding from the local."""
    out = {}
    demo = [s for s in rule.demo if s in sweep.scenarios]
    off = [s for s in rule.off_demo if s in sweep.scenarios]
    confounded: dict[str, list[str]] = {c.name: [] for c in sweep.columns}
    if local is not None:
        stack = [s for s in rule.demo if s in local.scenarios]
        cos = [np.abs(local.cosines(i, stack)) for i in range(len(local.points))]
        names = [c.name for c in local.columns]
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                at_default = bool(cos[0][a, b] >= rule.cosine)  # NaN compares False
                in_draws = sum(bool(c[a, b] >= rule.cosine) for c in cos[1:])
                if at_default and in_draws >= rule.min_draws:
                    confounded.setdefault(names[a], []).append(names[b])
                    confounded.setdefault(names[b], []).append(names[a])
    for i, c in enumerate(sweep.columns):
        lid = {s: float(sweep.lid_dev_deg[i, :, k].max()) for k, s in enumerate(sweep.scenarios)}
        base = {s: float(sweep.base_dev[i, :, k].max()) for k, s in enumerate(sweep.scenarios)}

        seen_demo = any(lid[s] >= rule.lid_deg or base[s] >= rule.base_m for s in demo)
        seen_off = any(lid[s] >= rule.lid_deg or base[s] >= rule.base_m for s in off)
        vis = "visible in demos" if seen_demo else "off-demo only" if seen_off else "invisible"
        out[c.name] = Verdict(
            c.name,
            c.group,
            vis,
            lid,
            {s: v * 1e3 for s, v in base.items()},
            tuple(confounded.get(c.name, ())),
        )
    return out


# --- draws, recovery, the plan ------------------------------------------------------------------


def snap_prior_draws(cfg: ts.SceneConfig, n: int, seed: int) -> tuple[dict, ...]:
    """``n`` draws of the snap prior (``ParamPrior(cfg, snap=True)``) as psi value dicts."""
    prior = ts.ParamPrior(cfg, snap=True)
    rng = np.random.default_rng(seed)
    return tuple(
        {name: float(getattr(p, name)) for name in PSI}
        for p in (prior.sample(rng) for _ in range(n))
    )


def sample_columns(
    columns: Sequence[Column],
    n: int,
    rng: np.random.Generator,
    accept: Callable[[dict], bool] | None = None,
) -> list[dict]:
    """``n`` value dicts, each column from its range (uniform in the column's unit coordinate)."""
    out = []
    while len(out) < n:
        v = {c.name: c.from_unit(float(rng.uniform())) for c in columns}
        if accept is None or accept(v):
            out.append(v)
    return out


@dataclass
class RecoveryRow:
    target: dict
    fitted: dict
    max_error_deg: float  # max over S1-S3 frames of |theta_fit - theta_target|
    success: bool
    random_best_deg: float  # after the random search, before the refine
    evaluations: int


def _max_error(lids_a, lids_b) -> float:
    pairs = zip(lids_a, lids_b, strict=True)
    return max(math.degrees(float(np.abs(a - b).max())) for a, b in pairs)


def recover(
    columns: Sequence[Column],
    scenarios: Sequence[str],
    simulate: Callable,
    targets: Sequence[dict],
    *,
    n_random: int = N_RANDOM,
    seed: int = RECOVERY_SEED,
    workers: int = 1,
    accept: Callable[[dict], bool] | None = None,
    tol_deg: float = RECOVERY_TOL_DEG,
) -> list[RecoveryRow]:
    """Fit ``columns`` back to each target's theta(t) on ``scenarios`` (spec section 1).

    Random search over ``n_random`` draws (shared by the targets), then a pattern search per
    target in the columns' unit coordinates (steps of 0.05 halved down to 1/512, at most 40
    iterations); success means every frame within ``tol_deg``.
    """
    columns, scenarios = tuple(columns), tuple(scenarios)

    def lids(value_dicts):
        tasks = [(s, v) for v in value_dicts for s in scenarios]
        outs = run_many(simulate, tasks, workers)
        n = len(scenarios)
        return [[o.lid for o in outs[i * n : (i + 1) * n]] for i in range(len(value_dicts))]

    observed = lids(list(targets))
    cands = sample_columns(columns, n_random, np.random.default_rng(seed), accept)
    cand_lids = lids(cands)
    state = []
    for obs in observed:
        errs = [_max_error(c, obs) for c in cand_lids]
        b = int(np.argmin(errs))
        state.append(
            {
                "u": [c.to_unit(cands[b][c.name]) for c in columns],
                "err": errs[b],
                "random": errs[b],
                "step": REFINE_STEP0,
                "evals": n_random,
            }
        )
    for _ in range(REFINE_ITERS):
        active = [i for i, st in enumerate(state) if st["step"] >= REFINE_STEP_MIN]
        if not active:
            break
        trials = []  # (target index, unit vector)
        for i in active:
            st = state[i]
            for j in range(len(columns)):
                for sign in (1.0, -1.0):
                    u = list(st["u"])
                    u[j] = min(max(u[j] + sign * st["step"], 0.0), 1.0)
                    if u != st["u"]:
                        trials.append((i, u))
        values = [
            {c.name: c.from_unit(x) for c, x in zip(columns, u, strict=True)} for _, u in trials
        ]
        ok = [accept is None or accept(v) for v in values]
        res = lids([v for v, k in zip(values, ok, strict=True) if k])
        it = iter(res)
        best: dict[int, tuple[float, list]] = {}
        for (i, u), k in zip(trials, ok, strict=True):
            state[i]["evals"] += 1
            if not k:
                continue
            e = _max_error(next(it), observed[i])
            if e < best.get(i, (math.inf, None))[0]:
                best[i] = (e, u)
        for i in active:
            e, u = best.get(i, (math.inf, None))
            if e < state[i]["err"]:
                state[i]["u"], state[i]["err"] = u, e
            else:
                state[i]["step"] /= 2.0
    return [
        RecoveryRow(
            target=dict(t),
            fitted={c.name: c.from_unit(x) for c, x in zip(columns, st["u"], strict=True)},
            max_error_deg=st["err"],
            success=st["err"] <= tol_deg,
            random_best_deg=st["random"],
            evaluations=st["evals"],
        )
        for t, st in zip(targets, state, strict=True)
    ]


@dataclass(frozen=True)
class PartAPlan:
    """Everything Part A runs, fixed before the first run."""

    columns: tuple[Column, ...]
    scenarios: tuple[str, ...]
    n_points: int
    rel_step: float
    draws: tuple[dict, ...]  # the 10 local points besides the default
    draw_seed: int
    snap_prior: bool  # the draws come from ParamPrior(snap=True)
    n_targets: int
    n_random: int
    recovery_seed: int


def default_plan(cfg: ts.SceneConfig) -> PartAPlan:
    return PartAPlan(
        columns=tuple(all_columns(cfg)),
        scenarios=("S1", "S2", "S3", "S4"),
        n_points=N_POINTS,
        rel_step=REL_STEP,
        draws=snap_prior_draws(cfg, N_DRAWS, DRAW_SEED),
        draw_seed=DRAW_SEED,
        snap_prior=True,
        n_targets=N_TARGETS,
        n_random=N_RANDOM,
        recovery_seed=RECOVERY_SEED,
    )


def recovery_targets(
    columns: Sequence[Column], n: int, seed: int, accept: Callable[[dict], bool] | None = None
) -> list[dict]:
    """The synthetic 'observed' psi: the default with ``columns`` drawn from their ranges."""
    return sample_columns(columns, n, np.random.default_rng(seed), accept)


def digest(*results) -> str:
    """sha256 over every array of sweep and local results (for the C3 two-run comparison)."""
    h = hashlib.sha256()
    for r in results:
        if isinstance(r, SweepResult):
            for a in (r.points, r.lid_dev_deg, r.base_dev, r.yaw_dev_deg, r.max_force, r.max_yield):
                h.update(np.ascontiguousarray(a).tobytes())
        elif isinstance(r, LocalResult):
            for s in r.scenarios:
                for m in r.S[s]:
                    h.update(np.ascontiguousarray(m).tobytes())
        else:
            raise TypeError(type(r))
    return h.hexdigest()
