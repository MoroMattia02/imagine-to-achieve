"""WP 2.2: chunk-0 probes and the null action (proposal Step 6.2, Proposition 7, Assumption M6).

Acceptance (data_free_roadmap.md, WP 2.2):
1. round trip: converting a~ with the repo function gives the original EEF path plus eps B c in
   W (<= 1e-6 m), with an unchanged rotation path and gripper;
2. the max displacement equals eps;
3. the null action converts to a constant EEF state;
4. eps -> 0 gives a~ -> a;
5. a probe pushing the TCP outside reach is reported infeasible;
6. Proposition 7 (small probes exist): for an action well inside the feasible set, a probe is
   admissible for every unit c once eps is small enough (a decreasing sequence of eps);
7. select_directions picks the largest- and smallest-effect directions of a fake effect
   function; an out-of-range action returns no probe and a reason code.
Plus: the displacement basis, the demo-range box, the other reason codes of propose_probes, and
the O8 default rule for s_W (candidate_s_w).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from twin.actions import (  # noqa: E402
    DEFAULT_CHECK,
    PRODUCTION_ADAPTER,
    ActionsToJoints,
    AdapterConfig,
    actions_to_eef_targets,
    identity_actions,
)
from twin.probes import (  # noqa: E402
    BRANCH_SWITCH,
    INVALID_ACTION,
    JOINT_LIMIT,
    JOINT_SPEED,
    OUTSIDE_DEMO_RANGE,
    ROLE_EFFECT,
    ROLE_NONE,
    UNREACHABLE,
    NoProbeReason,
    axis_directions,
    candidate_s_w,
    in_demo_range,
    make_probe,
    null_action,
    probe_displacement,
    probe_feasible,
    propose_probes,
    select_directions,
    smooth_basis,
)
from twin.repo_import import load_eef_pose_adapter  # noqa: E402
from twin.robot import UR5_DH, fk  # noqa: E402
from twin.transforms import geodesic_angle, make_T, rotvec_to_matrix, so3_log  # noqa: E402

Q_WORK = np.array([0.3, -1.2, 1.5, -1.9, -1.57, 0.4])
GRIPPER = 0.03
H = 32
POS_TOL = 1e-6  # acceptance 1, metres
T_WB_OFFSET = make_T(rotvec_to_matrix([0.0, 0.0, 0.7]), np.array([0.1, -0.4, 0.75]))

ADAPTERS = {
    "production": PRODUCTION_ADAPTER,
    "world": AdapterConfig(translation_frame="world"),
    "initial_body": AdapterConfig(translation_frame="initial_body"),
    "gain_and_sign": AdapterConfig(translation_gain=0.15, translation_sign=-1.0),
    "rotation_gain": AdapterConfig(rotation_gain=0.5),
}


def _state(T_WB=None, q=Q_WORK, gripper=GRIPPER):
    T = (np.eye(4) if T_WB is None else T_WB) @ fk(q)
    return np.r_[T[:3, 3], so3_log(T[:3, :3]), gripper]


def _smooth_actions(seed, n=H):
    """Small, smooth body-frame deltas with rotation (as in test_twin_action_to_joints.py)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 15.0
    trans = 0.004 * np.sin(2 * math.pi * 0.4 * t[:, None] + rng.uniform(0, 6, size=3))
    rotvec = 0.01 * np.sin(2 * math.pi * 0.3 * t[:, None] + rng.uniform(0, 6, size=3))
    dR = rotvec_to_matrix(rotvec)
    rot6d = np.concatenate([dR[:, :, 0], dR[:, :, 1]], axis=-1)
    return np.concatenate([trans, rot6d, np.full((n, 1), GRIPPER)], axis=-1)


def _constant_actions(n=H):
    """Pure translation, the same delta at every step (identity rotation)."""
    a = identity_actions(n, gripper=GRIPPER)
    a[:, 0:3] = [0.002, 0.001, -0.001]
    return a


def _unit(rng, n=9):
    v = rng.normal(size=n)
    return v / np.linalg.norm(v)


def _expected_delta(B, c, eps):
    """The definition of the displacement, written independently of the module."""
    D = B @ np.asarray(c).reshape(B.shape[1], 3)
    return eps * D / np.linalg.norm(D, axis=1).max()


def _repo_path64(state, actions, adapter=PRODUCTION_ADAPTER):
    """The repo conversion in float64 (H, 7): no float32 rounding, so the construction is exact."""
    repo = load_eef_pose_adapter()
    with torch.no_grad():
        out = repo.analytic_ur5_rot6d_delta_actions_to_eef_states(
            torch.as_tensor(np.asarray(state)[None], dtype=torch.float64),
            torch.as_tensor(np.asarray(actions)[None], dtype=torch.float64),
            translation_gain=adapter.translation_gain,
            rotation_gain=adapter.rotation_gain,
            translation_frame=adapter.translation_frame,
            translation_sign=adapter.translation_sign,
            rotation_mode=adapter.rotation_mode,
        )
    return out[0].numpy()


def _ramp_direction(u, n_basis=3):
    """Unit c: pattern j = 1 (the ramp) along the unit vector u of W."""
    c = np.zeros(3 * n_basis)
    c[0:3] = u
    return c


# --- the displacement basis -------------------------------------------------------------------


def test_smooth_basis_shape_peak_start_and_smoothness():
    B = smooth_basis(H, 3)
    assert B.shape == (H, 3)
    assert np.array_equal(np.abs(B).max(axis=0), np.ones(3))  # max displacement 1, exactly
    j = np.arange(1, 4)
    # row 0 is t = 1: the pattern starts from zero displacement and zero velocity at t = 0
    assert np.allclose(B[0], (1 - np.cos(j * math.pi / H)) / 2, atol=1e-15)
    rises = np.abs(np.diff(np.vstack([np.zeros(3), B]), axis=0))
    assert np.all(rises.max(axis=0) <= j * math.pi / (2 * H) + 1e-12)
    assert np.linalg.matrix_rank(B) == 3  # every unit c gives a non-zero displacement


def test_smooth_basis_scales_off_grid_peaks_to_one():
    B = smooth_basis(30, 5)  # j = 4: peak at t = 7.5, between grid points
    assert B.shape == (30, 5)
    assert np.allclose(np.abs(B).max(axis=0), 1.0, atol=1e-15)


@pytest.mark.parametrize("args", [(1, 3), (32, 0), (2.5, 3)])
def test_smooth_basis_rejects_bad_sizes(args):
    with pytest.raises(ValueError):
        smooth_basis(*args)


def test_axis_directions():
    D = axis_directions(3)
    assert D.shape == (18, 9)
    assert np.allclose(np.linalg.norm(D, axis=1), 1.0)
    assert len({row.tobytes() for row in D}) == 18
    assert np.array_equal(D[0::2], -D[1::2])  # + then - for each pattern and axis


def test_probe_displacement_definition_and_validation():
    rng = np.random.default_rng(0)
    B = smooth_basis()
    c = _unit(rng)
    assert np.allclose(probe_displacement(B, c, 0.02), _expected_delta(B, c, 0.02), atol=1e-15)
    with pytest.raises(ValueError, match="unit"):
        probe_displacement(B, 2 * c, 0.02)
    with pytest.raises(ValueError):
        probe_displacement(B, c[:6], 0.02)
    with pytest.raises(ValueError):
        probe_displacement(B, c, -0.01)
    with pytest.raises(ValueError):
        probe_displacement(B, c, float("nan"))


# --- acceptance 1: round trip through the repo conversion -------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("adapter_name", list(ADAPTERS))
def test_round_trip_repo_conversion_float64(adapter_name, seed):
    adapter = ADAPTERS[adapter_name]
    rng = np.random.default_rng(100 + seed)
    a, s0, B, c, eps = _smooth_actions(seed), _state(), smooth_basis(), _unit(rng), 0.02
    a_tilde = make_probe(a, s0, B, c, eps, adapter)
    path, path_tilde = _repo_path64(s0, a, adapter), _repo_path64(s0, a_tilde, adapter)
    delta = _expected_delta(B, c, eps)
    # Exact up to float64 rounding: much stricter than the 1e-6 m of the acceptance.
    assert np.abs(path_tilde[:, :3] - path[:, :3] - delta).max() < 1e-9
    assert np.array_equal(path_tilde[:, 3:], path[:, 3:])  # rotation path and gripper, bit for bit


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_round_trip_production_float32(seed):
    """The production path (float32, 15 -> 30 Hz) shows the displacement within 1e-6 m."""
    rng = np.random.default_rng(200 + seed)
    a, s0, B, c, eps = _smooth_actions(seed), _state(T_WB_OFFSET), smooth_basis(), _unit(rng), 0.02
    a_tilde = make_probe(a, s0, B, c, eps)
    e, e_tilde = actions_to_eef_targets(s0, a), actions_to_eef_targets(s0, a_tilde)
    delta = _expected_delta(B, c, eps)
    pos = e_tilde.policy_states[0, :, :3] - e.policy_states[0, :, :3]
    assert np.abs(pos - delta).max() <= POS_TOL
    assert np.array_equal(e_tilde.policy_states[0, :, 3:], e.policy_states[0, :, 3:])
    # 30 Hz: xyz is interpolated linearly between the 15 Hz states (delta = 0 at t = 0).
    src_t, ctrl_t = np.arange(H + 1) / 15.0, np.arange(1, 2 * H + 1) / 30.0
    full = np.vstack([np.zeros(3), delta])
    delta30 = np.stack([np.interp(ctrl_t, src_t, full[:, k]) for k in range(3)], axis=-1)
    pos30 = e_tilde.ctrl_states[0, :, :3] - e.ctrl_states[0, :, :3]
    assert np.abs(pos30 - delta30).max() <= POS_TOL
    assert np.array_equal(e_tilde.ctrl_states[0, :, 3:], e.ctrl_states[0, :, 3:])
    assert np.abs(e_tilde.next_state[0, :3] - e.next_state[0, :3] - delta[-1]).max() <= POS_TOL


def test_probe_changes_only_the_position_channels():
    rng = np.random.default_rng(1)
    a = _smooth_actions(4)
    a_tilde = make_probe(a, _state(), smooth_basis(), _unit(rng), 0.02)
    assert a_tilde.shape == a.shape
    assert np.array_equal(a_tilde[:, 3:], a[:, 3:])
    assert not np.array_equal(a_tilde[:, :3], a[:, :3])


# --- acceptance 2: the largest displacement is eps --------------------------------------------


def test_max_displacement_equals_eps():
    rng = np.random.default_rng(2)
    B, eps = smooth_basis(), 0.015
    directions = list(axis_directions()) + [_unit(rng) for _ in range(20)]
    for c in directions:
        peak = np.linalg.norm(probe_displacement(B, c, eps), axis=1).max()
        assert math.isclose(peak, eps, rel_tol=1e-12)
    a, s0 = _smooth_actions(5), _state()
    path = _repo_path64(s0, a)
    for c in directions[::5]:
        moved = _repo_path64(s0, make_probe(a, s0, B, c, eps))[:, :3] - path[:, :3]
        assert abs(np.linalg.norm(moved, axis=1).max() - eps) < 1e-9


# --- acceptance 3: the null action ------------------------------------------------------------


def test_null_action_converts_to_a_constant_state():
    s0 = _state()
    a0 = null_action(s0)
    assert a0.shape == (H, 10)
    assert np.array_equal(a0[:, 0:3], np.zeros((H, 3)))
    assert np.all(a0[:, 9] == np.float32(GRIPPER))  # the current gripper, not 0
    e = actions_to_eef_targets(s0, a0)
    s32 = s0.astype(np.float32).astype(np.float64)
    for states in (e.policy_states[0], e.ctrl_states[0], e.next_state):
        states = np.atleast_2d(states)
        assert np.array_equal(states[:, :3], np.broadcast_to(s32[:3], states[:, :3].shape))
        assert np.all(states[:, 6] == s32[6])
        # |r| = 3.13 rad here, close to pi, where float32 axis-angle is coarse: the 30 Hz slerp
        # and the start's round trip stay within 2e-5 rad (measured 6.3e-6).
        R = rotvec_to_matrix(states[:, 3:6])
        assert geodesic_angle(R, rotvec_to_matrix(s0[3:6])).max() < 2e-5
    # No rotation at all: rot6d(identity) decodes to I exactly, so every 15 Hz state carries
    # the repo's own float32 round trip of the start rotation, bit for bit.
    repo = load_eef_pose_adapter()
    with torch.no_grad():
        r32 = torch.as_tensor(s0[None, 3:6], dtype=torch.float32)
        round_trip = repo._rotation_matrix_to_axis_angle(repo._axis_angle_to_matrix(r32))
    expected = np.r_[s32[:3], round_trip[0].double().numpy(), s32[6]]
    assert np.array_equal(e.policy_states[0], np.broadcast_to(expected, (H, 7)))


def test_null_action_gripper_follows_the_state_or_the_argument():
    pose = _state()[:6]
    s8 = np.r_[pose, 0.25, -0.75]  # 8-D state: Ctrl-World reads mean(|g6|, |g7|) = 0.5 (exact)
    a0 = null_action(s8)
    assert np.all(a0[:, 9] == 0.5)
    e = actions_to_eef_targets(s8, a0)
    assert np.all(e.policy_states[0, :, 6] == 0.5)
    assert np.all(null_action(_state(), gripper_now=0.07)[:, 9] == 0.07)
    assert null_action(_state(), horizon=8).shape == (8, 10)


def test_null_action_keeps_the_joints_still():
    chunk = ActionsToJoints().step_chunk(_state(), null_action(_state()), Q_WORK)
    assert chunk.feasible
    assert np.abs(chunk.q - Q_WORK[None]).max() < 1e-4  # float32 round trip of the start state


def test_null_action_rejects_absolute_rotation_mode():
    with pytest.raises(ValueError, match="absolute"):
        null_action(_state(), adapter=AdapterConfig(rotation_mode="absolute"))


# --- acceptance 4: eps -> 0 -------------------------------------------------------------------


def test_eps_to_zero_gives_the_action():
    rng = np.random.default_rng(3)
    a, s0, B, c = _smooth_actions(6), _state(), smooth_basis(), _unit(rng)
    assert np.array_equal(make_probe(a, s0, B, c, 0.0), a)
    gaps = [np.abs(make_probe(a, s0, B, c, eps) - a).max() for eps in (1e-2, 1e-4, 1e-6)]
    ratios = np.array(gaps) / np.array([1e-2, 1e-4, 1e-6])
    assert np.allclose(ratios, ratios[0], rtol=1e-6)  # the change is linear in eps
    assert gaps[-1] < 1e-6


def test_make_probe_validation():
    a, s0, B = _smooth_actions(0), _state(), smooth_basis()
    c = axis_directions()[0]
    with pytest.raises(ValueError, match="unit"):
        make_probe(a, s0, B, 0.5 * c, 0.01)
    with pytest.raises(ValueError):
        make_probe(a, s0, smooth_basis(16), c, 0.01)  # B rows != H
    with pytest.raises(ValueError):
        make_probe(a[:, :9], s0, B, c, 0.01)
    with pytest.raises(ValueError):
        make_probe(a, s0[:6], B, c, 0.01)
    with pytest.raises(ValueError, match="rotation_mode"):
        make_probe(a, s0, B, c, 0.01, AdapterConfig(rotation_mode="world"))
    with pytest.raises(ValueError, match="translation_frame"):
        make_probe(a, s0, B, c, 0.01, AdapterConfig(translation_frame="none"))


# --- acceptance 5: feasibility ----------------------------------------------------------------


def _radial_ramp(s0):
    shoulder = np.array([0.0, 0.0, UR5_DH[0][1]])  # the base frame is W here (T_WB = I)
    u = s0[:3] - shoulder
    return _ramp_direction(u / np.linalg.norm(u))


def test_probe_out_of_reach_is_infeasible():
    a, s0, a2j, B = _smooth_actions(0), _state(), ActionsToJoints(), smooth_basis()
    c = _radial_ramp(s0)  # TCP at 0.64 m from the shoulder; +0.6 m is beyond the UR5's reach
    ok, reasons = probe_feasible(make_probe(a, s0, B, c, 0.6), s0, a2j, Q_WORK)
    assert not ok and UNREACHABLE in reasons
    ok, reasons = probe_feasible(make_probe(a, s0, B, c, 0.01), s0, a2j, Q_WORK)
    assert ok and reasons == []


def test_probe_feasible_agrees_with_the_joint_chunk_flags():
    a, s0, a2j, B = _smooth_actions(1), _state(), ActionsToJoints(), smooth_basis()
    known = {UNREACHABLE, JOINT_LIMIT, JOINT_SPEED, BRANCH_SWITCH}
    seen_infeasible = False
    for c, eps in [(_radial_ramp(s0), 0.6), (_radial_ramp(s0), 0.3), (axis_directions()[4], 0.4)]:
        a_tilde = make_probe(a, s0, B, c, eps)
        ok, reasons = probe_feasible(a_tilde, s0, a2j, Q_WORK)
        assert ok == a2j.step_chunk(s0, a_tilde, Q_WORK).feasible
        assert ok == (reasons == []) and set(reasons) <= known
        seen_infeasible |= not ok
    assert seen_infeasible


class _FlaggedA2J:
    """Stand-in for ActionsToJoints whose IK result has exactly one flag raised at frame 5."""

    check_config = DEFAULT_CHECK

    def __init__(self, flag):
        self.flag = flag

    def step_chunk(self, state, actions, q):
        n = 2 * H
        ik = SimpleNamespace(
            converged=np.ones(n, dtype=bool),
            at_limit=np.zeros((n, 6), dtype=bool),
            speed_violation=np.zeros(n, dtype=bool),
            branch_switch=np.zeros(n, dtype=bool),
        )
        getattr(ik, self.flag)[5] = self.flag != "converged"  # converged: one frame fails
        return SimpleNamespace(ik=ik, eef=None)


@pytest.mark.parametrize(
    "flag, reason",
    [
        ("converged", UNREACHABLE),
        ("at_limit", JOINT_LIMIT),
        ("speed_violation", JOINT_SPEED),
        ("branch_switch", BRANCH_SWITCH),
    ],
)
def test_probe_feasible_maps_each_ik_flag_to_its_reason(flag, reason):
    ok, reasons = probe_feasible(_smooth_actions(0), _state(), _FlaggedA2J(flag), Q_WORK)
    assert not ok and reasons == [reason]


def test_probe_feasible_reports_invalid_actions():
    a = identity_actions(H, gripper=GRIPPER)
    a[0, 3:9] = 0.0  # degenerate rot6d: a hard error
    ok, reasons = probe_feasible(a, _state(), ActionsToJoints(), Q_WORK)
    assert not ok and len(reasons) == 1 and reasons[0].startswith(INVALID_ACTION)


def test_probe_feasible_table_collision_needs_the_scene():
    with pytest.raises(NotImplementedError, match="WP 2.3"):
        probe_feasible(_smooth_actions(0), _state(), ActionsToJoints(), Q_WORK, scene=object())


# --- the demo range ---------------------------------------------------------------------------


def test_in_demo_range_action_box():
    a = _smooth_actions(2)
    stats = {"q01": a.min(axis=0), "q99": a.max(axis=0)}
    assert in_demo_range(a, stats)  # on the boundary of a closed box: inside
    outside = a.copy()
    outside[7, 1] = stats["q99"][1] + 1e-6
    assert not in_demo_range(outside, stats)
    below = a.copy()
    below[0, 9] = stats["q01"][9] - 1e-6
    assert not in_demo_range(below, stats)


def test_in_demo_range_ctrl_world_state_box():
    a, s0 = _smooth_actions(2), _state()
    ctrl = actions_to_eef_targets(s0, a).ctrl_states
    stats = {"state_01": ctrl[0].min(axis=0), "state_99": ctrl[0].max(axis=0)}
    assert in_demo_range(a, stats, ctrl_states=ctrl)
    shifted = ctrl.copy()
    shifted[0, ctrl[0, :, 2].argmax(), 2] += 1e-3  # the highest point, 1 mm higher
    assert not in_demo_range(a, stats, ctrl_states=shifted)
    both = {**stats, "q01": a.min(axis=0), "q99": a.max(axis=0)}
    assert in_demo_range(a, both, ctrl_states=ctrl)


def test_in_demo_range_validation():
    a = _smooth_actions(2)
    with pytest.raises(ValueError):
        in_demo_range(a, {})
    with pytest.raises(ValueError):
        in_demo_range(a, {"q01": a.min(axis=0)})  # half a pair
    with pytest.raises(ValueError):
        in_demo_range(a, {"q01": a.min(axis=0)[:7], "q99": a.max(axis=0)[:7]})
    with pytest.raises(ValueError):
        in_demo_range(a, {"q01": a.max(axis=0) + 1, "q99": a.min(axis=0)})  # lo > hi
    with pytest.raises(ValueError, match="ctrl_states"):
        in_demo_range(a, {"state_01": np.zeros(7), "state_99": np.ones(7)})


# --- acceptance 6: Proposition 7, small probes exist ------------------------------------------


def test_small_probes_exist_proposition_7():
    rng = np.random.default_rng(7)
    a, s0, a2j, B = _smooth_actions(3), _state(), ActionsToJoints(), smooth_basis()
    # a well inside A_demo: the box of its own channels, widened by 2 mm (position) and 0.01.
    margin = np.r_[np.full(3, 0.002), np.full(7, 0.01)]
    stats = {"q01": a.min(axis=0) - margin, "q99": a.max(axis=0) + margin}
    assert probe_feasible(a, s0, a2j, Q_WORK)[0] and in_demo_range(a, stats)
    directions = np.vstack([axis_directions(), [_unit(rng) for _ in range(12)]])

    def admissible(a_tilde):
        return in_demo_range(a_tilde, stats) and probe_feasible(a_tilde, s0, a2j, Q_WORK)[0]

    eps_seq = [0.32, 0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025]
    all_ok = [all(admissible(make_probe(a, s0, B, c, eps)) for c in directions) for eps in eps_seq]
    assert not all_ok[0]  # large probes leave the set, so the property is not trivial
    first = all_ok.index(True)  # eps_0 within the sequence ...
    assert first < len(eps_seq) - 1 and all(all_ok[first:])  # ... and every smaller eps works


# --- acceptance 7: direction selection and reason codes ---------------------------------------


def test_select_directions_scalar_fake_effect():
    rng = np.random.default_rng(8)
    candidates = np.vstack([_unit(rng) for _ in range(12)])
    w = rng.normal(size=9)
    c_effect, c_none = select_directions(_smooth_actions(0), lambda a, c: float(c @ w), candidates)
    magnitude = np.abs(candidates @ w)
    assert np.array_equal(c_effect, candidates[magnitude.argmax()])
    assert np.array_equal(c_none, candidates[magnitude.argmin()])


def test_select_directions_follows_definition_1_over_twin_samples():
    candidates = axis_directions()[:4]
    tau = {0: [0.9, -0.9], 1: [0.5, 0.4], 2: [0.05, -0.02], 3: [0.3, 0.01]}

    def fake(a, c):
        (i,) = np.flatnonzero((candidates == c).all(axis=1))
        return np.array(tau[i])

    c_effect, c_none = select_directions(_smooth_actions(0), fake, candidates)
    # 0 has the largest |tau| but the samples disagree in sign: not decisive. 1 is (min 0.4).
    assert np.array_equal(c_effect, candidates[1])
    assert np.array_equal(c_none, candidates[2])  # smallest max |tau| (0.05)


def test_select_directions_distinct_directions_on_ties_and_validation():
    candidates = axis_directions()[:3]
    c_effect, c_none = select_directions(_smooth_actions(0), lambda a, c: 0.0, candidates)
    assert np.array_equal(c_effect, candidates[0]) and np.array_equal(c_none, candidates[1])
    with pytest.raises(ValueError):
        select_directions(_smooth_actions(0), lambda a, c: 0.0, candidates[:1])
    with pytest.raises(ValueError):
        select_directions(_smooth_actions(0), lambda a, c: float("nan"), candidates)


def _counting_effect(weights):
    """A fake twin: tau_S = weights . (sum of the position changes); counts its calls."""
    calls = []

    def effect(a, a_tilde):
        calls.append(a_tilde)
        return float(weights @ (a_tilde - a)[:, :3].sum(axis=0))

    return effect, calls


def test_out_of_range_action_returns_no_probe_and_a_reason():
    a = _constant_actions()
    stats = {"q01": a.min(axis=0) - 1.0, "q99": a.max(axis=0) + 1.0}
    stats["q99"][0] = a[0, 0] - 1e-4  # every step's x delta is above the demo range
    effect, calls = _counting_effect(np.ones(3))
    plan = propose_probes(
        a, _state(), Q_WORK, ActionsToJoints(), eps_m=0.01, twin_probe_effect=effect, stats=stats
    )
    assert not plan.probed and plan.probes == ()
    assert plan.reason is NoProbeReason.ACTION_OUTSIDE_DEMO_RANGE
    assert plan.demo_range_checked and calls == []


def test_propose_probes_picks_the_twin_directions():
    a, s0, a2j, B = _smooth_actions(9), _state(), ActionsToJoints(), smooth_basis()
    weights = np.array([1.0, -2.0, 0.5])
    effect, calls = _counting_effect(weights)
    plan = propose_probes(a, s0, Q_WORK, a2j, eps_m=0.01, twin_probe_effect=effect)
    assert plan.reason is None and plan.probed and plan.rejected == ()
    assert not plan.demo_range_checked and plan.n_candidates == 18 and len(calls) == 18
    candidates = axis_directions()
    tau = np.array([effect(a, make_probe(a, s0, B, c, 0.01)) for c in candidates])
    by_role = {p.role: p for p in plan.probes}
    assert set(by_role) == {ROLE_EFFECT, ROLE_NONE}
    assert np.array_equal(by_role[ROLE_EFFECT].c, candidates[np.abs(tau).argmax()])
    assert np.array_equal(by_role[ROLE_NONE].c, candidates[np.abs(tau).argmin()])
    for p in plan.probes:
        assert np.array_equal(p.actions, make_probe(a, s0, B, p.c, 0.01))
        assert probe_feasible(p.actions, s0, a2j, Q_WORK) == (True, [])
        assert np.array_equal(p.twin_effect, np.atleast_1d(effect(a, p.actions)))


def test_propose_probes_reason_codes_for_the_action_itself():
    s0, a2j = _state(), ActionsToJoints()
    effect, calls = _counting_effect(np.ones(3))
    invalid = identity_actions(H, gripper=GRIPPER)
    invalid[0, 3:9] = 0.0
    unreachable = identity_actions(H, gripper=GRIPPER)
    unreachable[:, 0] = 0.05  # 1.6 m in one chunk
    for a, reason in [
        (invalid, NoProbeReason.ACTION_INVALID),
        (unreachable, NoProbeReason.ACTION_INFEASIBLE),
    ]:
        plan = propose_probes(a, s0, Q_WORK, a2j, eps_m=0.01, twin_probe_effect=effect)
        assert plan.reason is reason and not plan.probed
    assert calls == []


def test_propose_probes_action_on_the_boundary_gets_no_probe():
    """a inside A_demo but within eps of its boundary in every direction: no admissible probe."""
    a = _constant_actions()
    stats = {"q01": a.min(axis=0) - 1e-9, "q99": a.max(axis=0) + 1e-9}
    effect, calls = _counting_effect(np.ones(3))
    plan = propose_probes(
        a, _state(), Q_WORK, ActionsToJoints(), eps_m=0.01, twin_probe_effect=effect, stats=stats
    )
    assert plan.reason is NoProbeReason.NO_ADMISSIBLE_PROBE and not plan.probed
    assert len(plan.rejected) == 18 and calls == []
    assert all(OUTSIDE_DEMO_RANGE in reasons for _, reasons in plan.rejected)


def test_propose_probes_single_admissible_direction():
    a, s0 = _constant_actions(), _state()
    u = rotvec_to_matrix(s0[3:6])[:, 0]  # EEF x axis in W: the ramp raises the x delta only
    candidates = np.vstack([_ramp_direction(u), _ramp_direction(-u)])
    stats = {"q01": a.min(axis=0) - 1e-9, "q99": a.max(axis=0) + 1.0}
    effect, _ = _counting_effect(np.ones(3))
    plan = propose_probes(
        a,
        s0,
        Q_WORK,
        ActionsToJoints(),
        eps_m=0.01,
        twin_probe_effect=effect,
        candidates=candidates,
        stats=stats,
    )
    assert plan.reason is None and len(plan.probes) == 1
    assert plan.probes[0].role == ROLE_EFFECT and np.array_equal(plan.probes[0].c, candidates[0])
    assert plan.rejected == ((1, (OUTSIDE_DEMO_RANGE,)),)


# --- O8: one s_W per candidate ----------------------------------------------------------------


def test_candidate_s_w_default_rule():
    assert candidate_s_w([1.0, 3.0], [ROLE_EFFECT, ROLE_NONE]) == 1.0  # the effect direction
    assert candidate_s_w([1.0, 3.0]) == 3.0  # not labelled: the max
    assert candidate_s_w([2.0, 0.5], [ROLE_NONE, ROLE_NONE]) == 2.0  # no effect role: the max
    assert candidate_s_w([math.inf, 0.5], [ROLE_EFFECT, ROLE_NONE]) == math.inf  # sigma_W = 0
    for bad in [([], None), ([1.0, 2.0], [ROLE_EFFECT]), ([-1.0], None), ([1.0], ["other"])]:
        with pytest.raises(ValueError):
            candidate_s_w(*bad)
