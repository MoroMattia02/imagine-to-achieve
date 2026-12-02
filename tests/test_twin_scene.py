"""WP 2.3: the laptop scene (milestone T3), ``docs/thesis/wp23_scene_spec.md``.

Acceptance criteria A1-A10 of spec section 7, fixed before the first run (2 Dec), with your
additions of 2 Dec: A6's "moves" half starts at theta_hold,min = 15 deg (where the hold
requirement binds) and its "holds" half adds the same 5 s check at 15 deg; the scripted path's
first finger-lid contact lies within 5 mm of the lid's top edge, with no lid motion before it.
Default psi unless stated; prior draws are post-rejection draws with a fixed seed. A failed
criterion is reported, never tuned away (progress.md). Report-only numbers are printed (run with
``-s`` to see them). A7 needs the lab dataset and is skipped without it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from twin import gripper as tg  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.robot import fk  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
MM = 1e-3
DEG = math.pi / 180.0


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


@pytest.fixture(scope="module")
def geometry(cfg):
    return ts.LaptopGeometry.from_config(cfg)


@pytest.fixture(scope="module")
def close(cfg):
    return ts.scripted_close(cfg)


def _run_close(cfg, close, params=None, numerical=None):
    scene = ts.LaptopScene(cfg, params=params, numerical=numerical)
    scene.reset(close.reset_state)
    return scene, scene.step_chunk(close.q, close.gripper)


@pytest.fixture(scope="module")
def settled(cfg, close):
    """The episode start: the reset state after the settle (spec section 3)."""
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    return scene.get_state()


@pytest.fixture(scope="module")
def default_close(cfg, close):
    return _run_close(cfg, close)


def _prior_draws(cfg, n, seed):
    prior = ts.ParamPrior(cfg)
    rng = np.random.default_rng(seed)
    return prior, [prior.sample(rng) for _ in range(n)]


# --- configuration with provenance (spec section 1) -------------------------------------------


def _leaves(node, path=()):
    if isinstance(node, dict) and "value" in node:
        yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, (*path, k))


def test_every_config_number_has_value_unit_source_and_item(cfg):
    raw = json.loads(ts.DEFAULT_CONFIG_PATH.read_text())
    leaves = list(_leaves({k: v for k, v in raw.items() if k not in ("sources", "doc")}))
    assert len(leaves) > 50
    for path, leaf in leaves:
        assert {"value", "unit", "source", "item"} <= set(leaf), path
        for part in leaf["source"].split("+"):
            assert part.strip() in ts.ALLOWED_SOURCES, (path, leaf["source"])
    assert set(raw["sources"]) == set(ts.ALLOWED_SOURCES)


def test_config_units_are_converted(cfg):
    assert cfg.value("laptop.lid_angle0") == pytest.approx(45.0 * DEG)
    assert cfg.value("gripper.closed_position") == pytest.approx(229 / 255)
    assert cfg.value("laptop.width") == 0.3405
    with pytest.raises(KeyError):
        cfg.value("laptop.no_such_value")


def _modified(cfg, **changes):
    raw = copy.deepcopy(cfg.raw)
    for key, value in changes.items():
        group, name = key.split("__")
        raw[group][name]["value"] = value
    return ts.SceneConfig(raw)


def test_placement_fraction_comes_from_the_config(cfg, geometry):
    f = math.cos(45.0 * DEG) + 0.033 / 0.222
    assert ts.placement_fraction(geometry) == pytest.approx(f, abs=1e-12)  # 0.8558
    other = ts.LaptopGeometry.from_config(
        _modified(
            cfg, laptop__lid_angle0=50.0, laptop__lid_depth=0.2, placement__horizontal_shift=0.02
        )
    )
    assert ts.placement_fraction(other) == pytest.approx(math.cos(50 * DEG) + 0.02 / 0.2)


def test_scene_xml_numbers_follow_the_config(cfg):
    base = ts.LaptopScene(cfg).mjcf_xml()
    for key, value in {
        "laptop__width": 0.33,
        "laptop__lid_depth": 0.21,
        "laptop__battery_radius": 0.011,
        "laptop__base_tilt": 3.0,
        "table__half_size": [0.6, 0.5, 0.02],
        "physics__mu_finger_lid": 0.4,
        "numerical__arm_kp": 4000.0,
    }.items():
        assert ts.LaptopScene(_modified(cfg, **{key: value})).mjcf_xml() != base, key


def test_scene_compiles_with_the_expected_structure(cfg):
    scene = ts.LaptopScene(cfg)
    m = scene.model
    import mujoco

    assert m.opt.timestep == pytest.approx(1.0 / 480.0)
    assert m.opt.noslip_iterations == 10
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    # the gripper is one rigid body without joints or equality constraints
    g = m.body("gripper")
    assert g.jntnum[0] == 0 and m.neq == 0
    assert m.body(int(g.parentid[0])).name == "wrist_3_link"
    # arm geoms are visual only; the arm bodies are gravity-compensated
    for name in (
        "shoulder_link",
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
    ):
        b = m.body(name)
        assert m.body_gravcomp[b.id] == 1.0
        for gid in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            assert m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0
    lid = m.joint("lid_hinge")
    assert lid.range[0] == 0.0 and lid.range[1] == pytest.approx(math.pi)
    assert m.nu == 12  # six position servos, six velocity servos (feed-forward)


def test_parallel_gripper_mode_points_to_o27(cfg):
    raw = copy.deepcopy(cfg.raw)
    raw["gripper"]["mode"]["value"] = "parallel"
    with pytest.raises(NotImplementedError, match="O27"):
        ts.LaptopScene(ts.SceneConfig(raw))


# --- hold condition and prior (spec section 4) ------------------------------------------------


def test_hold_requirement_is_the_largest_gravity_torque_over_the_working_range(geometry):
    m, lc, beta = 0.5, 0.5 * 0.222, 2.0 * DEG
    expect = m * 9.81 * lc * max(abs(math.cos(t * DEG - beta)) for t in np.linspace(15, 45, 3001))
    assert ts.hold_requirement(geometry, 0.5, 0.5) == pytest.approx(expect, rel=1e-6)  # 0.5305
    # with the tilt inside the range the lid is horizontal there: cos = 1
    flat = dataclasses.replace(geometry, theta_hold_min=1.0 * DEG)
    assert ts.hold_requirement(flat, 0.5, 0.5) == pytest.approx(m * 9.81 * lc)


def test_default_psi_holds_with_factor_1_5(cfg, geometry):
    params = ts.PhysicsParams.from_config(cfg, geometry)
    req = ts.hold_requirement(geometry, params.lid_mass, params.lid_com_fraction)
    assert params.hinge_frictionloss == pytest.approx(1.5 * req)
    assert ts.hold_ok(geometry, params)
    assert not ts.hold_ok(geometry, dataclasses.replace(params, hinge_frictionloss=0.99 * req))


def test_prior_draws_are_reproducible_in_range_and_hold(cfg, geometry):
    prior, draws = _prior_draws(cfg, 50, seed=3)
    _, again = _prior_draws(cfg, 50, seed=3)
    assert draws == again
    for p in draws:
        assert ts.hold_ok(geometry, p)
        req = ts.hold_requirement(geometry, p.lid_mass, p.lid_com_fraction)
        assert 1.0 - 1e-12 <= p.hinge_frictionloss / req <= 5.0
        assert 0.01 <= p.hinge_damping <= 1.0 and 0.35 <= p.lid_mass <= 0.65
        assert 0.4 <= p.lid_com_fraction <= 0.6 and 1.5 <= p.base_mass <= 3.0
        assert 0.2 <= p.mu_finger_lid <= 1.0 and 0.3 <= p.mu_base_table <= 0.9
    assert prior.n_drawn == 50 and prior.rejection_rate == 0.0  # factor >= 1 by construction


def test_prior_rejects_draws_that_fail_the_hold_test(cfg, geometry):
    raw = copy.deepcopy(cfg.raw)
    raw["prior"]["hinge_frictionloss_factor"]["value"] = [0.5, 2.0]
    prior = ts.ParamPrior(ts.SceneConfig(raw))
    rng = np.random.default_rng(0)
    draws = [prior.sample(rng) for _ in range(40)]
    assert all(ts.hold_ok(geometry, p) for p in draws)
    assert prior.n_rejected > 0 and prior.rejection_rate == prior.n_rejected / prior.n_drawn


# --- A8: gripper bake -------------------------------------------------------------------------


def test_baked_gripper_asset_is_the_generator_output():
    assert tg.BAKED_ASSET_PATH.read_text(encoding="utf-8") == tg.baked_gripper_xml(
        tg.bake_closed_gripper()
    )


def test_a8_baked_poses_equal_menagerie_at_rest():
    """A8: every baked geom pose equals Menagerie's at rest (closed position) to <= 0.1 mm."""
    rest = tg.menagerie_rest_geoms(tg.closed_ctrl())
    baked = tg.read_baked_geoms(tg.BAKED_ASSET_PATH)
    assert set(baked) <= set(rest) and len(baked) >= 12
    worst = 0.0
    for name, (pos, quat) in baked.items():
        p_ref, q_ref = rest[name]
        worst = max(worst, float(np.linalg.norm(pos - p_ref)))
        assert abs(abs(float(np.dot(quat, q_ref))) - 1.0) < 1e-8, name
    print(f"\nA8: largest baked-vs-Menagerie geom offset {worst / MM:.2e} mm")
    assert worst <= 0.1 * MM


def test_a8_lowest_fingertip_is_at_the_tcp_plus_tip_offset(cfg, close):
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    tip_offset = cfg.value("gripper.tip_offset")
    T = scene.tcp_pose()
    lowest = scene.lowest_gripper_point_along_tool()  # centroid of the lowest collision corners
    err = abs(float((lowest - T[:3, 3]) @ T[:3, 2]) - tip_offset)  # along the tool axis
    lateral = float(np.linalg.norm(np.cross(lowest - T[:3, 3], T[:3, 2])))
    print(
        f"\nA8: lowest fingertip vs TCP + tip offset along the tool axis: {err / MM:.2e} mm "
        f"(off the axis {lateral / MM:.2e} mm); "
        f"mount offset {scene.gripper_mount_offset / MM:.2f} mm"
    )
    assert err <= 0.1 * MM
    assert lateral <= 0.1 * MM


# --- the scripted close and A1 --------------------------------------------------------------


def test_scripted_path_is_one_line_through_the_top_edge_and_the_closed_lid_point(
    cfg, close, geometry
):
    p = np.vstack([close.start, close.tcp])
    assert p[0, 2] == pytest.approx(cfg.value("scripted_close.start_height"), abs=1e-9)
    np.testing.assert_allclose(fk(close.reset_state.q)[:3, 3], close.start, atol=1e-9)
    assert p[-1, 2] == pytest.approx(cfg.value("scripted_close.end_height"), abs=1e-9)
    d = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    off = (p - p[0]) - np.outer((p - p[0]) @ d, d)
    assert np.abs(off).max() < 1e-9  # straight
    to_edge = close.top_edge - p[0]
    assert np.linalg.norm(to_edge - (to_edge @ d) * d) < 1e-9  # through the top edge
    # the closed-lid point lies at f * L from the hinge along the forward axis
    u = np.array([math.cos(geometry.forward_yaw), math.sin(geometry.forward_yaw)])
    along = (p[-1, :2] - close.reset_state.laptop_xy) @ u
    assert along == pytest.approx(
        ts.placement_fraction(geometry) * geometry.lid_depth * math.cos(geometry.base_tilt),
        abs=1e-9,
    )
    print(f"\nscripted path: {math.degrees(close.angle_from_vertical):.2f} deg from vertical")


def test_fingers_close_along_the_hinge_line(cfg, close):
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    axis = scene.finger_axis()
    hinge = scene.hinge_axis()
    angle = math.degrees(
        math.acos(
            min(
                1.0,
                abs(float(axis[:2] @ hinge[:2]))
                / np.linalg.norm(axis[:2])
                / np.linalg.norm(hinge[:2]),
            )
        )
    )
    assert angle < 1.0


def test_reset_places_the_laptop_and_settles(cfg, close, geometry):
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    s = scene.get_state()
    assert np.linalg.norm(s.laptop_xy - close.reset_state.laptop_xy) < 1 * MM
    assert abs(s.laptop_yaw - close.reset_state.laptop_yaw) < 0.1 * DEG
    # the 1 mm drop of the reset turns the lid a little on landing (the settled state is the start)
    print(f"\nreset: lid angle after the settle {math.degrees(s.lid_angle):.4f} deg (theta0 45)")
    assert abs(s.lid_angle - geometry.lid_angle0) < 0.5 * DEG
    assert abs(scene.base_tilt() - geometry.base_tilt) < 0.2 * DEG
    np.testing.assert_allclose(s.q, close.reset_state.q, atol=1e-9)


def test_a1_scripted_close(cfg, default_close, close, settled):
    """A1: final lid angle <= 2 deg; base <= 5 mm and <= 2 deg; penetration <= 2 mm; causality.

    Added (2 Dec): the first finger-lid contact within 5 mm of the lid's top edge. Report only:
    how far the contact point slides along the lid (noslip must not glue the fingers).
    """
    scene, r = default_close
    start = settled  # the episode start (after the reset's settle)
    final = r.states[-1]
    contact = np.flatnonzero(r.contact_finger_lid)
    assert contact.size > 0, "the fingers never touch the lid"
    first = int(contact[0])
    before = r.lid_angle[:first]
    base_move = np.linalg.norm(r.base_pose[:, :2] - start.laptop_xy, axis=1).max()
    base_turn = np.abs(np.angle(np.exp(1j * (r.base_pose[:, 2] - start.laptop_yaw)))).max()
    s = r.contact_s[np.isfinite(r.contact_s)]
    print(
        f"\nA1: final lid angle {math.degrees(final.lid_angle):.3f} deg; "
        f"base max {base_move / MM:.3f} mm, "
        f"{math.degrees(base_turn):.4f} deg; "
        f"max penetration {r.max_penetration.max() / MM:.3f} mm; first contact frame {first}, "
        f"{r.first_contact_to_top_edge / MM:.2f} mm from the top edge; "
        f"lid motion before it {math.degrees(np.abs(before - start.lid_angle).max(initial=0)):.2e} "
        "deg; "
        f"contact slides along the lid from {s[0] / MM:.1f} to {s[-1] / MM:.1f} mm from the hinge "
        f"({(s[0] - s[-1]) / MM:.1f} mm)"
    )
    assert math.degrees(final.lid_angle) <= 2.0
    assert base_move <= 5 * MM and math.degrees(base_turn) <= 2.0
    assert r.max_penetration.max() <= 2 * MM
    assert math.degrees(np.abs(before - start.lid_angle).max(initial=0.0)) <= 0.1
    assert r.first_contact_to_top_edge <= 5 * MM
    assert not r.lid_base_contact.any()  # closed is the joint limit: lid and base never touch


# --- A2, A6: null action and the hold test ----------------------------------------------------


def _null_motion(scene, state, seconds):
    scene.reset(state)
    x0 = scene.point_positions()
    n = int(round(seconds * 30))
    r = scene.step_chunk(np.tile(state.q, (n, 1)), np.full(n, state.gripper))
    return float(np.linalg.norm(scene.point_positions() - x0, axis=1).max()), r


def test_a2_null_action_leaves_every_body_still(cfg, close):
    """A2: from the reset state (arm above the lid, not touching), 5 s: every body <= 1e-6 m."""
    _, draws = _prior_draws(cfg, 20, seed=2)
    worst = []
    for params in [None, *draws]:
        moved, r = _null_motion(ts.LaptopScene(cfg, params=params), close.reset_state, 5.0)
        assert not r.contact_finger_lid.any()
        worst.append(moved)
    print(f"\nA2: largest motion in 5 s over default + 20 draws: {max(worst):.3e} m")
    assert max(worst) <= 1e-6


def test_a6_hold_test_agrees_with_simulation(cfg, geometry, close):
    """A6: >= 1.2 x the requirement passes A2 and holds 5 s at 15 deg; <= 0.8 x moves > 1 deg.

    The "moves" half starts at theta_hold_min = 15 deg (2 s), where the requirement binds.
    """
    _, draws = _prior_draws(cfg, 5, seed=6)
    at_min = dataclasses.replace(close.reset_state, lid_angle=geometry.theta_hold_min)
    report = []
    for p in draws:
        req = ts.hold_requirement(geometry, p.lid_mass, p.lid_com_fraction)
        for k in (1.2, 3.0):
            params = dataclasses.replace(p, hinge_frictionloss=k * req)
            a2, _ = _null_motion(ts.LaptopScene(cfg, params=params), close.reset_state, 5.0)
            low, _ = _null_motion(ts.LaptopScene(cfg, params=params), at_min, 5.0)
            report.append((k, a2, low))
            assert a2 <= 1e-6 and low <= 1e-6, (k, a2, low)
        for k in (0.5, 0.8):
            params = dataclasses.replace(p, hinge_frictionloss=k * req)
            scene = ts.LaptopScene(cfg, params=params)
            _, r = _null_motion(scene, at_min, 2.0)
            moved = math.degrees(abs(r.lid_angle[-1] - geometry.theta_hold_min))
            report.append((k, moved))
            assert moved > 1.0, (k, moved)
    print("\nA6:", [tuple(round(x, 9) for x in row) for row in report])


# --- A3: determinism ----------------------------------------------------------------------------


def _digest(r) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(r.qpos).tobytes())
    h.update(np.ascontiguousarray(r.qvel).tobytes())
    return h.hexdigest()


_FRESH = """
import sys, hashlib, numpy as np
sys.path.insert(0, {src!r})
from twin import scene as ts
cfg = ts.load_scene_config(); close = ts.scripted_close(cfg)
s = ts.LaptopScene(cfg); s.reset(close.reset_state); r = s.step_chunk(close.q, close.gripper)
h = hashlib.sha256()
h.update(np.ascontiguousarray(r.qpos).tobytes())
h.update(np.ascontiguousarray(r.qvel).tobytes())
print(h.hexdigest())
"""


def test_a3_determinism_in_process_and_in_a_fresh_process(cfg, close, default_close):
    _, r1 = default_close
    _, r2 = _run_close(cfg, close)
    assert np.array_equal(r1.qpos, r2.qpos) and np.array_equal(r1.qvel, r2.qvel)
    out = subprocess.run(
        [sys.executable, "-c", _FRESH.format(src=str(REPO / "src"))],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )
    assert out.stdout.strip() == _digest(r1)


# --- A4, A5: stability and timestep convergence ------------------------------------------------


def test_a4_stability_over_200_prior_draws(cfg, close):
    """A4: no NaN/Inf or instability; penetration <= 2 mm; lid <= 10 rad/s; base <= 1 m/s."""
    _, draws = _prior_draws(cfg, 200, seed=4)
    pen, lid_v, base_v, closed = [], [], [], 0
    for p in draws:
        _, r = _run_close(cfg, close, params=p)
        assert np.isfinite(r.qpos).all() and np.isfinite(r.qvel).all()
        assert r.instability_warnings == 0
        pen.append(r.max_penetration.max())
        lid_v.append(r.max_lid_speed.max())
        base_v.append(r.max_base_speed.max())
        closed += math.degrees(r.lid_angle[-1]) <= 2.0
    print(
        f"\nA4: max penetration {max(pen) / MM:.3f} mm, lid speed {max(lid_v):.3f} rad/s, "
        f"base speed {max(base_v):.4f} m/s; lid closed (<= 2 deg) in {closed}/200 (report only)"
    )
    assert max(pen) <= 2 * MM and max(lid_v) <= 10.0 and max(base_v) <= 1.0


def test_a5_halving_the_timestep(cfg, close):
    """A5: 1/960 s (32 substeps): final lid angle within 0.5 deg, matched frames within 1 deg."""
    _, draws = _prior_draws(cfg, 10, seed=5)
    half = dataclasses.replace(ts.NumericalSettings.from_config(cfg), substeps=32)
    final, frames = [], []
    for p in [None, *draws]:
        _, a = _run_close(cfg, close, params=p)
        _, b = _run_close(cfg, close, params=p, numerical=half)
        final.append(math.degrees(abs(a.lid_angle[-1] - b.lid_angle[-1])))
        frames.append(math.degrees(np.abs(a.lid_angle - b.lid_angle).max()))
    print(
        f"\nA5: final lid angle diff max {max(final):.4f} deg; "
        f"matched-frame diff max {max(frames):.4f} deg"
    )
    assert max(final) <= 0.5 and max(frames) <= 1.0


# --- A7: servo tracking on real measured joints ------------------------------------------------


@pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")
def test_a7_servo_tracks_the_measured_joints_before_the_descent(cfg):
    """A7: episodes 4, 14, 24: TCP error median <= 0.5 mm, max <= 2 mm.

    Frames: before the WP 6.3 descent start and before the twin's first laptop contact (your
    decision of 2 Dec: the spec's "no laptop contact"). In episode 24 the placeholder lid (45 deg)
    is touched 19 frames before the descent start; those frames are reported, not tested.
    """
    from twin import demo_data as dd

    data = dd.load_demo_data(DATASET)
    errors, loaded = {}, {}
    for e in (4, 14, 24):
        rep = ts.replay_measured_joints(cfg, data, e, until="descent_start")
        r = rep.rollout
        err = np.linalg.norm(r.tcp - fk(rep.q_targets)[:, :3, 3], axis=1)
        touch = np.flatnonzero(r.contact_finger_lid | r.finger_table_contact)
        n_free = int(touch[0]) if touch.size else len(err)
        errors[e] = err[:n_free]
        loaded[e] = (err[n_free:], r.finger_lid_force[n_free:])
    pooled = np.concatenate(list(errors.values()))
    print(
        "\nA7 (frames, median mm, max mm):",
        {
            e: (len(v), round(float(np.median(v)) / MM, 4), round(float(v.max()) / MM, 4))
            for e, v in errors.items()
        },
        f"pooled n {len(pooled)}, median {np.median(pooled) / MM:.4f} mm, "
        f"max {pooled.max() / MM:.4f} mm",
    )
    for e, (err, force) in loaded.items():
        if len(err):
            print(
                f"report only, ep {e} contact frames before the descent start: {len(err)}, "
                "TCP error median "
                f"{np.median(err) / MM:.3f} mm, max {err.max() / MM:.3f} mm; "
                f"finger-lid force max {force.max():.1f} N"
            )
    assert np.median(pooled) <= 0.5 * MM and pooled.max() <= 2 * MM


# --- A9: table collision in probe_feasible ----------------------------------------------------


def _hold_pose_chunk(z: float, xy=(-0.39, -0.08)):
    pytest.importorskip("torch")
    from twin.actions import ActionsToJoints, identity_actions
    from twin.demo_data import HOME_JOINTS
    from twin.ik import initial_configuration
    from twin.transforms import make_T, so3_log

    a = math.pi - 1.0 * DEG  # tool z 1 deg from straight down (rotvec of exactly pi is ambiguous)
    R = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]]
    )
    T = make_T(R, np.array([xy[0], xy[1], z]))
    q0 = initial_configuration(T, HOME_JOINTS)
    state = np.r_[T[:3, 3], so3_log(R), 1.0]
    return identity_actions(32, gripper=1.0), state, ActionsToJoints(), q0


def test_a9_table_collision(cfg, close):
    from twin.probes import TABLE_COLLISION, probe_feasible

    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    below = probe_feasible(*_hold_pose_chunk(-0.01), scene=scene)
    above = probe_feasible(*_hold_pose_chunk(+0.01), scene=scene)
    # through the open lid at its reset pose, well above the table
    mid = close.top_edge * 0.5 + np.r_[close.reset_state.laptop_xy, 0.0] * 0.5
    lid = probe_feasible(*_hold_pose_chunk(float(mid[2]), xy=mid[:2]), scene=scene)
    assert below == (False, [TABLE_COLLISION])
    assert above == (True, [])
    assert lid == (True, [])
    assert scene.touches_lid(_hold_pose_chunk(float(mid[2]), xy=mid[:2])[3])


def test_table_collision_counts_wrist_geoms_and_not_the_laptop(cfg, close):
    scene = ts.LaptopScene(cfg)
    scene.reset(close.reset_state)
    q = close.q[[0]]
    assert not scene.table_collision(q).any()
    names = scene.table_check_geom_names()
    assert any(n.startswith("gripper") for n in names) and any("wrist" in n for n in names)
    assert not any("laptop" in n or "lid" in n for n in names)


# --- A10: commanded opening -------------------------------------------------------------------


def test_a10_commanded_opening_is_flagged_and_changes_nothing(cfg, close):
    q = np.tile(close.reset_state.q, (32, 1))
    closed = np.full(32, 1.0)
    opened = closed.copy()
    opened[[5, 6, 7, 20]] = 0.5
    opened[8] = 228 / 255  # inside the band: not flagged
    opened[9] = 227 / 255  # just below it: flagged
    runs = []
    for g in (closed, opened):
        scene = ts.LaptopScene(cfg)
        scene.reset(close.reset_state)
        runs.append(scene.step_chunk(q, g))
    a, b = runs
    assert np.flatnonzero(b.gripper_commanded_open).tolist() == [5, 6, 7, 9, 20]
    assert not a.gripper_commanded_open.any()
    assert np.array_equal(a.qpos, b.qpos) and np.array_equal(a.qvel, b.qvel)
    assert np.array_equal(a.gripper_geoms, b.gripper_geoms)  # the finger geometry itself


def test_controller_lag_is_not_used_by_the_scene(cfg, close):
    p = ts.PhysicsParams.from_config(cfg, ts.LaptopGeometry.from_config(cfg))
    _, a = _run_close(cfg, close, params=p)
    _, b = _run_close(cfg, close, params=dataclasses.replace(p, controller_lag_frames=6.0))
    assert np.array_equal(a.qpos, b.qpos)


def test_gripper_model_closed_band(cfg):
    g = ts.GripperModel.from_config(cfg)
    assert g.mode == "fixed_closed"
    np.testing.assert_array_equal(
        g.commanded_open(np.array([1.0, 229 / 255, 228 / 255, 227 / 255, 0.0, 1.01])),
        [False, False, False, True, True, True],
    )
    with pytest.raises(NotImplementedError, match="O27"):
        dataclasses.replace(g, mode="parallel").opening(np.array([0.5]))
