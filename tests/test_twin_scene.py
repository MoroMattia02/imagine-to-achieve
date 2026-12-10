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
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin import gripper as tg  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.robot import fk  # noqa: E402
from twin.transforms import geodesic_angle  # noqa: E402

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


def _gripper_in_mount(m, d, body: str) -> dict:
    """Name -> (pos, rotation, mesh vertices or None) of the gripper's geoms in frame ``body``.

    From a compiled model in the state ``d``: what MuJoCo draws and collides, not what an XML says.
    """
    b = m.body(body).id
    R0, p0 = d.xmat[b].reshape(3, 3), d.xpos[b]
    counts, out = {}, {}
    for g in range(m.ngeom):
        x = int(m.geom_bodyid[g])
        while x not in (0, b):
            x = int(m.body_parentid[x])
        if x != b:
            continue
        p, R = R0.T @ (d.geom_xpos[g] - p0), R0.T @ d.geom_xmat[g].reshape(3, 3)
        mesh = m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        v = p + tg._mesh_vertices(m, int(m.geom_dataid[g])) @ R.T if mesh else None
        out[tg._geom_name(m, g, counts)] = (p, R, v)
    return out


def _compiled_gripper(cfg) -> dict:
    """The gripper's geoms as the compiled scene has them, in the baked body's frame."""
    m = ts.LaptopScene(cfg).model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return _gripper_in_mount(m, d, "gripper")


def _menagerie_gripper() -> dict:
    """Menagerie's 2F-85 at rest at the closed position, in its ``base_mount`` frame."""
    return _gripper_in_mount(*tg._rest(tg.closed_ctrl()), "base_mount")


def _check_a8(cfg) -> float:
    """A8 on the **compiled** scene (O46): every geom pose = Menagerie's at rest; returns the worst.

    The XML's numbers are not enough: MuJoCo adds each mesh's own frame when it loads the file.
    """
    ref = _menagerie_gripper()
    baked = {n: x for n, x in _compiled_gripper(cfg).items() if not n.startswith(tg.ADDED_PREFIX)}
    assert set(baked) <= set(ref) and len(baked) == 18
    worst = 0.0
    for name, (pos, R, _) in baked.items():
        p_ref, R_ref, _ = ref[name]
        offset = float(np.linalg.norm(pos - p_ref))
        worst = max(worst, offset)
        assert offset <= 0.1 * MM, f"{name}: {offset / MM:.1f} mm off"
        angle = float(geodesic_angle(R, R_ref))
        assert angle <= 1e-4, f"{name}: turned by {angle:.1e} rad"
    return worst


def test_a8_baked_poses_equal_menagerie_at_rest(cfg):
    """A8: every baked geom pose equals Menagerie's at rest (closed position) to <= 0.1 mm."""
    print(f"\nA8: largest baked-vs-Menagerie geom offset {_check_a8(cfg) / MM:.2e} mm (compiled)")


def test_a8_fails_on_the_wp23_asset_with_mesh_frames_applied_twice(cfg, tmp_path, monkeypatch):
    """O46: A8 must reject WP 2.3's first asset, which wrote compiled mesh poses into the XML."""
    root = ET.parse(tg.BAKED_ASSET_PATH).getroot()
    rest = tg.menagerie_rest_geoms(tg.closed_ctrl())
    for geom in root.iter("geom"):
        if geom.get("type") == "mesh":
            pos, quat = rest[geom.get("name")]
            for other in ("xyaxes", "zaxis", "euler", "axisangle"):  # only one orientation
                geom.attrib.pop(other, None)
            geom.set("pos", tg._vec(pos))
            geom.set("quat", tg._vec(quat))
    old = tmp_path / "robotiq_2f85_closed.xml"
    old.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    monkeypatch.setattr(tg, "BAKED_ASSET_PATH", old)
    with pytest.raises(AssertionError, match="mm off|turned by"):
        _check_a8(cfg)


# --- O46: the gripper's visual meshes (10 Dec) -------------------------------------------------


def test_o46_g1_visual_meshes_sit_where_menagerie_puts_them(cfg):
    """G1: every vertex of every visual mesh within 1e-6 m of Menagerie's at rest."""
    ref = _menagerie_gripper()
    meshes = {n: v for n, (_, _, v) in _compiled_gripper(cfg).items() if v is not None}
    assert len(meshes) == 14
    err = {n: float(np.linalg.norm(v - ref[n][2], axis=1).max()) for n, v in meshes.items()}
    for n, e in err.items():
        print(f"\nG1 {n}: {len(meshes[n])} vertices, max error {e:.3e} m", end="")
    print(f"\nG1: largest vertex error {max(err.values()):.3e} m")
    assert max(err.values()) <= 1e-6, {n: f"{e / MM:.1f} mm" for n, e in err.items() if e > 1e-6}


# Recorded on 10 Dec 2026 from commit 9011105, before the bake was fixed (O46, G2): the gripper's
# physics must not change. The text digest covers the asset's inertia, boxes and sites; the
# others are bitwise and so checked only on the platform they were recorded on.
O46_PLATFORM = ("linux", "x86_64", "4.0.1", "2.4.6")
O46_ASSET_PHYSICS = "52d2dc9ff8a28b7250aa2c58a07d2ac5f1a163583036d950de1e7c95a1dcfcda"
O46_GRIPPER = "53ca2df69a9b7cfea0bacb98c352b8f1fd9ba3b81f4f1c504cb82fe73969c39c"
O46_REPLAYS = {
    4: "d80e7c2dcf9e90eea859061aa7a54717d904fee22907d09c24465fab5c4f46fb",
    14: "d8b6dfbdbd11ba3d9f88b6a126322040d652e4e64ceca9772e46fd4e98cc1c34",
    24: "37fd7259f42a733cd3a053c4a836c80adf0156b5c6cfa62371f959c55055bda5",
}
_ON_O46_PLATFORM = (
    sys.platform,
    platform.machine(),
    mujoco.__version__,
    np.__version__,
) == O46_PLATFORM


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def test_o46_g2_the_assets_physics_is_unchanged():
    """G2: the inertia, the collision boxes and the sites of the asset, as written."""
    lines = tg.BAKED_ASSET_PATH.read_text(encoding="utf-8").splitlines()
    physics = [x for x in lines if "<inertial" in x or 'group="3"' in x or "<site" in x]
    assert len(physics) == 1 + 5 + 2
    digest = hashlib.sha256("\n".join(physics).encode()).hexdigest()
    assert digest == O46_ASSET_PHYSICS


@pytest.mark.skipif(not _ON_O46_PLATFORM, reason=f"digests recorded on {O46_PLATFORM}")
def test_o46_g2_the_compiled_grippers_physics_is_bitwise_unchanged(cfg):
    """G2: collision geoms, mass, COM and inertia of the gripper in the compiled scene."""
    m = ts.LaptopScene(cfg).model
    b = m.body("gripper").id
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
    assert len(geoms) == 5
    arrays = [m.body_mass[b], m.body_ipos[b], m.body_iquat[b], m.body_inertia[b]]
    for g in geoms:
        arrays += [m.geom_type[g], m.geom_size[g], m.geom_pos[g], m.geom_quat[g]]
        arrays += [m.geom_friction[g], m.geom_solref[g], m.geom_solimp[g]]
        arrays += [m.geom_contype[g], m.geom_conaffinity[g], m.geom_priority[g]]
    assert _sha(*arrays) == O46_GRIPPER


def test_o46_tape_placeholder_is_visual_only_and_fills_the_pad_gap(cfg):
    """The tape placeholder (O35): one drawn box between the pads, with no part in the physics.

    The scene's gripper must have exactly one geom beyond WP 2.3's 14 meshes and 5 boxes.
    """
    m = ts.LaptopScene(cfg).model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body("gripper").id
    assert sum(m.geom_bodyid[g] == b for g in range(m.ngeom)) == 14 + 5 + 1
    t = m.geom("gripper_tape").id
    assert m.geom_bodyid[t] == b and m.geom_type[t] == mujoco.mjtGeom.mjGEOM_BOX
    assert m.geom_contype[t] == 0 and m.geom_conaffinity[t] == 0 and m.geom_group[t] == 2
    el = ET.parse(tg.BAKED_ASSET_PATH).getroot().find(".//geom[@name='gripper_tape']")
    assert el.get("mass") == "0"
    boxes = {}
    for name in ("gripper_tape", "left_pad1", "left_pad2", "right_pad1", "right_pad2"):
        g = m.geom(name).id
        boxes[name] = tg._box_corners(m.geom_pos[g], m.geom_quat[g], m.geom_size[g])
    tape = boxes.pop("gripper_tape")
    for name in boxes:  # it touches every pad, so no gap is left
        fromto = np.zeros(6)
        assert mujoco.mj_geomDistance(m, d, t, m.geom(name).id, 0.1, fromto) <= 1e-9, name
    pads = np.concatenate(list(boxes.values()))
    for axis in (1, 2):  # the pads' own extent across and along the fingers
        assert tape[:, axis].min() == pytest.approx(pads[:, axis].min(), abs=1e-7)
        assert tape[:, axis].max() == pytest.approx(pads[:, axis].max(), abs=1e-7)
    assert np.abs(tape[:, 0]).max() < np.abs(pads[:, 0]).max()  # inside the fingers
    leaf = cfg.entry("gripper.tape_rgba")
    assert leaf["source"] == "placeholder" and leaf["item"] == "O35"
    r, g, bl, alpha = leaf["value"]
    assert r == g == bl and alpha == 1.0  # neutral grey
    assert np.allclose(m.geom_rgba[t], leaf["value"])


@pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")
@pytest.mark.skipif(not _ON_O46_PLATFORM, reason=f"digests recorded on {O46_PLATFORM}")
@pytest.mark.parametrize("episode", [4, 14, 24])
def test_o46_g2_replays_are_bitwise_unchanged(cfg, episode):
    """G2: WP 2.3's replays of episodes 4, 14 and 24 give bitwise the same states."""
    from twin import demo_data as dd

    r = ts.replay_measured_joints(cfg, dd.load_demo_data(DATASET), episode).rollout
    names = ("qpos", "qvel", "tcp", "lid_angle", "base_pose", "contact_finger_lid")
    names += ("max_penetration", "finger_lid_force", "gripper_geoms", "contact_s")
    digest = _sha(*(np.asarray(getattr(r, n)) for n in names))
    assert digest == O46_REPLAYS[episode]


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


def test_gripper_model_closed_band(cfg):
    g = ts.GripperModel.from_config(cfg)
    assert g.mode == "fixed_closed"
    np.testing.assert_array_equal(
        g.commanded_open(np.array([1.0, 229 / 255, 228 / 255, 227 / 255, 0.0, 1.01])),
        [False, False, False, True, True, True],
    )
    with pytest.raises(NotImplementedError, match="O27"):
        dataclasses.replace(g, mode="parallel").opening(np.array([0.5]))
