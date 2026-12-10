"""WP 3.1: UR5 (CB-series) meshes on the DH bodies, ``docs/thesis/wp31_cameras_spec.md`` §2.

Criteria C6 (mesh frame mapping) and C7 (physics unchanged) of spec §5, fixed before the first
run; the evaluation details are in progress.md (9 Dec). A failed criterion is reported, never
tuned away. The source is ROS-Industrial ``universal_robot`` (``ur_description``, UR5): C6 reads
its kinematics file from the local clone in ``external/`` when it exists and from the code's copy
of the numbers otherwise (the test prints which). C7 needs the lab dataset and skips without it.
"""

from __future__ import annotations

import copy
import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin import scene as ts  # noqa: E402
from twin import ur5_meshes as um  # noqa: E402
from twin.robot import LINK_NAMES, fk, load_ur5_model  # noqa: E402
from twin.transforms import geodesic_angle, invert_T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
CLONE = REPO / "external/universal_robot"
SOURCE = CLONE / "ur_description"
SEED = 20261209
LINKS = ("base", *LINK_NAMES)
YAML_KEYS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
CAPSULES = ("base_geom", *(f"{link}_geom" for link in LINK_NAMES))
needs_clone = pytest.mark.skipif(not SOURCE.exists(), reason="needs the clone in external/")
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")


# --- the source's chain, written out here from the macro (independent of twin.ur5_meshes) -------


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _T(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)):
    """URDF origin: translation, then fixed-axis roll-pitch-yaw, R = Rz(yaw) Ry(pitch) Rx(roll)."""
    T = np.eye(4)
    T[:3, :3] = _rz(rpy[2]) @ _ry(rpy[1]) @ _rx(rpy[0])
    T[:3, 3] = xyz
    return T


def _hinge(q):
    T = np.eye(4)
    T[:3, :3] = _rz(q)
    return T


# ur_description/urdf/inc/ur_macro.xacro at the recorded commit: base_link -> base_link_inertia
# rpy (0, 0, pi) (line 289); base_link -> base rpy (0, 0, pi) (line 372); wrist_3_link -> flange
# rpy (0, -pi/2, -pi/2) (line 382); flange -> tool0 rpy (pi/2, 0, pi/2) (line 389).
_BASE_LINK_TO_INERTIA = _T(rpy=(0.0, 0.0, math.pi))
_BASE_LINK_TO_BASE = _T(rpy=(0.0, 0.0, math.pi))
_HALF = math.pi / 2
_WRIST3_TO_TOOL0 = _T(rpy=(0.0, -_HALF, -_HALF)) @ _T(rpy=(_HALF, 0.0, _HALF))


def _source_joints():
    """Joint origins (xyz, rpy) of the six joints: from the clone's YAML, else the code's copy."""
    if SOURCE.exists():
        import yaml

        kin = yaml.safe_load((SOURCE / "config/ur5/default_kinematics.yaml").read_text())
        kin = kin["kinematics"]
        joints = [
            (
                tuple(float(kin[k][a]) for a in ("x", "y", "z")),
                tuple(float(kin[k][a]) for a in ("roll", "pitch", "yaw")),
            )
            for k in YAML_KEYS
        ]
        return joints, "the clone's default_kinematics.yaml"
    return list(um.URDF_JOINTS), "the code's copy (no clone in external/)"


def _urdf_chain(q, joints):
    """URDF frames in the controller's ``base`` frame: links (base -> base_link_inertia), tool0."""
    T = invert_T(_BASE_LINK_TO_BASE) @ _BASE_LINK_TO_INERTIA
    frames = {"base": T.copy()}
    for link, (xyz, rpy), qi in zip(LINK_NAMES, joints, q, strict=True):
        T = T @ _T(xyz, rpy) @ _hinge(qi)
        frames[link] = T.copy()
    return frames, T @ _WRIST3_TO_TOOL0


def _body_frames(m, d, q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    out = {}
    for link in LINKS:
        T = np.eye(4)
        T[:3, :3] = d.xmat[m.body(link).id].reshape(3, 3)
        T[:3, 3] = d.xpos[m.body(link).id]
        out[link] = T
    return out


def _cfg_with(cfg, robot_visual):
    raw = copy.deepcopy(cfg.raw)
    raw["render"]["robot_visual"]["value"] = robot_visual
    return ts.SceneConfig(raw)


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


# --- C6: the mesh frame mapping --------------------------------------------------------------


def test_c6_source_chain_matches_dh_and_the_mapping_is_constant():
    """C6: flange within 1e-6 m / 1e-6 rad; each T_DH,i->URDF,i constant (<= 1e-9) and = code."""
    joints, origin = _source_joints()
    rng = np.random.default_rng(SEED)
    Q = rng.uniform(-math.pi, math.pi, size=(100, 6))
    m = load_ur5_model()
    d = mujoco.MjData(m)
    dp, da = [], []
    rel = {link: [] for link in LINKS}
    for q in Q:
        frames, tool0 = _urdf_chain(q, joints)
        F = fk(q, tcp=False)
        dp.append(float(np.linalg.norm(tool0[:3, 3] - F[:3, 3])))
        da.append(float(geodesic_angle(tool0[:3, :3], F[:3, :3])))
        bodies = _body_frames(m, d, q)
        for link in LINKS:
            rel[link].append(invert_T(bodies[link]) @ frames[link])
    print(f"\nC6 source chain from {origin}; 100 configurations, seed {SEED}")
    print(f"C6 flange: position max {max(dp):.3e} m, angle max {max(da):.3e} rad")
    worst = {}
    for link, Ts in rel.items():
        Ts = np.array(Ts)
        code = um.DH_TO_URDF[link]
        sp = float(np.linalg.norm(Ts[:, :3, 3] - Ts[0, :3, 3], axis=1).max())
        sa = float(geodesic_angle(Ts[0, :3, :3], Ts[:, :3, :3]).max())
        cp = float(np.linalg.norm(Ts[:, :3, 3] - code[:3, 3], axis=1).max())
        ca = float(geodesic_angle(code[:3, :3], Ts[:, :3, :3]).max())
        worst[link] = (sp, sa, cp, ca)
        print(
            f"C6 {link:15s} spread {sp:.2e} m, {sa:.2e} rad; vs code {cp:.2e} m, {ca:.2e} rad; "
            f"T_DH->URDF p = {np.round(code[:3, 3], 6)}"
        )
    assert max(dp) <= 1e-6 and max(da) <= 1e-6
    for link, (sp, sa, cp, ca) in worst.items():
        assert sp <= 1e-9 and sa <= 1e-9, (link, sp, sa)
        assert cp <= 1e-9 and ca <= 1e-9, (link, cp, ca)


def _xml_pose(geom):
    p = np.array([float(x) for x in geom.get("pos").split()])
    w, x, y, z = (float(v) for v in geom.get("quat").split())
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return p, R


def test_c6_scene_meshes_sit_at_the_mapped_pose(cfg):
    """C6 (part): each mesh geom sits at T_DH,i->URDF,i x the source's visual origin."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(ts.LaptopScene(cfg).mjcf_xml())
    bodies = {b.get("name"): b for b in root.iter("body")}
    for link in LINKS:
        geoms = [g for g in bodies[link].findall("geom") if g.get("type") == "mesh"]
        assert len(geoms) == 1, link
        p, R = _xml_pose(geoms[0])
        xyz, rpy = um.VISUAL_ORIGINS[link]
        want = um.DH_TO_URDF[link] @ _T(xyz, rpy)
        assert np.linalg.norm(p - want[:3, 3]) <= 1e-9, link
        assert geodesic_angle(R, want[:3, :3]) <= 1e-9, link
        assert geoms[0].get("mesh") == um.mesh_asset_name(link)


def test_mesh_files_are_the_recorded_copies():
    for link, name in um.MESH_FILES.items():
        digest = hashlib.sha256((um.MESH_DIR / name).read_bytes()).hexdigest()
        assert digest == um.MESH_SHA256[link], link
    assert (um.MESH_DIR / "LICENSE").exists() and (um.MESH_DIR / "SOURCE.md").exists()


@needs_clone
def test_code_copy_of_the_source_numbers_equals_the_clone():
    import yaml

    head = subprocess.run(
        ["git", "-C", str(CLONE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == um.SOURCE_COMMIT
    joints, _ = _source_joints()
    assert [tuple(map(tuple, j)) for j in joints] == [tuple(map(tuple, j)) for j in um.URDF_JOINTS]
    phys = yaml.safe_load((SOURCE / "config/ur5/physical_parameters.yaml").read_text())
    vis = yaml.safe_load((SOURCE / "config/ur5/visual_parameters.yaml").read_text())
    assert um.SHOULDER_OFFSET == phys["offsets"]["shoulder_offset"]
    assert um.ELBOW_OFFSET == phys["offsets"]["elbow_offset"]
    for key in ("wrist_1", "wrist_2", "wrist_3"):
        assert um.VISUAL_OFFSETS[key] == vis["mesh_files"][key]["visual_offset"]
    for link, name in um.MESH_FILES.items():
        src = SOURCE / "meshes/ur5/collision" / name
        assert hashlib.sha256(src.read_bytes()).hexdigest() == um.MESH_SHA256[link]


@needs_clone
def test_visual_origins_equal_the_macro():
    """The code's mesh origins = the ``<visual><origin>`` of each link in ``ur_macro.xacro``.

    The macro's expressions are mapped through a fixed table of the tokens it uses (no eval of
    the cloned text); an unknown token fails the test.
    """
    import re

    text = (SOURCE / "urdf/inc/ur_macro.xacro").read_text()
    tokens = {
        "0": 0.0,
        "${pi}": math.pi,
        "${pi/2}": math.pi / 2,
        "${-pi/2}": -math.pi / 2,
        "${shoulder_offset}": um.SHOULDER_OFFSET,
        "${elbow_offset}": um.ELBOW_OFFSET,
        "${wrist_1_visual_offset}": um.VISUAL_OFFSETS["wrist_1"],
        "${wrist_2_visual_offset}": um.VISUAL_OFFSETS["wrist_2"],
        "${mesh_offset}": None,  # wrist_3: "0 0 ${wrist_3_visual_offset}" (no visual_offset_xyz)
    }
    names = {"base": "base_link_inertia", **{link: link for link in LINK_NAMES}}
    for link, urdf_link in names.items():
        pattern = rf'<link name="\${{prefix}}{urdf_link}">(.*?)</link>'
        block = re.search(pattern, text, re.S).group(1)
        origin = re.search(r"<visual>.*?<origin\s+(.*?)/>", block, re.S).group(1)  # comments
        xyz = re.search(r'xyz="([^"]*)"', origin).group(1)
        rpy = re.search(r'rpy="([^"]*)"', origin).group(1)
        if xyz == "${mesh_offset}":
            vis = (SOURCE / "config/ur5/visual_parameters.yaml").read_text()
            assert "visual_offset_xyz" not in vis
            got_xyz = (0.0, 0.0, um.VISUAL_OFFSETS["wrist_3"])
        else:
            got_xyz = tuple(tokens[t] for t in xyz.split())
        got_rpy = tuple(tokens[t] for t in rpy.split())
        want_xyz, want_rpy = um.VISUAL_ORIGINS[link]
        assert got_xyz == tuple(want_xyz) and got_rpy == tuple(want_rpy), link


# --- mesh mode: visual only, capsules hidden ----------------------------------------------------


def test_robot_visual_switch(cfg):
    assert cfg.value("render.robot_visual") == "mesh"
    for mode in ("mesh", "capsule"):
        s = ts.LaptopScene(_cfg_with(cfg, mode))
        m = s.model
        assert s.robot_visual == mode
        meshes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        ur5 = [g for g in meshes if m.body(int(m.geom_bodyid[g])).name in LINKS]
        for name in CAPSULES:
            want = um.HIDDEN_GROUP if mode == "mesh" else 1
            assert m.geom_group[m.geom(name).id] == want, (mode, name)
        if mode == "capsule":
            assert ur5 == []
            continue
        assert sorted(m.body(int(m.geom_bodyid[g])).name for g in ur5) == sorted(LINKS)
        for g in ur5:
            assert m.geom_group[g] == 2
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0
    with pytest.raises(ValueError, match="robot_visual"):
        ts.LaptopScene(_cfg_with(cfg, "spheres"))


# --- C7: physics unchanged -----------------------------------------------------------------------

_MODEL_FIELDS = (
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "body_pos",
    "body_quat",
    "body_gravcomp",
    "jnt_range",
    "dof_armature",
    "dof_damping",
    "dof_frictionloss",
    "actuator_gainprm",
    "actuator_biasprm",
)
_ROLLOUT_FIELDS = (
    "qpos",
    "qvel",
    "tcp",
    "lid_angle",
    "base_pose",
    "contact_finger_lid",
    "finger_table_contact",
    "lid_base_contact",
    "max_penetration",
    "finger_lid_force",
    "gripper_geoms",
    "contact_s",
    "max_lid_speed",
    "max_base_speed",
)


@needs_data
def test_c7_replays_are_bitwise_the_same_in_mesh_and_capsule_mode(cfg):
    """C7: episodes 4, 14, 24 replayed in both modes give bitwise the same states."""
    from twin import demo_data as dd

    mesh, capsule = _cfg_with(cfg, "mesh"), _cfg_with(cfg, "capsule")
    a, b = ts.LaptopScene(mesh).model, ts.LaptopScene(capsule).model
    for name in _MODEL_FIELDS:
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name
    data = dd.load_demo_data(DATASET)
    for e in (4, 14, 24):
        ra = ts.replay_measured_joints(mesh, data, e).rollout
        rb = ts.replay_measured_joints(capsule, data, e).rollout
        for name in _ROLLOUT_FIELDS:
            x, y = np.asarray(getattr(ra, name)), np.asarray(getattr(rb, name))
            assert x.shape == y.shape and x.tobytes() == y.tobytes(), (e, name)
        assert ra.first_contact_to_top_edge == rb.first_contact_to_top_edge or (
            math.isnan(ra.first_contact_to_top_edge) and math.isnan(rb.first_contact_to_top_edge)
        )
        print(
            f"\nC7 episode {e}: {len(ra.qpos)} frames, qpos/qvel and {len(_ROLLOUT_FIELDS) - 2} "
            "other arrays bitwise equal"
        )
