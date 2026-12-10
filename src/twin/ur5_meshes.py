"""UR5 (CB-series) visual meshes on the twin's DH bodies (WP 3.1, ``wp31_cameras_spec.md`` §2).

The twin's UR5 is a chain of DH bodies (``twin.robot.ur5_mjcf_xml``): body i sits on joint axis
i, and its capsule follows the DH segment. The real UR5's shoulder and elbow are offset along the
joint axes (about 0.136 m and 0.120 m), which DH folds into d4, so the capsules are not where the
real links are and their silhouettes cannot be fitted to real masks (WP 3.3). This module places
the UR5 meshes of ROS-Industrial's ``ur_description`` (``SOURCE_URL``, ``SOURCE_COMMIT``) on the
DH bodies. MuJoCo Menagerie has only the UR5e, whose geometry differs (d1 = 0.1625 m).

Frames (the source's ``urdf/inc/ur_macro.xacro`` with ``config/ur5/default_kinematics.yaml``):

- ``base_link -> base_link_inertia`` is rpy (0, 0, pi), and so is ``base_link -> base``, the
  controller's base frame. So ``base_link_inertia`` is the twin's DH base B, and the base mesh
  sits in it.
- Each joint has an origin in plain numbers (``URDF_JOINTS``, copied from the YAML) followed by
  a rotation about its z axis by the joint angle (the same angle as the twin's: the source's
  zero pose is the controller's).
- Each URDF link frame moves with the same link as the twin's DH body, so
  T_DH,i->URDF,i = T_B,DH_i(q)^-1 T_B,URDF_i(q) is constant. It is computed here at q = 0
  (``DH_TO_URDF``); C6 checks it over 100 configurations, and checks that the source's chain
  ends at the twin's flange.
- A mesh sits in its URDF link at the macro's visual origin (``VISUAL_ORIGINS``), so in its DH
  body at T_DH,i->URDF,i times that origin (``mesh_pose``).

Format and licence (``progress.md``, WP 3.1 Step 0b): the source's visual meshes are DAE only,
which MuJoCo does not load, so its collision STLs stand in for them (silhouette IoU against the
DAE visuals 0.969-1.000). They are copied unchanged into ``assets/ur5_meshes/`` with the source's
BSD-3-Clause ``LICENSE`` (case 1 of the spec's licence rule; ``SOURCE.md`` there).

The mesh geoms are visual only: group 2, ``contype = conaffinity = 0``, ``mass = 0``. Masses,
inertias and contacts stay those of the capsule model (C7: replays bitwise equal), and in mesh
mode the capsules move to ``HIDDEN_GROUP``, which MuJoCo does not draw. numpy only.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from twin.robot import LINK_NAMES, UR5_DH, dh_transform
from twin.transforms import invert_T, make_T, matrix_to_quat

SOURCE_URL = "https://github.com/ros-industrial/universal_robot"
SOURCE_COMMIT = "39ad110d8f2e8f66856a201cca88aa7a7025e3eb"  # noetic-devel, 20 Jul 2026
MESH_DIR = Path(__file__).resolve().parent / "assets" / "ur5_meshes"
LINKS = ("base", *LINK_NAMES)  # the twin's DH bodies that get a mesh
MESH_GROUP = 2  # visual geoms (as the 2F-85's)
HIDDEN_GROUP = 4  # the capsules in mesh mode; MuJoCo draws groups 0-2 by default

# ur_description/meshes/ur5/collision/<file>, copied unchanged (sha256 of the copy and the source)
MESH_FILES = {
    "base": "base.stl",
    "shoulder_link": "shoulder.stl",
    "upper_arm_link": "upperarm.stl",
    "forearm_link": "forearm.stl",
    "wrist_1_link": "wrist1.stl",
    "wrist_2_link": "wrist2.stl",
    "wrist_3_link": "wrist3.stl",
}
MESH_SHA256 = {
    "base": "1b9d4941ffba8e771ca119ab1c34d2ce7e393273955e14c6f6b56b75875923af",
    "shoulder_link": "1d62e23a8c3ff9e6334fb157c805e6202037bcfca65bc6a36c5c9ae866751b3b",
    "upper_arm_link": "55c11ac0ad1e144f230849b2033532e8b140b2e818ea497296d08dfb88757440",
    "forearm_link": "8e79aa80a532494ba5320c30b40363ff63d228e3d59e2904703dca341dcba2ac",
    "wrist_1_link": "0a1fd12150140efdee91650dcb4c2d0443065551a9207a2d2dbde58ff1fb4eb7",
    "wrist_2_link": "c1d9f7843366068cb331f3f5c43fa716d3eceeb8c80216eccbbc878905dab123",
    "wrist_3_link": "cf7220397b56f1d3047be9465eea1181d471b40fc82728052e31c97588585b4b",
}

# default_kinematics.yaml (ur5): origin (xyz [m], rpy [rad]) of each joint in its parent link,
# shoulder_pan ... wrist_3, as written there (the rolls are 1.570796327, not pi/2 to the bit).
URDF_JOINTS = (
    ((0.0, 0.0, 0.089159), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (1.570796327, 0.0, 0.0)),
    ((-0.425, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.39225, 0.0, 0.10915), (0.0, 0.0, 0.0)),
    ((0.0, -0.09465, -1.941303950897609e-11), (1.570796327, 0.0, 0.0)),
    (
        (0.0, 0.0823, -1.688001216681175e-11),
        (1.570796326589793, 3.141592653589793, 3.141592653589793),
    ),
)
# ur_macro.xacro: base_link -> base_link_inertia and base_link -> base, both rpy (0, 0, pi)
BASE_LINK_TO_INERTIA_RPY = (0.0, 0.0, math.pi)
BASE_LINK_TO_BASE_RPY = (0.0, 0.0, math.pi)

# The macro's mesh origins, with physical_parameters.yaml (offsets) and visual_parameters.yaml
SHOULDER_OFFSET = 0.13585
ELBOW_OFFSET = 0.0165
VISUAL_OFFSETS = {"wrist_1": -0.093, "wrist_2": -0.095, "wrist_3": -0.0818}
VISUAL_ORIGINS = {
    "base": ((0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),
    "shoulder_link": ((0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),
    "upper_arm_link": ((0.0, 0.0, SHOULDER_OFFSET), (math.pi / 2, 0.0, -math.pi / 2)),
    "forearm_link": ((0.0, 0.0, ELBOW_OFFSET), (math.pi / 2, 0.0, -math.pi / 2)),
    "wrist_1_link": ((0.0, 0.0, VISUAL_OFFSETS["wrist_1"]), (math.pi / 2, 0.0, 0.0)),
    "wrist_2_link": ((0.0, 0.0, VISUAL_OFFSETS["wrist_2"]), (0.0, 0.0, 0.0)),
    "wrist_3_link": ((0.0, 0.0, VISUAL_OFFSETS["wrist_3"]), (math.pi / 2, 0.0, 0.0)),
}


def rpy_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def origin_T(xyz, rpy) -> np.ndarray:
    """A URDF ``<origin xyz rpy>`` as a homogeneous transform."""
    return make_T(rpy_matrix(rpy), np.asarray(xyz, dtype=np.float64))


def _rz_T(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return make_T(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3))


def urdf_link_frames(q) -> dict[str, np.ndarray]:
    """The source's link frames in B at joints ``q`` (6,); ``base`` is ``base_link_inertia``."""
    q = np.asarray(q, dtype=np.float64)
    T = invert_T(origin_T((0.0, 0.0, 0.0), BASE_LINK_TO_BASE_RPY)) @ origin_T(
        (0.0, 0.0, 0.0), BASE_LINK_TO_INERTIA_RPY
    )
    out = {"base": T}
    for link, (xyz, rpy), qi in zip(LINK_NAMES, URDF_JOINTS, q, strict=True):
        T = T @ origin_T(xyz, rpy) @ _rz_T(qi)
        out[link] = T
    return out


def dh_body_frames(q) -> dict[str, np.ndarray]:
    """The twin's DH body frames in B at joints ``q`` (6,), as in ``ur5_mjcf_xml``.

    Body i = (prod over k < i of Rz(q_k) F_k) Rz(q_i), with F_k = Tz(d_k) Tx(a_k) Rx(alpha_k).
    """
    q = np.asarray(q, dtype=np.float64)
    T = np.eye(4)
    out = {"base": T.copy()}
    for link, (a, d, alpha), qi in zip(LINK_NAMES, UR5_DH, q, strict=True):
        body = T @ _rz_T(qi)
        out[link] = body
        T = body @ dh_transform(a, d, alpha, 0.0)
    return out


def _dh_to_urdf() -> dict[str, np.ndarray]:
    q0 = np.zeros(6)
    dh, urdf = dh_body_frames(q0), urdf_link_frames(q0)
    return {link: invert_T(dh[link]) @ urdf[link] for link in LINKS}


DH_TO_URDF: dict[str, np.ndarray] = _dh_to_urdf()  # T_DH,i->URDF,i per link; constant (C6)


def mesh_pose(link: str) -> np.ndarray:
    """The mesh's pose in its DH body: T_DH,i->URDF,i x the macro's visual origin."""
    xyz, rpy = VISUAL_ORIGINS[link]
    return DH_TO_URDF[link] @ origin_T(xyz, rpy)


def mesh_asset_name(link: str) -> str:
    """MJCF ``<mesh name>`` of a link's mesh."""
    return f"ur5_{link}"


def _vfs_name(link: str) -> str:
    # MuJoCo keys assets by bare file name; Menagerie's 2F-85 also has a base.stl.
    return f"ur5_{MESH_FILES[link]}"


def mesh_assets() -> dict[str, bytes]:
    """File name -> bytes of the UR5 meshes, for ``MjModel.from_xml_string(..., assets=)``."""
    return {_vfs_name(link): (MESH_DIR / MESH_FILES[link]).read_bytes() for link in LINKS}


def asset_elements() -> list[ET.Element]:
    """The ``<mesh>`` elements for the MJCF ``<asset>`` block (STL in metres, no scale)."""
    return [ET.Element("mesh", name=mesh_asset_name(link), file=_vfs_name(link)) for link in LINKS]


def _v(xs) -> str:
    return " ".join(repr(float(x)) for x in np.ravel(xs))


def add_mesh_visuals(robot: ET.Element, rgba) -> None:
    """Add one visual mesh geom ``<link>_mesh`` to each DH body of ``robot`` (the ``base`` body).

    Group ``MESH_GROUP``, no collision, zero mass, at ``mesh_pose(link)``. The capsules are left
    as they are; the caller moves them to ``HIDDEN_GROUP``.
    """
    bodies = {b.get("name"): b for b in robot.iter("body")}
    for link in LINKS:
        T = mesh_pose(link)
        ET.SubElement(
            bodies[link],
            "geom",
            name=f"{link}_mesh",
            type="mesh",
            mesh=mesh_asset_name(link),
            pos=_v(T[:3, 3]),
            quat=_v(matrix_to_quat(T[:3, :3])),
            contype="0",
            conaffinity="0",
            group=str(MESH_GROUP),
            mass="0",
            rgba=_v(rgba),
        )
