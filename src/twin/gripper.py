"""The Robotiq 2F-85 baked closed: one rigid body for the scene (WP 2.3, spec section 2.2; O27).

The gripper is closed in every demo (commanded 255/255, measured 228-230/255), so the scene has
no finger joints. ``bake_closed_gripper`` loads MuJoCo Menagerie's ``robotiq_2f85`` model
(copied unchanged to ``src/twin/assets/robotiq_2f85/``, commit in the scene config), sets its
actuator to the closed position, simulates to rest with gravity off, and reads the rest pose of
every geom relative to the ``base_mount`` body. ``baked_gripper_xml`` writes them as one body
without joints or equality constraints: Menagerie's meshes as visual geoms, its four pad boxes
and one box around the gripper body (the base and base_mount meshes) as collision geoms, the
combined inertia, and two sites: ``gripper_mount_face`` (Menagerie's root, where the gripper meets
the flange adapter) and ``gripper_fingertip`` (the centroid of the lowest corners of the pad
boxes along the approach axis +z). ``scripts/make_twin_gripper_mjcf.py`` writes the file;
``tests/test_twin_scene.py`` checks that the committed file equals the generator output (A8).

The tape (O35, 10 Dec): at 229/255 the pads stay 6.4 mm apart, while the real taped fingers touch.
``gripper_tape`` is a **visual-only placeholder** for that: a box that fills the gap between the
pad boxes over their extent (group 2, no contact, no mass). The real tape's shape is unknown.

Mesh frames (O46, 10 Dec): MuJoCo re-centres every mesh it loads and turns it to its inertia axes,
and a compiled mesh geom's pose already includes that shift (``mesh_pos``, ``mesh_quat``). An MJCF
file must hold the pose without it, because MuJoCo adds it again on loading. ``_file_pose`` takes
it out. WP 2.3's first asset did not, so its meshes were drawn 17-76 mm off; A8 and G1 now check
the compiled scene. The collision boxes have no mesh frame, so the physics was never affected.

Frames: the baked body frame is Menagerie's ``base_mount`` frame; +z points from the mount to the
fingertips, the fingers close along x. Numbers are rounded to 1e-9 so the generated file does
not depend on last-bit differences between platforms.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
MENAGERIE_DIR = ASSETS / "robotiq_2f85"
MENAGERIE_XML = MENAGERIE_DIR / "2f85.xml"
BAKED_ASSET_PATH = ASSETS / "robotiq_2f85_closed.xml"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "twin_laptop_scene.json"
CTRL_FULL_SCALE = 255.0  # Menagerie's actuator: ctrl in [0, 255] -> driver angle 0.8 * ctrl / 255
REST_STEPS = 4000  # 8 s at Menagerie's 2 ms timestep; the linkage is at rest well before
REST_SPEED = 1e-8  # rad/s: the largest joint speed accepted as "at rest"
ADDED_PREFIX = "gripper_"  # geoms and sites not in Menagerie (body box, tape, sites)
TAPE_GEOM = f"{ADDED_PREFIX}tape"  # the visual-only tape placeholder (O35)


def closed_ctrl(config_path: Path = DEFAULT_CONFIG) -> float:
    """Menagerie actuator value of the closed position (``gripper.closed_position``, k/255 -> k)."""
    raw = json.loads(Path(config_path).read_text())
    entry = raw["gripper"]["closed_position"]
    assert entry["unit"] == "1/255", entry
    return float(entry["value"])


def _r(x: float) -> float:
    v = round(float(x), 9)
    return 0.0 if v == 0.0 else v


def _vec(xs) -> str:
    return " ".join(repr(_r(x)) for x in xs)


def _geom_name(m, g: int, counts: dict) -> str:
    name = m.geom(g).name
    if name:
        return name
    body = m.body(int(m.geom_bodyid[g])).name
    kind = "vis" if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 else "col"
    key = (body, kind)
    counts[key] = counts.get(key, 0) + 1
    return f"{body}_{kind}{counts[key]}"


def _rest(ctrl: float):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(MENAGERIE_XML))
    m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    d.ctrl[0] = ctrl
    mujoco.mj_step(m, d, REST_STEPS)
    speed = float(np.abs(d.qvel).max())
    if speed > REST_SPEED:
        raise RuntimeError(
            f"Menagerie 2F-85 not at rest after {REST_STEPS} steps: {speed:.2e} rad/s"
        )
    mujoco.mj_kinematics(m, d)
    return m, d


def _in_mount(m, d, pos, mat):
    """Pose (position, rotation matrix) relative to the base_mount body frame."""
    b = m.body("base_mount").id
    R0, p0 = d.xmat[b].reshape(3, 3), d.xpos[b]
    return R0.T @ (np.asarray(pos) - p0), R0.T @ np.asarray(mat).reshape(3, 3)


def _quat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q if q[0] >= 0 else -q


def _file_pose(m, g: int, p: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The (pos, rotation) to write in MJCF so that mesh geom ``g`` compiles to (``p``, ``R``).

    Compiling gives p = p_file + R_file mesh_pos and R = R_file R(mesh_quat); this inverts it.
    """
    import mujoco

    k = int(m.geom_dataid[g])
    R_mesh = np.zeros(9)
    mujoco.mju_quat2Mat(R_mesh, m.mesh_quat[k])
    R_file = R @ R_mesh.reshape(3, 3).T
    return p - R_file @ m.mesh_pos[k], R_file


def _box_corners(pos, quat, size) -> np.ndarray:
    """The 8 corners of a box geom, (8, 3), in the frame of ``pos`` and ``quat``."""
    import mujoco

    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=np.float64))
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return np.asarray(pos) + signs * np.asarray(size) @ R.reshape(3, 3).T


def _tape_box(pads: list[dict]) -> dict:
    """The tape placeholder (O35): the box between the pad boxes, over their extent.

    Along x (the closing direction) it reaches the inner face of every pad; the pads are tilted
    by 1.6 degrees, so it overlaps them by up to 1.1 mm, inside them. In y and z it spans the pads.
    """
    corners = np.array([_box_corners(p["pos"], p["quat"], p["size"]) for p in pads])
    inner = np.sort(np.abs(corners[..., 0]), axis=1)[:, :4]  # the four corners nearest x = 0
    lo, hi = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    size = np.array([inner.max(), (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2])
    return {"size": size, "pos": np.array([0.0, (hi[1] + lo[1]) / 2, (hi[2] + lo[2]) / 2])}


def menagerie_rest_geoms(ctrl: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every geom of Menagerie's 2F-85 at rest at ``ctrl``: name -> (pos, quat) in base_mount.

    Compiled poses: a mesh geom's includes the mesh's own frame (module docstring).
    """
    m, d = _rest(ctrl)
    counts: dict = {}
    out = {}
    for g in range(m.ngeom):
        p, R = _in_mount(m, d, d.geom_xpos[g], d.geom_xmat[g])
        out[_geom_name(m, g, counts)] = (p, _quat(R))
    return out


@dataclass
class BakedGripper:
    ctrl: float
    driver_angle: float  # rad, Menagerie's right driver joint at rest
    pad_gap: float  # m, smallest distance between the left and right pads (0 when touching)
    meshes: list[tuple[str, str, np.ndarray]]  # (name, file, scale)
    materials: list[tuple[str, np.ndarray]]  # (name, rgba)
    visual: list[dict] = field(default_factory=list)  # name, mesh, material, pos, quat
    pads: list[dict] = field(default_factory=list)  # name, size, pos, quat
    body_box: dict = field(default_factory=dict)  # size, pos (axis-aligned in base_mount)
    tape: dict = field(default_factory=dict)  # size, pos: the visual-only placeholder (O35)
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # about com
    mount_face: np.ndarray = field(default_factory=lambda: np.zeros(3))  # Menagerie root
    fingertip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mount_face_mesh_min_z: float = 0.0  # lowest base_mount-mesh point, in Menagerie's root frame


def bake_closed_gripper(ctrl: float | None = None) -> BakedGripper:
    """Menagerie's 2F-85 at rest at the closed position, as one rigid body (see the module doc)."""
    import mujoco

    ctrl = closed_ctrl() if ctrl is None else float(ctrl)
    m, d = _rest(ctrl)
    counts: dict = {}
    names = [_geom_name(m, g, counts) for g in range(m.ngeom)]
    meshes = [
        (f"2f85_{m.mesh(i).name}", Path(_mesh_file(m, i)).name, m.mesh_scale[i].copy())
        for i in range(m.nmesh)
    ]
    materials = [(f"2f85_{m.material(i).name}", m.mat_rgba[i].copy()) for i in range(m.nmat)]
    out = BakedGripper(
        ctrl=ctrl,
        driver_angle=float(d.joint("right_driver_joint").qpos[0]),
        pad_gap=0.0,
        meshes=meshes,
        materials=materials,
    )
    hull = []
    corners = []
    for g in range(m.ngeom):
        p, R = _in_mount(m, d, d.geom_xpos[g], d.geom_xmat[g])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0:
            mat = int(m.geom_matid[g])
            p_file, R_file = _file_pose(m, g, p, R)
            out.visual.append(
                {
                    "name": names[g],
                    "mesh": f"2f85_{m.mesh(int(m.geom_dataid[g])).name}",
                    "material": materials[mat][0] if mat >= 0 else None,
                    "pos": p_file,
                    "quat": _quat(R_file),
                }
            )
            body = m.body(int(m.geom_bodyid[g])).name
            if body in ("base", "base_mount"):
                v = _mesh_vertices(m, int(m.geom_dataid[g]))
                hull.append(p + v @ R.T)
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and names[g].endswith(("pad1", "pad2")):
            h = m.geom_size[g].copy()
            out.pads.append({"name": names[g], "size": h, "pos": p, "quat": _quat(R)})
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corners.append(p + R @ (h * np.array([sx, sy, sz])))
    hull = np.concatenate(hull)
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    out.body_box = {"size": (hi - lo) / 2.0, "pos": (hi + lo) / 2.0}
    out.tape = _tape_box(out.pads)
    corners = np.array(corners)
    zmax = corners[:, 2].max()
    out.fingertip = corners[corners[:, 2] >= zmax - 1e-9].mean(axis=0)
    out.fingertip[2] = zmax
    root = np.zeros(3)
    out.mount_face, _ = _in_mount(m, d, root, np.eye(3))
    bm = m.body("base_mount").id
    v = _mesh_vertices(m, int(m.geom_dataid[m.body_geomadr[bm]]))
    out.mount_face_mesh_min_z = float(
        (d.geom_xpos[m.body_geomadr[bm]] + v @ d.geom_xmat[m.body_geomadr[bm]].reshape(3, 3).T)[
            :, 2
        ].min()
    )
    out.mass, out.com, out.inertia = _combined_inertia(m, d)
    left = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("left_pad1", "left_pad2")]
    right = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("right_pad1", "right_pad2")
    ]
    fromto = np.zeros(6)
    out.pad_gap = max(
        0.0, min(mujoco.mj_geomDistance(m, d, a, b, 0.1, fromto) for a in left for b in right)
    )
    return out


def _mesh_file(m, i: int) -> str:
    # MuJoCo keeps the file name in the paths buffer
    adr = int(m.mesh_pathadr[i])
    return m.paths[adr:].split(b"\x00", 1)[0].decode()


def _mesh_vertices(m, mesh_id: int) -> np.ndarray:
    a, n = int(m.mesh_vertadr[mesh_id]), int(m.mesh_vertnum[mesh_id])
    return m.mesh_vert[a : a + n].astype(np.float64)


def _combined_inertia(m, d) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia (about the COM) of all bodies, in the base_mount frame."""
    masses, coms, inertias = [], [], []
    for b in range(1, m.nbody):
        mass = float(m.body_mass[b])
        if mass <= 0.0:
            continue
        p, R = _in_mount(m, d, d.xipos[b], d.ximat[b])
        masses.append(mass)
        coms.append(p)
        inertias.append(R @ np.diag(m.body_inertia[b]) @ R.T)
    M = float(sum(masses))
    c = sum(mi * pi for mi, pi in zip(masses, coms, strict=True)) / M
    total = np.zeros((3, 3))
    for mi, pi, Ii in zip(masses, coms, inertias, strict=True):
        r = pi - c
        total += Ii + mi * (float(r @ r) * np.eye(3) - np.outer(r, r))
    return M, c, total


def baked_gripper_xml(b: BakedGripper, commit: str | None = None) -> str:
    """The baked gripper as an MJCF file (one body named ``gripper``, frame = base_mount)."""
    if commit is None:
        commit = json.loads(DEFAULT_CONFIG.read_text())["gripper"]["menagerie_commit"]["value"]
    J = b.inertia
    lines = [
        "<!-- Generated by scripts/make_twin_gripper_mjcf.py from MuJoCo Menagerie robotiq_2f85 "
        f"(commit {commit}),",
        f"     actuator at {b.ctrl:g}/255 (driver {_r(b.driver_angle)} rad), at rest, gravity off. "
        "Do not edit. -->",
        '<mujoco model="robotiq_2f85_closed">',
        '  <compiler angle="radian"/>',
        "  <asset>",
    ]
    for name, file, scale in b.meshes:
        lines.append(f'    <mesh name="{name}" file="{file}" scale="{_vec(scale)}"/>')
    for name, rgba in b.materials:
        lines.append(f'    <material name="{name}" rgba="{_vec(rgba)}"/>')
    lines += ["  </asset>", "  <worldbody>", '    <body name="gripper">']
    lines.append(
        f'      <inertial pos="{_vec(b.com)}" mass="{repr(_r(b.mass))}" fullinertia="'
        f'{_vec([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]])}"/>'
    )
    for v in b.visual:
        mat = f' material="{v["material"]}"' if v["material"] else ""
        lines.append(
            f'      <geom name="{v["name"]}" type="mesh" mesh="{v["mesh"]}"{mat} '
            f'pos="{_vec(v["pos"])}" quat="{_vec(v["quat"])}" '
            'contype="0" conaffinity="0" group="2" mass="0"/>'
        )
    lines.append(
        f'      <geom name="{TAPE_GEOM}" type="box" size="{_vec(b.tape["size"])}" '
        f'pos="{_vec(b.tape["pos"])}" contype="0" conaffinity="0" group="2" mass="0"/>'
    )
    for p in b.pads:
        lines.append(
            f'      <geom name="{p["name"]}" type="box" size="{_vec(p["size"])}" '
            f'pos="{_vec(p["pos"])}" quat="{_vec(p["quat"])}" group="3" mass="0"/>'
        )
    bb = b.body_box
    lines.append(
        f'      <geom name="{ADDED_PREFIX}body_box" type="box" size="{_vec(bb["size"])}" '
        f'pos="{_vec(bb["pos"])}" group="3" mass="0"/>'
    )
    lines.append(
        f'      <site name="{ADDED_PREFIX}mount_face" pos="{_vec(b.mount_face)}" size="0.004"/>'
    )
    lines.append(
        f'      <site name="{ADDED_PREFIX}fingertip" pos="{_vec(b.fingertip)}" size="0.003"/>'
    )
    lines += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


def mesh_assets() -> dict[str, bytes]:
    """File name -> bytes of the Menagerie meshes, for ``MjModel.from_xml_string(..., assets=)``."""
    return {p.name: p.read_bytes() for p in sorted((MENAGERIE_DIR / "assets").glob("*.stl"))}


def finger_axis_angle(ctrl: float | None = None) -> float:
    """Angle [rad] of the line joining the two pads about base_mount's z (0: along x)."""
    rest = menagerie_rest_geoms(closed_ctrl() if ctrl is None else ctrl)
    d = rest["left_pad1"][0] - rest["right_pad1"][0]
    return math.atan2(d[1], d[0])
