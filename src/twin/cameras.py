"""The three physical cameras as pinhole cameras (milestone T4, WP 3.1; ``wp31_cameras_spec.md``).

View naming (resolved by reading, 17 Nov): main = d405_0_rgb, wrist = d435_rgb, side/extra =
d405_1_rgb (cosmos_framework camera_layout.py CLOSE_DESKTOP_* layouts, consistent with the
production config comment). The plan's "main = d435_rgb" is wrong. The terminal-goal reward
remaps these names again, so the twin keys views by the physical camera name below and never by
"main" / "wrist" / "extra".

Every number of the three cameras is in ``configs/twin_cameras.json`` (value, unit, source, open
item per entry), and **every one is a labelled placeholder** (O28). The cameras were never
calibrated (lab, 5 Dec), and the intrinsics are requested. The placeholders serve synthetic tests
only; WP 3.3 fits the extrinsics (and the intrinsics if the lab's do not arrive). No placeholder is
used for any result on real data.

Conventions:

- A camera frame C has OpenCV axes (x right, y down, z forward); ``T_WC`` maps C into the world
  W (= the robot base B, V4). Pixel centres are at integer coordinates (OpenCV), so the centre of
  a 640 x 480 image is (319.5, 239.5).
- MuJoCo cameras look along -z with y up: R_W,mujoco = R_WC diag(1, -1, -1).
- MuJoCo 4.0.1's intrinsic camera attributes: ``focalpixel`` (fx fy), ``resolution`` (W H),
  ``sensorsize`` (required; only its ratio to the resolution matters) and ``principalpixel``.
  ``principalpixel`` is an offset from the image centre, and both of its components have the
  opposite sign of OpenCV's: cx = (W - 1)/2 - px, cy = (H - 1)/2 - py. This was found by a probe
  (9 Dec) and is tested by C1 with an off-centre camera.
- A fixed camera has ``T_WC``, from a look-at (position, target, up) in the config. An attached
  camera (the wrist D435) has the body it moves with (``wrist_3_link``) and ``T_EC``, the camera
  in the TCP frame E (the repo's E: ``twin.robot.fk`` gives T_BE), also from a look-at, in E.
  Its MuJoCo camera sits in the body at T_body,E T_EC, where T_body,E is the TCP offset
  (d6 + 0.18 m along z). ``camera_pose_world`` gives T_WC = T_W,body(q) T_body,E T_EC.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twin.robot import TCP_OFFSET, UR5_DH
from twin.transforms import make_T, matrix_to_quat

PHYSICAL_CAMERAS = ("d405_0_rgb", "d405_1_rgb", "d435_rgb")  # dataset key suffixes
DATASET_IMAGE_SIZE = (480, 640)  # (H, W) of the recorded views
LOOP_IMAGE_SIZE = (192, 320)  # (H, W) per view in the RL loop
DEFAULT_CAMERA_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "twin_cameras.json"
ATTACH_BODY = "wrist_3_link"  # the only body an attached camera may ride on (T_body,E is known)
CV_TO_MUJOCO = np.diag([1.0, -1.0, -1.0])
SENSOR_PIXEL_PITCH = 1e-6  # m; MuJoCo needs a sensor size, only its ratio to the resolution matters
ALLOWED_SOURCES = ("placeholder", "data", "decision")
FIT_SOURCE = re.compile(r"^WP \d+\.\d+ fit, \d{4}-\d{2}-\d{2}, \d+ frames$")  # a fitted value
_UNITS = ("px", "m", "1", "")


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics in the OpenCV convention (x right, y down, z forward)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def resized(self, height: int, width: int) -> CameraIntrinsics:
        """Intrinsics after a plain resize (no crop). 480x640 -> 192x320 is NOT aspect-preserving
        (0.4 vs 0.5); check how the env resizes before relying on this."""
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(
            self.fx * sx,
            self.fy * sy,
            (self.cx + 0.5) * sx - 0.5,
            (self.cy + 0.5) * sy - 0.5,
            width,
            height,
        )


@dataclass(frozen=True, eq=False)
class Camera:
    """One physical camera: fixed (``T_WC``) or attached to a body (``body``, ``T_EC``).

    ``name`` is one of ``PHYSICAL_CAMERAS`` (also the MJCF camera's name). Fixed: ``T_WC`` (4, 4),
    camera (OpenCV axes) in W. Attached: ``body`` (``ATTACH_BODY``) and ``T_EC`` (4, 4), the
    camera in the TCP frame E. Exactly one of the two is given.
    """

    name: str
    intrinsics: CameraIntrinsics
    T_WC: np.ndarray | None = None
    body: str | None = None
    T_EC: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.name not in PHYSICAL_CAMERAS:
            raise ValueError(f"camera {self.name!r} is not one of {PHYSICAL_CAMERAS}")
        fixed = self.T_WC is not None
        attached = self.body is not None or self.T_EC is not None
        if fixed == attached:
            raise ValueError(f"camera {self.name}: give either T_WC or (body, T_EC)")
        if attached and (self.body != ATTACH_BODY or self.T_EC is None):
            raise ValueError(f"camera {self.name}: attached cameras ride on {ATTACH_BODY!r}")

    @property
    def attached(self) -> bool:
        return self.body is not None


def look_at(position, target, up) -> np.ndarray:
    """``T_WC`` of a camera at ``position`` looking at ``target``, image up along ``up``.

    OpenCV axes: z from position to target, x = z x up (right), y = z x x (down).
    """
    p = np.asarray(position, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - p
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    n = np.linalg.norm(x)
    if n < 1e-9:
        raise ValueError("look_at: up is parallel to the viewing direction")
    x /= n
    return make_T(np.column_stack([x, np.cross(z, x), z]), p)


def tcp_in_body() -> np.ndarray:
    """T_body,E: the TCP frame E in ``wrist_3_link`` (the flange at d6, then ``TCP_OFFSET``)."""
    a6, d6, alpha6 = UR5_DH[-1]
    assert a6 == 0.0 and alpha6 == 0.0, "F_6 must be a pure z translation"
    tx, ty, tz = TCP_OFFSET
    return make_T(np.eye(3), np.array([tx, ty, d6 + tz]))


def camera_in_body(camera: Camera) -> np.ndarray:
    """T_body,C of an attached camera: T_body,E T_EC."""
    if not camera.attached:
        raise ValueError(f"camera {camera.name} is fixed; use camera.T_WC")
    return tcp_in_body() @ camera.T_EC


def _v(xs) -> str:
    return " ".join(repr(float(x)) for x in np.ravel(xs))


def camera_mjcf(camera: Camera) -> ET.Element:
    """A MuJoCo ``<camera>`` with the exact pinhole K (fx, fy, cx, cy, W, H).

    A fixed camera goes into ``<worldbody>`` at ``T_WC``; an attached camera goes into its body
    (``ATTACH_BODY``) at ``camera_in_body``. The axes are converted (``CV_TO_MUJOCO``), and the
    principal point is written as MuJoCo's ``principalpixel`` (module docstring).
    """
    k = camera.intrinsics
    T = camera_in_body(camera) if camera.attached else camera.T_WC
    R = T[:3, :3] @ CV_TO_MUJOCO
    return ET.Element(
        "camera",
        name=camera.name,
        pos=_v(T[:3, 3]),
        quat=_v(matrix_to_quat(R)),
        focalpixel=_v([k.fx, k.fy]),
        principalpixel=_v([(k.width - 1) / 2 - k.cx, (k.height - 1) / 2 - k.cy]),
        resolution=f"{int(k.width)} {int(k.height)}",
        sensorsize=_v([k.width * SENSOR_PIXEL_PITCH, k.height * SENSOR_PIXEL_PITCH]),
    )


def camera_pose_world(camera: Camera, data) -> np.ndarray:
    """``T_WC`` (4, 4) of ``camera`` in the state held by ``data`` (a ``mujoco.MjData``).

    Fixed: ``camera.T_WC``. Attached: T_W,body(q) T_body,E T_EC, with the body's pose read from
    ``data`` (``xpos``, ``xmat``; call ``mj_forward`` or ``mj_kinematics`` first).
    """
    if not camera.attached:
        return np.array(camera.T_WC, dtype=np.float64)
    b = data.body(camera.body)
    return make_T(np.asarray(b.xmat).reshape(3, 3), np.asarray(b.xpos)) @ camera_in_body(camera)


def project(K: np.ndarray, T_WC: np.ndarray, p_W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points ``(N, 3)`` to pixels ``(N, 2)``; also returns depth ``(N,)``.

    OpenCV pinhole, pixel centres at integer coordinates; the reference for the rendered cameras
    (C1, C2).
    """
    p_W = np.atleast_2d(np.asarray(p_W, dtype=np.float64))
    R, t = T_WC[:3, :3], T_WC[:3, 3]
    p_C = (p_W - t) @ R  # R^T (p - t), row-vector form
    z = p_C[:, 2]
    uv = (p_C @ K.T)[:, :2] / z[:, None]
    return uv, z


# --- the camera config --------------------------------------------------------------------------


def _check_config(raw: dict) -> None:
    for name in PHYSICAL_CAMERAS:
        if name not in raw:
            raise ValueError(f"camera config: no entry for {name}")
        for key, leaf in raw[name].items():
            missing = {"value", "unit", "source", "item"} - set(leaf)
            if missing:
                raise ValueError(f"{name}.{key}: missing {sorted(missing)}")
            if leaf["source"] not in ALLOWED_SOURCES and not FIT_SOURCE.match(leaf["source"]):
                raise ValueError(f"{name}.{key}: unknown source {leaf['source']!r}")
            if leaf["unit"] not in _UNITS:
                raise ValueError(f"{name}.{key}: unknown unit {leaf['unit']!r}")


def load_cameras(path: Path | str = DEFAULT_CAMERA_CONFIG) -> dict[str, Camera]:
    """The three physical cameras from the config: name -> ``Camera`` (placeholders, O28)."""
    raw = json.loads(Path(path).read_text())
    _check_config(raw)
    out = {}
    for name in PHYSICAL_CAMERAS:
        e = raw[name]
        v = {key: leaf["value"] for key, leaf in e.items()}
        k = CameraIntrinsics(
            float(v["fx"]),
            float(v["fy"]),
            float(v["cx"]),
            float(v["cy"]),
            int(v["width"]),
            int(v["height"]),
        )
        pose = look_at(v["position"], v["target"], v["up"])
        if v["mount"] == "fixed":
            out[name] = Camera(name, k, T_WC=pose)
        elif v["mount"] == "attached":
            out[name] = Camera(name, k, body=v["body"], T_EC=pose)
        else:
            raise ValueError(f"{name}.mount: {v['mount']!r} (fixed or attached)")
    return out
