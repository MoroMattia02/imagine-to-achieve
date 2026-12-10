"""The laptop scene and its physics (milestone T3, WP 2.3; ``docs/thesis/wp23_scene_spec.md``).

A MuJoCo scene in the UR5 base frame B (= W, V4): a static table, the ThinkPad T430 (base on a
free joint, lid on a hinge with dry friction), the UR5 from ``twin.robot.ur5_mjcf_xml`` and the
Robotiq 2F-85 baked closed (``twin.gripper``, ``mode="fixed_closed"``). Every number comes from
``configs/twin_laptop_scene.json`` (value, unit, source, open item) or from a generated asset;
nothing numeric in ``LaptopScene.mjcf_xml`` is written by hand. Swapping the config is the only
change when the lab answers (O2, O27, O31).

Laptop frame L (body ``laptop_base``): origin at the middle of the base's rear bottom edge, x
forward (hinge -> front, ``forward_yaw`` in B), y along the hinge, z up. The battery capsule
along the rear bottom edge raises the rear: the base rests on it and on its front bottom edge,
tilted by ``base_tilt`` (beta). The lid turns about the hinge line; its angle theta is 0 when
closed (the joint's lower limit; lid-base contact is excluded, so the two never fight), and its
angle above the horizontal is theta - beta.

Simulation (spec section 2.3): the scene's servo is a near-ideal tracker. Each arm joint has a
stiff position servo (``arm_kp``) and a velocity servo (``arm_kv``) on the feed-forward velocity,
plus a large armature and gravity compensation; the controller model (lag, gains) is a separate
stage before the scene (WP 3.4/6.2). Targets are a first-order hold: over the substeps of frame t
they move linearly from the target of frame t-1 to that of frame t (reached at the end of the
frame), with the matching constant velocity. The state is read at the end of each frame.

Dry friction: MuJoCo's friction constraints are soft, so a lid held by ``frictionloss`` creeps
(59-104 mm in 5 s with the defaults, progress.md 2 Dec). ``noslip_iterations`` removes the creep
(bitwise zero) but holds 1-10 % beyond the analytic limit, so ``hold_ok`` is conservative
relative to the simulator.

Hold condition (spec section 4): with lid mass m, hinge-to-COM distance l_c and the gravity
torque tau_g(theta) = m g l_c |cos(theta - beta)|, the lid holds at every angle of the working
range [theta_low, theta0] iff frictionloss >= max tau_g over that range (``hold_requirement``).
theta_low is ``theta_hold_min`` (WP 2.3) unless psi has a positive ``theta_snap``.

Falling shut near closed (O33, WP 3.4 + 6.2, ``docs/thesis/wp34_62_spec.md`` section 0): below
``theta_snap`` a closing torque frictionloss + m g l_c (placeholder, enough to close at any
angle; ``snap_torque``) acts on the lid, applied inside the substeps as a passive generalized
force; theta_snap = 0 means no such effect and the code path is not entered, so the default psi
gives WP 2.3's rollouts bit for bit. A draw's hold condition then applies on [theta_snap, theta0].

Visuals and cameras (WP 3.1, ``docs/thesis/wp31_cameras_spec.md``): ``render.robot_visual`` picks
the robot's look. ``"mesh"`` (the default) puts the UR5 (CB-series) meshes on the DH bodies
(``twin.ur5_meshes``) and moves the capsules to a hidden geom group; ``"capsule"`` keeps the DH
capsules. Both are visual only, so the physics is bitwise the same (C7). The scene has the three
physical cameras of ``configs/twin_cameras.json`` (placeholders, O28; ``twin.cameras``), the
wrist camera inside ``wrist_3_link``, next to the hand-placed ``overview`` and ``side_approx``.
``place`` sets a state kinematically, for rendering.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from twin import cameras as tc
from twin import gripper as tg
from twin import ur5_meshes as um
from twin.robot import TCP_OFFSET, UR5_DH, ur5_mjcf_xml

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "twin_laptop_scene.json"
ALLOWED_SOURCES = (
    "PSREF",
    "WP6.3-fit",
    "Menagerie",
    "step0-eye",
    "placeholder",
    "data",
    "assumption",
    "decision",
    "numerical",
)
GRAVITY = 9.81  # m/s^2, MuJoCo's default |gravity| (the scene does not set it)
LID_AXIS = (0.0, -1.0, 0.0)  # opening turns the lid about -y_L (top edge up and back)
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
ARM_LINKS = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
)
WRIST_GEOMS = ("wrist_1_link_geom", "wrist_2_link_geom", "wrist_3_link_geom")
ROBOT_VISUALS = ("mesh", "capsule")  # render.robot_visual (WP 3.1)
# contype / conaffinity bits: table 1, laptop 2, gripper 4. Laptop geoms collide with each
# other by these bits, so the explicit lid-base <exclude> is what keeps the lid off the base.
_TABLE, _LAPTOP, _GRIPPER = 1, 2, 4
_INSTABILITY = ("mjWARN_BADQACC", "mjWARN_BADQPOS", "mjWARN_BADQVEL")

_UNITS = {
    "m": 1.0,
    "kg": 1.0,
    "s": 1.0,
    "1": 1.0,
    "Hz": 1.0,
    "N m": 1.0,
    "N m/rad": 1.0,
    "N m s/rad": 1.0,
    "kg m^2": 1.0,
    "s, 1": 1.0,
    "1, 1, m, 1, 1": 1.0,
    "deg": math.pi / 180.0,
    "1/255": 1.0 / 255.0,
    "": None,
}


# --- configuration with provenance ------------------------------------------------------------


class SceneConfig:
    """The scene config: every leaf is ``{value, unit, source, item[, note][, dist]}``.

    ``value("group.name")`` returns SI units (deg -> rad, k/255 -> fraction); strings and integer
    counts are returned as they are. The constructor checks every leaf's provenance.
    """

    def __init__(self, raw: dict, path: Path | None = None):
        self.raw = raw
        self.path = path
        for group, entries in raw.items():
            if group in ("schema_version", "name", "doc", "sources"):
                continue
            for name, leaf in entries.items():
                key = f"{group}.{name}"
                missing = {"value", "unit", "source", "item"} - set(leaf)
                if missing:
                    raise ValueError(f"{key}: missing {sorted(missing)}")
                for part in leaf["source"].split("+"):
                    if part.strip() not in ALLOWED_SOURCES:
                        raise ValueError(f"{key}: unknown source {leaf['source']!r}")
                if leaf["unit"] not in _UNITS:
                    raise ValueError(f"{key}: unknown unit {leaf['unit']!r}")

    def entry(self, key: str) -> dict:
        group, name = key.split(".")
        try:
            return self.raw[group][name]
        except KeyError:
            raise KeyError(key) from None

    def value(self, key: str):
        leaf = self.entry(key)
        v, scale = leaf["value"], _UNITS[leaf["unit"]]
        if isinstance(v, str) or scale is None:
            return v
        if isinstance(v, list):
            return np.asarray(v, dtype=np.float64) * scale
        if isinstance(v, int) and scale == 1.0:
            return v
        return float(v) * scale


def load_scene_config(path: Path | str = DEFAULT_CONFIG_PATH) -> SceneConfig:
    path = Path(path)
    return SceneConfig(json.loads(path.read_text()), path)


@dataclass(frozen=True)
class LaptopGeometry:
    """Laptop, placement and table [m, rad], from the config (PSREF T430 and placeholders)."""

    width: float
    depth: float
    closed_thickness: float
    lid_thickness: float
    lid_depth: float  # hinge axis to the lid's top edge
    hinge_setback: float  # hinge axis in front of the base's rear edge
    hinge_height: float  # hinge axis above the base's top face
    battery_radius: float
    battery_setback: float
    base_tilt: float  # beta, rear raised by the battery
    lid_angle0: float  # theta0, start angle (0 = closed)
    lid_range: tuple[float, float]
    theta_hold_min: float
    forward_yaw: float  # hinge -> front, in B
    closed_lid_tcp: tuple[float, float]
    horizontal_shift: float  # s in f = cos(theta0) + s / lid_depth
    table_z: float
    table_center: tuple[float, float]
    table_half_size: tuple[float, float, float]

    @property
    def base_thickness(self) -> float:
        return self.closed_thickness - self.lid_thickness

    @property
    def hinge_point(self) -> np.ndarray:
        """Middle of the hinge axis in the laptop frame L."""
        return np.array([self.hinge_setback, 0.0, self.base_thickness + self.hinge_height])

    @property
    def battery_z(self) -> float:
        """Height of the battery capsule's axis in L, so that the base rests tilted by beta."""
        b, r = self.base_tilt, self.battery_radius
        return r / math.cos(b) - (self.depth - self.battery_setback) * math.tan(b)

    @classmethod
    def from_config(cls, cfg: SceneConfig) -> LaptopGeometry:
        v = cfg.value
        return cls(
            width=v("laptop.width"),
            depth=v("laptop.depth"),
            closed_thickness=v("laptop.closed_thickness"),
            lid_thickness=v("laptop.lid_thickness"),
            lid_depth=v("laptop.lid_depth"),
            hinge_setback=v("laptop.hinge_setback"),
            hinge_height=v("laptop.hinge_height"),
            battery_radius=v("laptop.battery_radius"),
            battery_setback=v("laptop.battery_setback"),
            base_tilt=v("laptop.base_tilt"),
            lid_angle0=v("laptop.lid_angle0"),
            lid_range=tuple(v("laptop.lid_range")),
            theta_hold_min=v("laptop.theta_hold_min"),
            forward_yaw=v("placement.forward_yaw"),
            closed_lid_tcp=tuple(v("placement.closed_lid_tcp")),
            horizontal_shift=v("placement.horizontal_shift"),
            table_z=v("placement.table_z"),
            table_center=tuple(v("table.center")),
            table_half_size=tuple(v("table.half_size")),
        )


@dataclass(frozen=True)
class PhysicsParams:
    """One element psi of the parameter belief (spec section 4; guide section 4).

    ``hinge_frictionloss`` must reach ``hold_requirement`` or the lid falls without the robot
    (``hold_ok``). ``theta_snap`` (O33, WP 3.4 + 6.2): below it the lid falls shut
    (``snap_torque``); 0 means no such effect (the default). The controller (delay and gains) is
    not part of the scene: it is the stage before it (``twin.controller``, WP 3.4 + 6.2), so the
    former ``controller_lag_frames`` field is gone.
    """

    hinge_frictionloss: float  # N m
    hinge_damping: float  # N m s/rad
    lid_mass: float  # kg
    lid_com_fraction: float  # COM distance from the hinge / lid_depth
    base_mass: float  # kg
    mu_finger_lid: float
    mu_base_table: float
    theta_snap: float = 0.0  # rad; below it the lid falls shut (O33); 0 = no such effect

    @classmethod
    def from_config(cls, cfg: SceneConfig, geometry: LaptopGeometry) -> PhysicsParams:
        """Default psi: frictionloss = ``physics.hinge_frictionloss_factor`` x the requirement.

        The requirement is on [theta_hold_min, theta0] (WP 2.3); ``physics.theta_snap`` is 0.
        """
        m, c = cfg.value("laptop.lid_mass"), cfg.value("laptop.lid_com_fraction")
        theta_snap = cfg.value("physics.theta_snap")
        return cls(
            hinge_frictionloss=cfg.value("physics.hinge_frictionloss_factor")
            * hold_requirement(geometry, m, c, theta_low=hold_range_low(geometry, theta_snap)),
            hinge_damping=cfg.value("physics.hinge_damping"),
            lid_mass=m,
            lid_com_fraction=c,
            base_mass=cfg.value("laptop.base_mass"),
            mu_finger_lid=cfg.value("physics.mu_finger_lid"),
            mu_base_table=cfg.value("physics.mu_base_table"),
            theta_snap=theta_snap,
        )


@dataclass(frozen=True)
class NumericalSettings:
    """Simulator settings chosen for the acceptance criteria; not part of psi."""

    frame_rate: float
    substeps: int
    integrator: str
    cone: str
    impratio: float
    noslip_iterations: int
    noslip_tolerance: float
    contact_solref: tuple[float, ...]
    contact_solimp: tuple[float, ...]
    friction_torsional: float
    friction_rolling: float
    hinge_armature: float
    arm_armature: float
    arm_kp: float
    arm_kv: float
    settle_time: float
    reset_drop: float

    @property
    def timestep(self) -> float:
        return 1.0 / (self.frame_rate * self.substeps)

    @classmethod
    def from_config(cls, cfg: SceneConfig) -> NumericalSettings:
        v = cfg.value
        return cls(
            frame_rate=v("numerical.frame_rate"),
            substeps=int(v("numerical.substeps")),
            integrator=v("numerical.integrator"),
            cone=v("numerical.cone"),
            impratio=v("numerical.impratio"),
            noslip_iterations=int(v("numerical.noslip_iterations")),
            noslip_tolerance=v("numerical.noslip_tolerance"),
            contact_solref=tuple(v("numerical.contact_solref")),
            contact_solimp=tuple(v("numerical.contact_solimp")),
            friction_torsional=v("numerical.friction_torsional"),
            friction_rolling=v("numerical.friction_rolling"),
            hinge_armature=v("numerical.hinge_armature"),
            arm_armature=v("numerical.arm_armature"),
            arm_kp=v("numerical.arm_kp"),
            arm_kv=v("numerical.arm_kv"),
            settle_time=v("numerical.settle_time"),
            reset_drop=v("numerical.reset_drop"),
        )


@dataclass(frozen=True)
class GripperModel:
    """The gripper of the scene (spec section 2.2; O27).

    ``mode="fixed_closed"``: the 2F-85 baked closed, one rigid body. The real fingers are taped
    shut, so a commanded opening has no physical effect here either; ``commanded_open`` flags the
    commanded values outside the closed band ``[band_low, 1]`` (Ctrl-World receives the same
    command and may imagine the fingers opening). ``mode="parallel"`` waits on O27.
    """

    mode: str
    closed_value: float  # measured closed position (k/255)
    band_low: float  # lowest commanded or measured value of the demos (k/255)
    tip_offset: float  # m, lowest fingertip point below the TCP along the tool z axis
    yaw_about_tool: float  # rad, finger axis (gripper x) about the tool z axis

    @classmethod
    def from_config(cls, cfg: SceneConfig) -> GripperModel:
        return cls(
            mode=cfg.value("gripper.mode"),
            closed_value=cfg.value("gripper.closed_position"),
            band_low=cfg.value("gripper.closed_band_low"),
            tip_offset=cfg.value("gripper.tip_offset"),
            yaw_about_tool=cfg.value("gripper.yaw_about_tool"),
        )

    def commanded_open(self, g: np.ndarray) -> np.ndarray:
        """True where the commanded value leaves the closed band ``[band_low, 1]``."""
        g = np.asarray(g, dtype=np.float64)
        return (g < self.band_low) | (g > 1.0)

    def opening(self, g: np.ndarray) -> np.ndarray:
        """Finger gap [m]: always 0 offset from the baked pose in ``fixed_closed``."""
        if self.mode != "fixed_closed":
            raise NotImplementedError(
                f"gripper mode {self.mode!r}: only 'fixed_closed' exists; a moving-finger "
                "gripper waits on the gripper model and finger geometry (O27)"
            )
        return np.zeros_like(np.asarray(g, dtype=np.float64))


# --- hold condition, placement ------------------------------------------------------------------


def hold_range_low(geometry: LaptopGeometry, theta_snap: float) -> float:
    """Lower end of the angle range where the lid must hold [rad].

    ``theta_snap`` when it is positive (O33: below it the lid falls shut, so it need not hold
    there); otherwise WP 2.3's ``theta_hold_min``, so the default psi (theta_snap = 0) keeps WP
    2.3's hold requirement and prior bit for bit (your decision of 4 Dec).
    """
    return theta_snap if theta_snap > 0.0 else geometry.theta_hold_min


def hold_requirement(
    geometry: LaptopGeometry,
    lid_mass: float,
    lid_com_fraction: float,
    *,
    theta_low: float | None = None,
) -> float:
    """max over theta in [theta_low, theta0] of m g l_c |cos(theta - beta)| [N m].

    ``theta_low`` defaults to ``geometry.theta_hold_min`` (WP 2.3); a psi with a positive
    ``theta_snap`` uses ``hold_range_low(geometry, theta_snap)``.
    """
    low = geometry.theta_hold_min if theta_low is None else theta_low
    lo = low - geometry.base_tilt
    hi = geometry.lid_angle0 - geometry.base_tilt
    cands = [lo, hi] + [
        k * math.pi for k in range(math.ceil(lo / math.pi), math.floor(hi / math.pi) + 1)
    ]
    lc = lid_com_fraction * geometry.lid_depth
    return lid_mass * GRAVITY * lc * max(abs(math.cos(a)) for a in cands)


def hold_ok(geometry: LaptopGeometry, params: PhysicsParams) -> bool:
    """The analytic hold test: frictionloss >= ``hold_requirement`` (conservative vs MuJoCo).

    On [``hold_range_low(geometry, params.theta_snap)``, theta0]: [theta_snap, theta0] for a psi
    that falls shut below theta_snap, WP 2.3's [theta_hold_min, theta0] otherwise.
    """
    req = hold_requirement(
        geometry,
        params.lid_mass,
        params.lid_com_fraction,
        theta_low=hold_range_low(geometry, params.theta_snap),
    )
    return params.hinge_frictionloss >= req


def snap_torque(geometry: LaptopGeometry, params: PhysicsParams) -> float:
    """Closing torque below ``theta_snap`` [N m]: frictionloss + m g l_c (O33, placeholder).

    It beats the hinge friction by the largest gravity torque the lid can have, so the lid
    closes from any angle below theta_snap (a magnet, spring or detent; whether the T430 has one
    is a lab question).
    """
    lc = params.lid_com_fraction * geometry.lid_depth
    return params.hinge_frictionloss + params.lid_mass * GRAVITY * lc


def placement_fraction(geometry: LaptopGeometry) -> float:
    """f = cos(theta0) + s / L: the closed-lid TCP point lies at f L from the hinge (2 Dec)."""
    return math.cos(geometry.lid_angle0) + geometry.horizontal_shift / geometry.lid_depth


def hinge_xy_from_tcp(tcp_xy, forward_yaw: float, geometry: LaptopGeometry) -> np.ndarray:
    """Hinge-axis middle (xy in B) for a closed-lid TCP point on the lid's centre line at f L."""
    u = np.array([math.cos(forward_yaw), math.sin(forward_yaw)])
    along = placement_fraction(geometry) * geometry.lid_depth * math.cos(geometry.base_tilt)
    return np.asarray(tcp_xy, dtype=np.float64) - along * u


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _axis_rot(axis, a: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def laptop_base_pose(geometry: LaptopGeometry, hinge_xy, yaw: float, drop: float = 0.0):
    """(R, p) of frame L in B: tilted by beta, hinge middle at ``hinge_xy``, ``drop`` up."""
    R = _rz(yaw) @ _ry(geometry.base_tilt)
    p = np.zeros(3)
    p[:2] = np.asarray(hinge_xy) - (R @ geometry.hinge_point)[:2]
    p[2] = geometry.table_z + drop - (R @ np.array([geometry.depth, 0.0, 0.0]))[2]
    return R, p


def lid_point(geometry: LaptopGeometry, hinge_xy, yaw: float, theta: float, x_lid) -> np.ndarray:
    """A point of the lid frame (x from the hinge along the lid, z out of the outer face), in B."""
    R, p = laptop_base_pose(geometry, hinge_xy, yaw)
    R_lid = R @ _axis_rot(LID_AXIS, theta)
    return p + R @ geometry.hinge_point + R_lid @ np.asarray(x_lid, dtype=np.float64)


# --- state and rollout --------------------------------------------------------------------------


@dataclass
class SceneState:
    """Scene state x = (p_x, p_y, yaw, theta) in W (= B), plus the robot joints.

    ``laptop_xy`` is the middle of the hinge axis projected on the table; ``laptop_yaw`` the
    forward axis (hinge -> front); ``lid_angle`` 0 = closed.
    """

    laptop_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))  # m
    laptop_yaw: float = 0.0  # rad
    lid_angle: float = 0.0  # rad, 0 = closed
    q: np.ndarray = field(default_factory=lambda: np.zeros(6))  # arm joints [rad]
    gripper: float = 1.0  # last commanded gripper value (k/255)


@dataclass
class ChunkRollout:
    """One chunk of physics, one entry per 30 Hz frame (state at the end of the frame)."""

    states: list[SceneState]
    lid_angle: np.ndarray  # (H,) rad
    contact_finger_lid: np.ndarray  # (H,) bool, any substep of the frame
    max_penetration: np.ndarray  # (H,) m, largest contact penetration in the frame
    base_pose: np.ndarray  # (H, 3) hinge middle x, y [m] and yaw [rad]
    finger_table_contact: np.ndarray  # (H,) bool
    gripper_commanded_open: np.ndarray  # (H,) bool: the command left the closed band
    wall_time_s: float
    qpos: np.ndarray  # (H, nq)
    qvel: np.ndarray  # (H, nv)
    tcp: np.ndarray  # (H, 3) TCP site position in B
    gripper_geoms: np.ndarray  # (H, k, 3) gripper collision-geom positions (finger geometry)
    contact_s: (
        np.ndarray
    )  # (H,) m, finger-lid contact distance from the hinge along the lid (NaN: none)
    lid_base_contact: np.ndarray  # (H,) bool, must stay False (the exclude)
    max_lid_speed: np.ndarray  # (H,) rad/s over the substeps
    max_base_speed: np.ndarray  # (H,) m/s over the substeps
    finger_lid_force: np.ndarray  # (H,) N, largest summed normal force of the finger-lid contacts
    first_contact_to_top_edge: float  # m, first finger-lid contact point to the lid's top edge
    instability_warnings: int  # MuJoCo BADQACC/BADQPOS/BADQVEL warnings during the chunk
    snap_active: np.ndarray  # (H,) bool: the theta_snap closing torque acted in some substep


# --- the scene ----------------------------------------------------------------------------------


def _v(xs) -> str:
    return " ".join(repr(float(x)) for x in np.ravel(xs))


def _quat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def _box_inertia(mass: float, full) -> np.ndarray:
    a, b, c = full
    return mass / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])


class LaptopScene:
    """MuJoCo scene: UR5 + 2F-85 (baked closed) + ThinkPad T430 + table, driven by joint targets."""

    def __init__(
        self,
        config: SceneConfig | None = None,
        params: PhysicsParams | None = None,
        *,
        geometry: LaptopGeometry | None = None,
        gripper: GripperModel | None = None,
        numerical: NumericalSettings | None = None,
        T_WB: np.ndarray | None = None,
        cameras: dict[str, tc.Camera] | None = None,
    ):
        """Build the scene from the config (``load_scene_config()`` when None).

        ``cameras``: the physical cameras (``twin.cameras.load_cameras()`` when None); fixed ones
        go into the world, attached ones into their body. ``render.robot_visual`` in the config
        picks mesh or capsule visuals (WP 3.1).
        """
        import mujoco

        self._mj = mujoco
        self.config = load_scene_config() if config is None else config
        self.geometry = LaptopGeometry.from_config(self.config) if geometry is None else geometry
        self.gripper = GripperModel.from_config(self.config) if gripper is None else gripper
        if self.gripper.mode != "fixed_closed":
            self.gripper.opening(np.zeros(1))  # raises NotImplementedError (O27)
        self.numerical = (
            NumericalSettings.from_config(self.config) if numerical is None else numerical
        )
        self.params = (
            PhysicsParams.from_config(self.config, self.geometry) if params is None else params
        )
        self.T_WB = np.eye(4) if T_WB is None else np.asarray(T_WB, dtype=np.float64)
        self.cameras = tc.load_cameras() if cameras is None else dict(cameras)
        self.robot_visual = self.config.value("render.robot_visual")
        if self.robot_visual not in ROBOT_VISUALS:
            raise ValueError(f"render.robot_visual: {self.robot_visual!r} (one of {ROBOT_VISUALS})")
        self.assets = tg.mesh_assets()  # every file the MJCF loads, for from_xml_string
        if self.robot_visual == "mesh":
            self.assets.update(um.mesh_assets())
        self._asset = ET.parse(tg.BAKED_ASSET_PATH).getroot()
        self._xml = self._build_xml()
        self.model = mujoco.MjModel.from_xml_string(self._xml, assets=self.assets)
        self.data = mujoco.MjData(self.model)
        self._kin = mujoco.MjData(self.model)
        self._index()
        self._q_prev = np.zeros(6)
        self._gripper_last = 1.0
        self._snap_torque = snap_torque(self.geometry, self.params)

    # -- model ----------------------------------------------------------------------------------

    @property
    def gripper_mount_offset(self) -> float:
        """Flange to the gripper's mount face [m]: the lowest fingertip is at TCP + tip offset."""
        sites = {
            s.get("name"): np.array([float(x) for x in s.get("pos").split()])
            for s in self._asset.iter("site")
        }
        tip = sites["gripper_fingertip"][2] - sites["gripper_mount_face"][2]
        return TCP_OFFSET[2] + self.gripper.tip_offset - tip

    def mjcf_xml(self) -> str:
        """The scene MJCF (numbers from the config, the UR5 generator and the baked gripper)."""
        return self._xml

    def _build_xml(self) -> str:
        g, n, p, cfg = self.geometry, self.numerical, self.params, self.config
        friction = lambda mu: _v([mu, n.friction_torsional, n.friction_rolling])  # noqa: E731
        contact = {"solref": _v(n.contact_solref), "solimp": _v(n.contact_solimp)}
        root = ET.Element("mujoco", model="laptop_scene")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        opt = ET.SubElement(
            root,
            "option",
            timestep=repr(n.timestep),
            integrator=n.integrator,
            cone=n.cone,
            impratio=repr(n.impratio),
            noslip_iterations=str(n.noslip_iterations),
            noslip_tolerance=repr(n.noslip_tolerance),
        )
        ET.SubElement(opt, "flag", filterparent="disable")
        asset = ET.SubElement(root, "asset")
        for el in self._asset.find("asset"):
            asset.append(copy.deepcopy(el))
        if self.robot_visual == "mesh":
            for el in um.asset_elements():
                asset.append(el)
        world = ET.SubElement(root, "worldbody")
        # table: static box, top at table_z
        hx, hy, hz = g.table_half_size
        ET.SubElement(
            world,
            "geom",
            name="table",
            type="box",
            size=_v([hx, hy, hz]),
            pos=_v([g.table_center[0], g.table_center[1], g.table_z - hz]),
            contype=str(_TABLE),
            conaffinity="0",
            priority="0",
            friction=friction(p.mu_base_table),
            rgba=_v(cfg.value("render.table_rgba")),
            **contact,
        )
        for name in ("overview", "side_approx"):
            ET.SubElement(
                world,
                "camera",
                name=name,
                mode="targetbody",
                target="laptop_base",
                pos=_v(cfg.value(f"cameras.{name}")),
            )
        for cam in self.cameras.values():  # the physical cameras (WP 3.1; placeholders, O28)
            if not cam.attached:
                world.append(tc.camera_mjcf(cam))
        world.append(self._robot_xml())
        world.append(self._laptop_xml())
        ct = ET.SubElement(root, "contact")
        ET.SubElement(ct, "exclude", body1="laptop_base", body2="laptop_lid")
        act = ET.SubElement(root, "actuator")
        for j in ARM_JOINTS:
            ET.SubElement(act, "position", name=f"servo_{j}", joint=j, kp=repr(n.arm_kp))
        for j in ARM_JOINTS:
            ET.SubElement(act, "velocity", name=f"ff_{j}", joint=j, kv=repr(n.arm_kv))
        ET.indent(root, space=" ")
        return ET.tostring(root, encoding="unicode") + "\n"

    def _robot_xml(self) -> ET.Element:
        n, p = self.numerical, self.params
        ur5 = ET.fromstring(ur5_mjcf_xml())
        base = ur5.find("worldbody/body")
        base.set("pos", _v(self.T_WB[:3, 3]))
        base.set("quat", _v(_quat(self.T_WB[:3, :3])))
        for b in base.iter("body"):
            if b.get("name") in ARM_LINKS:
                b.set("gravcomp", "1")
        mesh = self.robot_visual == "mesh"
        for geom in base.iter("geom"):  # arm links: visual only
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("group", str(um.HIDDEN_GROUP) if mesh else "1")
        if mesh:  # WP 3.1: UR5 meshes on the DH bodies, capsules hidden (they keep the masses)
            um.add_mesh_visuals(base, self.config.value("render.ur5_mesh_rgba"))
        for j in base.iter("joint"):
            j.set("armature", repr(n.arm_armature))
        wrist3 = next(b for b in base.iter("body") if b.get("name") == "wrist_3_link")
        grip = copy.deepcopy(self._asset.find("worldbody/body"))
        d6 = UR5_DH[-1][1]
        R = _rz(self.gripper.yaw_about_tool)
        sites = {
            s.get("name"): np.array([float(x) for x in s.get("pos").split()])
            for s in grip.iter("site")
        }
        pos = np.array([0.0, 0.0, d6 + self.gripper_mount_offset]) - R @ sites["gripper_mount_face"]
        grip.set("pos", _v(pos))
        grip.set("quat", _v(_quat(R)))
        grip.set("gravcomp", "1")
        rgba = self.config.value
        for geom in grip.iter("geom"):
            if geom.get("name") == tg.TAPE_GEOM:  # visual-only placeholder (O35)
                geom.set("rgba", _v(rgba("gripper.tape_rgba")))
            if geom.get("contype") == "0":
                continue
            geom.set("contype", str(_GRIPPER))
            geom.set("conaffinity", str(_TABLE | _LAPTOP))
            geom.set("priority", "2")
            geom.set("friction", _v([p.mu_finger_lid, n.friction_torsional, n.friction_rolling]))
            geom.set("solref", _v(n.contact_solref))
            geom.set("solimp", _v(n.contact_solimp))
            key = (
                "render.gripper_box_rgba"
                if geom.get("name").startswith(tg.ADDED_PREFIX)
                else "render.pad_rgba"
            )
            geom.set("rgba", _v(rgba(key)))
        wrist3.append(grip)
        for cam in self.cameras.values():  # the wrist camera moves with wrist_3_link (WP 3.1)
            if cam.attached:
                wrist3.append(tc.camera_mjcf(cam))
        return base

    def _laptop_xml(self) -> ET.Element:
        g, n, p, v = self.geometry, self.numerical, self.params, self.config.value
        R, pos = laptop_base_pose(
            g, hinge_xy_from_tcp(g.closed_lid_tcp, g.forward_yaw, g), g.forward_yaw
        )
        common = {
            "contype": str(_LAPTOP),
            "conaffinity": str(_TABLE | _LAPTOP),
            "priority": "1",
            "friction": _v([p.mu_base_table, n.friction_torsional, n.friction_rolling]),
            "solref": _v(n.contact_solref),
            "solimp": _v(n.contact_solimp),
            "mass": "0",
        }
        tb = g.base_thickness
        base = ET.Element("body", name="laptop_base", pos=_v(pos), quat=_v(_quat(R)))
        ET.SubElement(base, "freejoint", name="laptop_free")
        full = (g.depth, g.width, tb)
        ET.SubElement(
            base,
            "inertial",
            pos=_v([g.depth / 2, 0.0, tb / 2]),
            mass=repr(p.base_mass),
            diaginertia=_v(_box_inertia(p.base_mass, full)),
        )
        ET.SubElement(
            base,
            "geom",
            name="laptop_base_box",
            type="box",
            pos=_v([g.depth / 2, 0.0, tb / 2]),
            size=_v([g.depth / 2, g.width / 2, tb / 2]),
            rgba=_v(v("render.laptop_rgba")),
            **common,
        )
        half = g.width / 2 - g.battery_radius
        ET.SubElement(
            base,
            "geom",
            name="laptop_battery",
            type="capsule",
            size=repr(g.battery_radius),
            fromto=_v(
                [g.battery_setback, -half, g.battery_z, g.battery_setback, half, g.battery_z]
            ),
            rgba=_v(v("render.battery_rgba")),
            **common,
        )
        ET.SubElement(base, "site", name="laptop_front_corner", pos=_v([g.depth, g.width / 2, 0.0]))
        lid = ET.SubElement(base, "body", name="laptop_lid", pos=_v(g.hinge_point))
        ET.SubElement(
            lid,
            "joint",
            name="lid_hinge",
            type="hinge",
            axis=_v(LID_AXIS),
            range=_v(g.lid_range),
            frictionloss=repr(p.hinge_frictionloss),
            damping=repr(p.hinge_damping),
            armature=repr(n.hinge_armature),
        )
        L, t = g.lid_depth, g.lid_thickness
        ET.SubElement(
            lid,
            "inertial",
            pos=_v([p.lid_com_fraction * L, 0.0, t / 2]),
            mass=repr(p.lid_mass),
            diaginertia=_v(_box_inertia(p.lid_mass, (L, g.width, t))),
        )
        ET.SubElement(
            lid,
            "geom",
            name="laptop_lid_box",
            type="box",
            pos=_v([L / 2, 0.0, t / 2]),
            size=_v([L / 2, g.width / 2, t / 2]),
            rgba=_v(v("render.laptop_rgba")),
            **common,
        )
        ET.SubElement(lid, "site", name="lid_top_edge", pos=_v([L, 0.0, t]))
        return base

    def _index(self) -> None:
        mj, m = self._mj, self.model
        self._arm_q = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS])
        self._arm_v = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM_JOINTS])
        self._servo = np.array([m.actuator(f"servo_{j}").id for j in ARM_JOINTS])
        self._ff = np.array([m.actuator(f"ff_{j}").id for j in ARM_JOINTS])
        self._lid_q = int(m.jnt_qposadr[m.joint("lid_hinge").id])
        self._lid_v = int(m.jnt_dofadr[m.joint("lid_hinge").id])
        self._free_q = int(m.jnt_qposadr[m.joint("laptop_free").id])
        self._free_v = int(m.jnt_dofadr[m.joint("laptop_free").id])
        self._lid_body = m.body("laptop_lid").id
        self._base_body = m.body("laptop_base").id
        self._lid_geom = m.geom("laptop_lid_box").id
        self._base_geoms = np.array([m.geom("laptop_base_box").id, m.geom("laptop_battery").id])
        self._table_geom = m.geom("table").id
        gb = m.body("gripper")
        ids = range(gb.geomadr[0], gb.geomadr[0] + gb.geomnum[0])
        self._grip_geoms = np.array([i for i in ids if m.geom_contype[i] != 0])
        self._grip_body = gb.id
        self._table_check = np.r_[self._grip_geoms, [m.geom(n).id for n in WRIST_GEOMS]]
        self._tcp_site = m.site("tcp").id
        self._warn = [int(getattr(mj.mjtWarning, w)) for w in _INSTABILITY]

    # -- state ----------------------------------------------------------------------------------

    def reset(self, state: SceneState) -> None:
        """Place the laptop ``reset_drop`` above the table and the arm at ``state.q``; settle.

        The settled state (``settle_time``) is the episode start. With a positive
        ``params.theta_snap`` the closing torque also acts during the settle.
        """
        mj, m, d, g = self._mj, self.model, self.data, self.geometry
        lo, hi = g.lid_range
        if not lo <= state.lid_angle <= hi:
            raise ValueError(
                f"lid angle {state.lid_angle} rad outside the joint range [{lo}, {hi}]"
            )
        mj.mj_resetData(m, d)
        q = np.asarray(state.q, dtype=np.float64)
        d.qpos[self._arm_q] = q
        R, p = laptop_base_pose(g, state.laptop_xy, state.laptop_yaw, self.numerical.reset_drop)
        d.qpos[self._free_q : self._free_q + 3] = p
        d.qpos[self._free_q + 3 : self._free_q + 7] = _quat(R)
        d.qpos[self._lid_q] = state.lid_angle
        d.ctrl[self._servo] = q
        d.ctrl[self._ff] = 0.0
        mj.mj_forward(m, d)
        n_settle = int(round(self.numerical.settle_time / self.numerical.timestep))
        if self.params.theta_snap > 0.0:
            for _ in range(n_settle):
                self._apply_snap()
                mj.mj_step(m, d)
        else:  # theta_snap = 0: WP 2.3's settle, unchanged
            mj.mj_step(m, d, n_settle)
        self._q_prev = q.copy()
        self._gripper_last = float(state.gripper)

    def place(self, state: SceneState) -> None:
        """Put the scene in ``state`` without simulating (WP 3.1: test scenes, render-and-compare).

        The arm at ``state.q``, the laptop resting at ``state.laptop_xy, laptop_yaw`` (no drop,
        tilted by beta on its battery) with the lid at ``state.lid_angle``; velocities zero; then
        ``mj_forward``. Nothing is settled or checked for contact: a rendered pose, not an
        episode start (that is ``reset``).
        """
        mj, m, d, g = self._mj, self.model, self.data, self.geometry
        lo, hi = g.lid_range
        if not lo <= state.lid_angle <= hi:
            raise ValueError(
                f"lid angle {state.lid_angle} rad outside the joint range [{lo}, {hi}]"
            )
        mj.mj_resetData(m, d)
        q = np.asarray(state.q, dtype=np.float64)
        d.qpos[self._arm_q] = q
        R, p = laptop_base_pose(g, state.laptop_xy, state.laptop_yaw)
        d.qpos[self._free_q : self._free_q + 3] = p
        d.qpos[self._free_q + 3 : self._free_q + 7] = _quat(R)
        d.qpos[self._lid_q] = state.lid_angle
        d.ctrl[self._servo] = q
        mj.mj_forward(m, d)
        self._q_prev = q.copy()
        self._gripper_last = float(state.gripper)

    def _apply_snap(self) -> bool:
        """Set the theta_snap closing torque for the next substep; True if it acts (O33).

        Called only when ``params.theta_snap > 0``: a passive, deterministic generalized force on
        the lid hinge, -``snap_torque`` (closing) while the lid angle is below theta_snap, else 0.
        """
        active = bool(self.data.qpos[self._lid_q] < self.params.theta_snap)
        self.data.qfrc_applied[self._lid_v] = -self._snap_torque if active else 0.0
        return active

    def _base_pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        return d.xmat[self._base_body].reshape(3, 3).copy(), d.xpos[self._base_body].copy()

    def get_state(self) -> SceneState:
        R, p = self._base_pose()
        hinge = p + R @ self.geometry.hinge_point
        return SceneState(
            laptop_xy=hinge[:2].copy(),
            laptop_yaw=math.atan2(R[1, 0], R[0, 0]),
            lid_angle=float(self.data.qpos[self._lid_q]),
            q=self.data.qpos[self._arm_q].copy(),
            gripper=self._gripper_last,
        )

    def base_tilt(self) -> float:
        """Angle of the base's forward axis below the horizontal [rad] (beta when resting)."""
        R, _ = self._base_pose()
        return math.asin(-R[2, 0])

    def point_positions(self) -> np.ndarray:
        """Every body origin and every site (lid top edge, base corner, TCP, ...) in B."""
        return np.vstack([self.data.xpos[1:], self.data.site_xpos]).copy()

    def tcp_pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.data.site_xmat[self._tcp_site].reshape(3, 3)
        T[:3, 3] = self.data.site_xpos[self._tcp_site]
        return T

    def finger_axis(self) -> np.ndarray:
        """Direction in B of the line joining the two fingers (the gripper's x axis)."""
        return self.data.xmat[self._grip_body].reshape(3, 3)[:, 0].copy()

    def hinge_axis(self) -> np.ndarray:
        return self.data.xaxis[self.model.joint("lid_hinge").id].copy()

    def _corners(self, d, geoms) -> np.ndarray:
        m, out = self.model, []
        for gid in geoms:
            R, c, h = d.geom_xmat[gid].reshape(3, 3), d.geom_xpos[gid], m.geom_size[gid]
            out += [
                c + R @ (h * np.array([sx, sy, sz]))
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ]
        return np.array(out)

    def lowest_gripper_point_along_tool(self) -> np.ndarray:
        """Centroid of the gripper's collision corners that lie furthest along the tool z axis."""
        z = self.tcp_pose()[:3, 2]
        pts = self._corners(self.data, self._grip_geoms)
        s = pts @ z
        return pts[s >= s.max() - 1e-9].mean(axis=0)

    # -- simulation -----------------------------------------------------------------------------

    def step_chunk(self, q_targets: np.ndarray, gripper: np.ndarray) -> ChunkRollout:
        """Drive the arm servos through ``q_targets (H, 6)`` at 30 Hz (first-order hold).

        ``gripper (H,)`` is the commanded gripper value: it does not move the baked fingers, and a
        value outside the closed band sets ``gripper_commanded_open`` on that frame (and is logged).
        With a positive ``params.theta_snap`` the closing torque is set before every substep
        (``snap_active``); the targets are the controller's output q_hat when a controller stage
        runs before the scene (``twin.session``), the commanded joints otherwise.
        """
        mj, m, d, n = self._mj, self.model, self.data, self.numerical
        q_targets = np.asarray(q_targets, dtype=np.float64)
        gripper = np.asarray(gripper, dtype=np.float64)
        if q_targets.ndim != 2 or q_targets.shape[1] != 6:
            raise ValueError(f"q_targets must be (H, 6), got {q_targets.shape}")
        H = q_targets.shape[0]
        if gripper.shape != (H,):
            raise ValueError(f"gripper must be ({H},), got {gripper.shape}")
        flags = self.gripper.commanded_open(gripper)
        if flags.any():
            log.warning(
                "gripper commanded open on %d of %d frames (no effect: fingers fixed closed)",
                int(flags.sum()),
                H,
            )
        warn0 = sum(int(d.warning[w].number) for w in self._warn)
        t0 = time.perf_counter()
        out = {k: np.zeros(H) for k in ("lid", "pen", "lidv", "basev", "s", "force")}
        wrench = np.zeros(6)
        flg = {k: np.zeros(H, dtype=bool) for k in ("fl", "ft", "lb", "snap")}
        snap = self.params.theta_snap > 0.0
        grip_pos = np.zeros((H, len(self._grip_geoms), 3))
        qpos, qvel, tcp, base, states = (
            np.zeros((H, m.nq)),
            np.zeros((H, m.nv)),
            np.zeros((H, 3)),
            np.zeros((H, 3)),
            [],
        )
        first_edge = math.nan
        S = n.substeps
        g = self.geometry
        for t in range(H):
            q_t = q_targets[t]
            d.ctrl[self._ff] = (q_t - self._q_prev) * n.frame_rate
            s_frame = math.nan
            for k in range(1, S + 1):
                d.ctrl[self._servo] = self._q_prev + (q_t - self._q_prev) * (k / S)
                if snap:
                    flg["snap"][t] |= self._apply_snap()
                mj.mj_step(m, d)
                nc = d.ncon
                if nc:
                    geoms = d.contact.geom[:nc]
                    out["pen"][t] = max(out["pen"][t], float(-d.contact.dist[:nc].min()))
                    grip = np.isin(geoms, self._grip_geoms)
                    fl = (grip & (geoms[:, ::-1] == self._lid_geom)).any(axis=1)
                    if fl.any():
                        flg["fl"][t] = True
                        Rl = d.xmat[self._lid_body].reshape(3, 3)
                        local = (d.contact.pos[:nc][fl] - d.xpos[self._lid_body]) @ Rl
                        s_frame = float(local[:, 0].mean())
                        total = 0.0
                        for i in np.flatnonzero(fl):
                            mj.mj_contactForce(m, d, int(i), wrench)
                            total += wrench[0]
                        out["force"][t] = max(out["force"][t], total)
                        if math.isnan(first_edge) and not flg["fl"][:t].any():
                            first_edge = float(
                                np.hypot(
                                    g.lid_depth - local[:, 0], g.lid_thickness - local[:, 2]
                                ).min()
                            )
                    flg["ft"][t] |= bool((grip & (geoms[:, ::-1] == self._table_geom)).any())
                    lidc = geoms == self._lid_geom
                    basec = np.isin(geoms, self._base_geoms)
                    flg["lb"][t] |= bool(
                        ((lidc[:, 0] & basec[:, 1]) | (lidc[:, 1] & basec[:, 0])).any()
                    )
                out["lidv"][t] = max(out["lidv"][t], abs(float(d.qvel[self._lid_v])))
                out["basev"][t] = max(
                    out["basev"][t], float(np.linalg.norm(d.qvel[self._free_v : self._free_v + 3]))
                )
            self._q_prev = q_t.copy()
            self._gripper_last = float(gripper[t])
            qpos[t], qvel[t] = d.qpos, d.qvel
            tcp[t] = d.site_xpos[self._tcp_site]
            grip_pos[t] = d.geom_xpos[self._grip_geoms]
            st = self.get_state()
            states.append(st)
            out["lid"][t] = st.lid_angle
            base[t] = (*st.laptop_xy, st.laptop_yaw)
            out["s"][t] = s_frame
        warn = sum(int(d.warning[w].number) for w in self._warn) - warn0
        return ChunkRollout(
            states=states,
            lid_angle=out["lid"],
            contact_finger_lid=flg["fl"],
            max_penetration=out["pen"],
            base_pose=base,
            finger_table_contact=flg["ft"],
            gripper_commanded_open=flags,
            wall_time_s=time.perf_counter() - t0,
            qpos=qpos,
            qvel=qvel,
            tcp=tcp,
            gripper_geoms=grip_pos,
            contact_s=out["s"],
            lid_base_contact=flg["lb"],
            max_lid_speed=out["lidv"],
            max_base_speed=out["basev"],
            finger_lid_force=out["force"],
            first_contact_to_top_edge=first_edge,
            instability_warnings=warn,
            snap_active=flg["snap"],
        )

    # -- kinematic checks (probe_feasible, Step 6.2) ---------------------------------------------

    def table_check_geom_names(self) -> list[str]:
        return [self.model.geom(int(i)).name for i in self._table_check]

    def _kinematic(self, q: np.ndarray):
        kd = self._kin
        kd.qpos[:] = self.data.qpos
        kd.qpos[self._arm_q] = q
        self._mj.mj_kinematics(self.model, kd)
        return kd

    def table_collision(self, q_path: np.ndarray) -> np.ndarray:
        """Per joint vector of ``q_path (N, 6)``: does a gripper or wrist geom penetrate the table?

        Kinematics and the collision distance only (no dynamics); the laptop is not checked:
        touching it is the task.
        """
        q_path = np.atleast_2d(np.asarray(q_path, dtype=np.float64))
        fromto = np.zeros(6)
        out = np.zeros(len(q_path), dtype=bool)
        for i, q in enumerate(q_path):
            kd = self._kinematic(q)
            out[i] = any(
                self._mj.mj_geomDistance(self.model, kd, self._table_geom, int(gid), 0.01, fromto)
                < 0.0
                for gid in self._table_check
            )
        return out

    def touches_lid(self, q: np.ndarray) -> bool:
        """Does a gripper collision geom penetrate the lid at joints ``q`` (laptop as it is now)?"""
        kd = self._kinematic(np.asarray(q, dtype=np.float64))
        fromto = np.zeros(6)
        return any(
            self._mj.mj_geomDistance(self.model, kd, self._lid_geom, int(gid), 0.01, fromto) < 0.0
            for gid in self._grip_geoms
        )


# --- the parameter prior ------------------------------------------------------------------------


class ParamPrior:
    """p(psi) of spec section 4, with the analytic hold test as a rejection step.

    ``sample(rng)`` draws until a draw passes ``hold_ok`` and counts the rejections
    (``rejection_rate``). The hinge friction is drawn as a factor of the drawn lid's own hold
    requirement, so with factors >= 1 nothing is rejected; the test is conservative relative to
    the simulator (noslip holds 1-10 % beyond it).

    ``snap=True`` (O33, WP 3.4 + 6.2; your decision of 4 Dec) also draws ``theta_snap`` from
    ``prior.theta_snap``, as the last draw of each sample, and the friction factor and the hold
    test then apply on [theta_snap, theta0] (``hold_range_low``). **The prior used to build Theta
    for verdicts (T7, WP 5.1) and to fit p(psi) (Step 5.1) must use snap=True.** The default
    ``snap=False`` (theta_snap = 0, WP 2.3's prior bit for bit) exists only to keep WP 2.3's
    tests and results comparable.
    """

    _FIELDS = (
        "hinge_frictionloss_factor",
        "hinge_damping",
        "lid_mass_factor",
        "lid_com_fraction",
        "base_mass",
        "mu_finger_lid",
        "mu_base_table",
    )

    def __init__(
        self,
        config: SceneConfig | None = None,
        geometry: LaptopGeometry | None = None,
        *,
        snap: bool = False,
    ):
        self.config = load_scene_config() if config is None else config
        self.geometry = LaptopGeometry.from_config(self.config) if geometry is None else geometry
        self.snap = snap
        self.n_drawn = 0
        self.n_rejected = 0

    @property
    def rejection_rate(self) -> float:
        return self.n_rejected / self.n_drawn if self.n_drawn else 0.0

    def _draw(self, rng: np.random.Generator, name: str) -> float:
        entry = self.config.entry(f"prior.{name}")
        lo, hi = self.config.value(f"prior.{name}")
        if entry["dist"] == "uniform":
            return float(rng.uniform(lo, hi))
        if entry["dist"] == "log-uniform":
            return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        raise ValueError(f"prior.{name}: unknown distribution {entry['dist']!r}")

    def sample(self, rng: np.random.Generator) -> PhysicsParams:
        while True:
            x = {k: self._draw(rng, k) for k in self._FIELDS}
            theta_snap = self._draw(rng, "theta_snap") if self.snap else 0.0
            lid_mass = x["lid_mass_factor"] * self.config.value("laptop.lid_mass")
            req = hold_requirement(
                self.geometry,
                lid_mass,
                x["lid_com_fraction"],
                theta_low=hold_range_low(self.geometry, theta_snap),
            )
            p = PhysicsParams(
                hinge_frictionloss=x["hinge_frictionloss_factor"] * req,
                hinge_damping=x["hinge_damping"],
                lid_mass=lid_mass,
                lid_com_fraction=x["lid_com_fraction"],
                base_mass=x["base_mass"],
                mu_finger_lid=x["mu_finger_lid"],
                mu_base_table=x["mu_base_table"],
                theta_snap=theta_snap,
            )
            self.n_drawn += 1
            if hold_ok(self.geometry, p):
                return p
            self.n_rejected += 1


# --- the scripted close and demo replays --------------------------------------------------------


@dataclass
class ScriptedClose:
    """An operator-like synthetic close (spec section 6, path decided on 2 Dec)."""

    q: np.ndarray  # (N, 6) joint targets at 30 Hz (the move, then the hold)
    gripper: np.ndarray  # (N,) commanded closed
    tcp: np.ndarray  # (N, 3) TCP targets in B
    R_tool: np.ndarray  # (3, 3) tool orientation (z straight down; fingers along the hinge)
    top_edge: np.ndarray  # (3,) the lid's top edge (outer face, middle) at theta0, in B
    start: np.ndarray  # (3,) TCP at the start (the reset pose), start_height above the table
    reset_state: SceneState
    angle_from_vertical: float  # rad
    n_move: int
    n_hold: int


def scripted_close(
    config: SceneConfig | None = None,
    *,
    geometry: LaptopGeometry | None = None,
    gripper: GripperModel | None = None,
) -> ScriptedClose:
    """One straight line through the top edge at theta0 and the closed-lid point, up to the start.

    The closed-lid point is ``placement.closed_lid_tcp`` at ``scripted_close.end_height``; the
    line through it and the lid's top edge (at theta0, the laptop placed by ``hinge_xy_from_tcp``)
    is extended up to ``start_height``. Min-jerk timing over ``duration``, then ``hold``. The tool
    points straight down, turned so the fingers lie along the hinge line. Joint targets from the
    closed-form IK on the demos' branch (``HOME_JOINTS`` as reference), then ``track_path``.
    """
    from twin.demo_data import HOME_JOINTS
    from twin.ik import initial_configuration, track_path

    cfg = load_scene_config() if config is None else config
    g = LaptopGeometry.from_config(cfg) if geometry is None else geometry
    gm = GripperModel.from_config(cfg) if gripper is None else gripper
    rate = cfg.value("numerical.frame_rate")
    yaw = g.forward_yaw
    hinge_xy = hinge_xy_from_tcp(g.closed_lid_tcp, yaw, g)
    top = lid_point(g, hinge_xy, yaw, g.lid_angle0, [g.lid_depth, 0.0, g.lid_thickness])
    end = np.array([*g.closed_lid_tcp, cfg.value("scripted_close.end_height")])
    z0 = cfg.value("scripted_close.start_height")
    start = end + (top - end) * (z0 - end[2]) / (top[2] - end[2])
    n_move = int(round(cfg.value("scripted_close.duration") * rate))
    n_hold = int(round(cfg.value("scripted_close.hold") * rate))
    tau = np.arange(1, n_move + 1) / n_move
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    tcp = np.vstack([start + np.outer(s, end - start), np.tile(end, (n_hold, 1))])
    # tool z down (R = Rz(phi) Rx(pi)); finger axis R Rz(psi) x has angle phi - psi in B
    phi = yaw + math.pi / 2 + gm.yaw_about_tool
    R = _rz(phi) @ np.diag([1.0, -1.0, -1.0])
    T = np.tile(np.eye(4), (len(tcp), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = tcp
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R, start
    q0 = initial_configuration(T0, HOME_JOINTS)
    path = track_path(T, q0, dt=1.0 / rate)
    if not np.all(path.converged):
        raise RuntimeError("scripted close: IK did not converge on the whole path")
    d = end - start
    return ScriptedClose(
        q=path.q,
        gripper=np.ones(len(tcp)),
        tcp=tcp,
        R_tool=R,
        top_edge=top,
        start=start,
        reset_state=SceneState(
            laptop_xy=hinge_xy, laptop_yaw=yaw, lid_angle=g.lid_angle0, q=q0, gripper=1.0
        ),
        angle_from_vertical=math.atan2(float(np.hypot(d[0], d[1])), float(-d[2])),
        n_move=n_move,
        n_hold=n_hold,
    )


@dataclass
class DemoReplay:
    """A demo replayed with its measured joints (report only, spec section 6)."""

    episode: int
    frames: np.ndarray  # (N,) episode frame of each target
    q_targets: np.ndarray  # (N, 6)
    reset_state: SceneState
    rollout: ChunkRollout
    descent_start: int  # WP 6.3 descent start frame
    z_lowest: float  # m


def replay_measured_joints(
    config: SceneConfig | None,
    data,
    episode: int,
    *,
    until: str | None = None,
    forward_yaw: float | None = None,
    params: PhysicsParams | None = None,
) -> DemoReplay:
    """Drive the scene with the measured joints (joint backup) of ``episode``, home rows left out.

    The laptop is placed from the episode's own WP 6.3 descent: its closed-lid TCP point and
    descent direction (``twin.lid_descent``), with ``hinge_xy_from_tcp``; ``forward_yaw``
    overrides the direction (the report-only 192 deg run). The scene starts at the first measured
    row; the targets are the following rows (``until="descent_start"``: up to and including
    the WP 6.3 descent start frame).
    """
    from twin import lid_descent as ld
    from twin.demo_data import home_target_mask

    cfg = load_scene_config() if config is None else config
    g = LaptopGeometry.from_config(cfg)
    path = ld.tcp_path(data, episode)
    seg = ld.detect_descent(path.frames, path.p, path.tool_z)
    if not seg.found:
        raise ValueError(f"episode {episode}: no WP 6.3 descent ({seg.reason})")
    yaw = (
        math.atan2(seg.horizontal_dir[1], seg.horizontal_dir[0])
        if forward_yaw is None
        else forward_yaw
    )
    rows = data.rows(episode)
    rows = rows[~home_target_mask(data)[rows]]
    frames = data.frame_index[rows].astype(np.int64)
    q = data.joint_state[rows, :6]
    if until == "descent_start":
        keep = frames <= seg.start_frame
        frames, q = frames[keep], q[keep]
    elif until is not None:
        raise ValueError(f"until: {until!r}")
    state = SceneState(
        laptop_xy=hinge_xy_from_tcp(seg.p_end[:2], yaw, g),
        laptop_yaw=yaw,
        lid_angle=g.lid_angle0,
        q=q[0].copy(),
        gripper=1.0,
    )
    scene = LaptopScene(cfg, params=params)
    scene.reset(state)
    rollout = scene.step_chunk(q[1:], np.ones(len(q) - 1))
    return DemoReplay(
        episode=episode,
        frames=frames[1:],
        q_targets=q[1:],
        reset_state=state,
        rollout=rollout,
        descent_start=int(seg.start_frame),
        z_lowest=float(seg.z_lowest),
    )
