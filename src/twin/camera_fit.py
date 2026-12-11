"""Fit a fixed camera to the robot's silhouettes (WP 3.3, ``docs/thesis/wp33_camera_fit_spec.md``).

The robot is a known object: its joints are measured in every frame, and the twin has its shape.
So a camera can be measured by rendering the robot and comparing the mask with SAM 3's. The
fitted parameters are the pose (6) and, because the lab's intrinsics have not arrived (O28), f
(fx = fy), cx and cy; lens distortion is taken as zero (O47). The method is trusted only for a
camera that passed the synthetic test first (Part A); ``scripts/camera_fit_run.py`` runs both parts.

- **Parameters**: ``CameraParams``. The vector form is the pose relative to a reference T_ref,
  R = R_ref exp(r) and p = p_ref + R_ref t (both in the reference camera's axes), then f, cx, cy.
- **Loss**: 1 - the mean over the frames of the IoU between the rendered and the observed robot
  mask. Only the camera's ``ROBOT_LINKS_SEEN`` count (O42); the other links are drawn and hide
  what is behind them. The scene holds the robot alone.
- **Rendering**: ``SilhouetteRenderer``, about 0.3 ms per mask: one cached MuJoCo scene per frame,
  where only the camera changes, and the link's number written straight into the id image. Its
  pixels equal ``twin.render.TwinRenderer``'s (tested).
- **Optimiser**: SciPy's Nelder-Mead from several starts, first at quarter resolution, then the
  best two at full resolution. Before each run the parameters are rescaled so that one unit moves
  the robot by a given number of pixels in every direction that the images determine
  (``_directions``); the raw parameters are badly scaled (f against distance, rotation against cx).
- **Frames** (Step 0b): slow frames, spread out in joint space, whose masks are usable
  (``reject_reason``); the fit set from the fitting half, the held-out set from the calibration
  half (``build_sets``).

SciPy is imported inside the functions that need it (it is in the ``real`` extra).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from twin.cameras import CV_TO_MUJOCO, DATASET_IMAGE_SIZE, Camera, CameraIntrinsics, project
from twin.masks import MaskSet
from twin.render import ROBOT_LINKS
from twin.robot import fk
from twin.scene import LaptopGeometry, hinge_xy_from_tcp, laptop_base_pose
from twin.transforms import geodesic_angle, make_T, rotvec_to_matrix, so3_log

# --- what each camera sees (Step 0a; the main list changed before any fit, progress.md) ----------

ROBOT_LINKS_SEEN = {
    "d405_0_rgb": ROBOT_LINKS,
    "d405_1_rgb": ("forearm_link", "wrist_2_link", "wrist_3_link", "gripper"),
}
# A box (x0, y0, x1, y1) on the static shoulder housing in the real image, by eye. SAM 3 finds the
# housing in some frames only, so a frame is used only if its mask agrees with the link list.
SHOULDER_BOX = {"d405_0_rgb": (268, 130, 340, 222), "d405_1_rgb": (0, 345, 125, 480)}
MAX_SPEED = 0.050  # m/s
MIN_GAP_PX = 10.0

# --- ranges of the initial guesses (spec Part A) -------------------------------------------------

POSITION_RANGE = 0.05  # m, per axis
ROTATION_RANGE = np.deg2rad(5.0)
FOCAL_RANGE = 0.10  # relative
CENTRE_RANGE = 20.0  # px
COARSE = 4  # the coarse stage's reduction of the 480 x 640 image


@dataclass(frozen=True, eq=False)
class CameraParams:
    """A fixed pinhole camera: ``T_WC`` (4, 4, OpenCV axes), f [px] and the principal point [px]."""

    T_WC: np.ndarray
    f: float
    cx: float
    cy: float

    @classmethod
    def from_camera(cls, camera: Camera) -> CameraParams:
        k = camera.intrinsics
        if camera.attached or k.fx != k.fy or (k.height, k.width) != DATASET_IMAGE_SIZE:
            raise ValueError(f"{camera.name}: the fit needs a fixed camera, fx = fy, 640 x 480")
        return cls(np.array(camera.T_WC, dtype=np.float64), k.fx, k.cx, k.cy)

    def to_camera(self, name: str) -> Camera:
        h, w = DATASET_IMAGE_SIZE
        k = CameraIntrinsics(self.f, self.f, self.cx, self.cy, w, h)
        return Camera(name, k, T_WC=np.array(self.T_WC))

    def K(self) -> np.ndarray:
        return np.array([[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]])


def to_vector(params: CameraParams, T_ref: np.ndarray) -> np.ndarray:
    """``[r (3), t (3), f, cx, cy]``: the pose relative to ``T_ref``, in its axes."""
    R_ref, p_ref = T_ref[:3, :3], T_ref[:3, 3]
    r = so3_log(R_ref.T @ params.T_WC[:3, :3])
    t = R_ref.T @ (params.T_WC[:3, 3] - p_ref)
    return np.array([*r, *t, params.f, params.cx, params.cy], dtype=np.float64)


def from_vector(x: np.ndarray, T_ref: np.ndarray) -> CameraParams:
    """The inverse of ``to_vector``."""
    R_ref, p_ref = T_ref[:3, :3], T_ref[:3, 3]
    T = make_T(R_ref @ rotvec_to_matrix(np.asarray(x[:3])), p_ref + R_ref @ np.asarray(x[3:6]))
    return CameraParams(T, float(x[6]), float(x[7]), float(x[8]))


def perturb(
    params: CameraParams, rng: np.random.Generator, *, known_intrinsics: bool = False
) -> CameraParams:
    """A random guess around ``params`` (spec Part A): each position axis within 5 cm, a rotation
    within 5 deg about a random axis, f within 10 %, cx and cy within 20 px, all uniform. The
    random numbers drawn do not depend on ``known_intrinsics`` (then the intrinsics are kept)."""
    dp = rng.uniform(-POSITION_RANGE, POSITION_RANGE, 3)
    axis = rng.normal(size=3)
    angle = rng.uniform(-ROTATION_RANGE, ROTATION_RANGE)
    scale = 1.0 + rng.uniform(-FOCAL_RANGE, FOCAL_RANGE)
    dc = rng.uniform(-CENTRE_RANGE, CENTRE_RANGE, 2)
    R = rotvec_to_matrix(angle * axis / np.linalg.norm(axis)) @ params.T_WC[:3, :3]
    T = make_T(R, params.T_WC[:3, 3] + dp)
    if known_intrinsics:
        return CameraParams(T, params.f, params.cx, params.cy)
    return CameraParams(T, params.f * scale, params.cx + dc[0], params.cy + dc[1])


# --- rendering -----------------------------------------------------------------------------------


class SilhouetteRenderer:
    """Robot masks of N arm poses from any camera, about 0.3 ms each (a context manager).

    ``camera``: the physical camera's name; ``links``: the counted links, in the order of their
    labels 1, 2, ...; ``q`` (N, 6): the joints; ``height, width``: 480 x 640, or the same view
    reduced (the pixel grid changes, the camera does not). The scene is the laptop scene with
    everything but the robot hidden. Not thread-safe; one OpenGL context per instance.
    """

    def __init__(
        self,
        camera: str,
        links: Sequence[str],
        q: np.ndarray,
        height: int = DATASET_IMAGE_SIZE[0],
        width: int = DATASET_IMAGE_SIZE[1],
    ):
        import mujoco

        from twin.scene import LaptopScene

        bad = [x for x in links if x not in ROBOT_LINKS]
        if bad or len(set(links)) != len(links):
            raise ValueError(f"links must be distinct links of {ROBOT_LINKS}, got {links}")
        self._mj = mujoco
        self.camera, self.links = camera, tuple(links)
        self.q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        self.height, self.width = height, width
        scene = LaptopScene()
        m, d = scene.model, scene.data
        self._model, self._data = m, d
        self._cam_id = m.camera(camera).id
        if m.cam_bodyid[self._cam_id] != 0:
            raise ValueError(f"camera {camera} is not fixed")
        self._hide_all_but_the_robot()
        h, w = DATASET_IMAGE_SIZE
        pitch = 1e-6  # only its ratio to f matters
        self._pitch = pitch
        m.cam_resolution[self._cam_id] = [w, h]
        m.cam_sensorsize[self._cam_id] = [w * pitch, h * pitch]
        samples = int(m.vis.quality.offsamples)
        m.vis.quality.offsamples = 0  # ids must not be blended (WP 3.1)
        self._gl = mujoco.GLContext(width, height)
        self._gl.make_current()
        self._con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_100)
        m.vis.quality.offsamples = samples
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._con)
        self._rect = mujoco.MjrRect(0, 0, width, height)
        self._buf = np.zeros((height, width, 3), dtype=np.uint8)
        self._view = mujoco.MjvCamera()
        self._view.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._view.fixedcamid = self._cam_id
        self._scenes = self._make_scenes(scene)
        self.points = self._surface_points(scene)

    def _hide_all_but_the_robot(self) -> None:
        m = self._model
        label = {x: 1 + k for k, x in enumerate(self.links)}
        self._label = np.zeros(m.ngeom, dtype=np.int64)  # geom -> label (0: not counted)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b != 0 and m.body(b).name not in ROBOT_LINKS:
                b = int(m.body_parentid[b])
            if b == 0:
                m.geom_group[g] = 5  # not drawn
            else:
                self._label[g] = label.get(m.body(b).name, 0)

    def _place(self, scene, q: np.ndarray) -> None:
        self._data.qpos[scene._arm_q] = q
        self._mj.mj_kinematics(self._model, self._data)

    def _make_scenes(self, scene) -> list:
        mj, m = self._mj, self._model
        opt, pert = mj.MjvOption(), mj.MjvPerturb()
        opt.sitegroup[:] = 0
        out = []
        for q in self.q:
            self._place(scene, q)
            s = mj.MjvScene(m, maxgeom=m.ngeom + 10)
            s.flags[mj.mjtRndFlag.mjRND_SEGMENT] = 1
            s.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = 1
            mj.mjv_updateScene(m, self._data, opt, pert, self._view, mj.mjtCatBit.mjCAT_ALL, s)
            for k in range(s.ngeom):  # drawn as segid + 1, so 0 is the background
                s.geoms[k].segid = int(self._label[s.geoms[k].objid])
            out.append(s)
        return out

    def _surface_points(self, scene, per_geom: int = 12, max_frames: int = 12) -> np.ndarray:
        """Points on the counted links' meshes in some of the poses (world), for ``_directions``."""
        m, rng, pts = self._model, np.random.default_rng(0), []
        for q in self.q[:: max(1, len(self.q) // max_frames)]:
            self._place(scene, q)
            for g in range(m.ngeom):
                mesh = int(m.geom_dataid[g])
                if self._label[g] and m.geom_group[g] <= 2 and mesh >= 0:
                    a, n = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
                    v = m.mesh_vert[a + rng.integers(n, size=per_geom)]
                    R = self._data.geom_xmat[g].reshape(3, 3)
                    pts.append(v @ R.T + self._data.geom_xpos[g])
        return np.vstack(pts)

    def _set_camera(self, p: CameraParams) -> None:
        i, s, (h, w) = self._cam_id, self._pitch, DATASET_IMAGE_SIZE
        # principal point: an offset from the image centre with OpenCV's signs flipped (cameras.py)
        self._model.cam_intrinsic[i] = [
            p.f * s,
            p.f * s,
            ((w - 1) / 2 - p.cx) * s,
            ((h - 1) / 2 - p.cy) * s,
        ]
        self._data.cam_xpos[i] = p.T_WC[:3, 3]
        self._data.cam_xmat[i] = (p.T_WC[:3, :3] @ CV_TO_MUJOCO).ravel()

    def _draw(self, k: int) -> np.ndarray:
        """Frame ``k`` as label + 1 (0: background), bottom row first; a view, valid until the
        next call."""
        mj, s = self._mj, self._scenes[k]
        mj.mjv_updateCamera(self._model, self._data, self._view, s)
        mj.mjr_render(self._rect, s, self._con)
        mj.mjr_readPixels(self._buf, None, self._rect, self._con)
        return self._buf[:, :, 0]

    def labels(self, params: CameraParams) -> np.ndarray:
        """``uint8 (N, H, W)``: 0 for background and uncounted links, else 1 + the link's place
        in ``links``."""
        self._gl.make_current()
        self._set_camera(params)
        out = np.empty((len(self.q), self.height, self.width), dtype=np.uint8)
        for k in range(len(self.q)):
            id_image = self._draw(k)[::-1]
            out[k] = id_image - (id_image > 0)
        return out

    def masks(self, params: CameraParams) -> np.ndarray:
        """``bool (N, H, W)``: the visible part of the counted links."""
        return self.labels(params) > 0

    def ious(
        self, params: CameraParams, observed: np.ndarray, areas: np.ndarray | None = None
    ) -> np.ndarray:
        """``(N,)`` IoU of the rendered and the ``observed`` (N, H, W) masks; 1 if both are empty.

        ``areas``: the observed masks' pixel counts, if already known (saves time in a fit).
        """
        if observed.shape != (len(self.q), self.height, self.width):
            raise ValueError(f"observed has shape {observed.shape}")
        if areas is None:
            areas = np.count_nonzero(observed, axis=(1, 2))
        self._gl.make_current()
        self._set_camera(params)
        out = np.empty(len(self.q))
        for k in range(len(self.q)):
            m = self._draw(k) > 1
            both = np.count_nonzero(m & observed[k, ::-1])
            union = np.count_nonzero(m) + areas[k] - both
            out[k] = both / union if union else 1.0
        return out

    def close(self) -> None:
        if self._gl is not None:
            self._gl.make_current()
            self._con.free()
            self._gl.free()
            self._gl = None

    def __enter__(self) -> SilhouetteRenderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def loss(
    renderer: SilhouetteRenderer,
    params: CameraParams,
    observed: np.ndarray,
    areas: np.ndarray | None = None,
) -> float:
    """1 - the mean IoU over the renderer's frames."""
    return float(1.0 - np.mean(renderer.ious(params, observed, areas)))


# --- the fit -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Schedule:
    """Nelder-Mead runs of one start: ``(step in px, max evaluations)`` each.

    Every run starts a new simplex at the best point so far, rescaled there. The coarse list runs
    once, then its last two runs repeat while a round still gains ``coarse_gain``; likewise the
    full-resolution list with its last run. At most ``max_rounds`` repeats.
    """

    coarse: tuple[tuple[float, int], ...] = ((20.0, 500), (8.0, 500), (3.0, 500))
    full: tuple[tuple[float, int], ...] = ((2.0, 600), (1.0, 600))
    max_rounds: int = 4
    coarse_gain: float = 1e-3
    full_gain: float = 2e-5


DEFAULT_SCHEDULE = Schedule()


@dataclass
class StartResult:
    """One start: its guess, the coarse-stage loss, and the full-resolution result (None when it
    was not among the best two)."""

    guess: CameraParams
    loss_coarse: float
    params: CameraParams
    loss: float | None = None


@dataclass
class CameraFit:
    """The fitted camera, its full-resolution loss, the IoU per frame and the starts' results."""

    camera: str
    params: CameraParams
    loss: float
    ious: np.ndarray
    starts: list[StartResult]
    known_intrinsics: bool
    n_evals: int
    seconds: float


def _directions(points: np.ndarray, p: CameraParams, n_free: int, step: float) -> np.ndarray:
    """``(9, n_free)``: parameter changes that each move the robot's image by about ``step`` px.

    The principal axes of the projected points' sensitivity to the parameters. In a direction the
    images hardly determine, the change is capped at the range of the initial guesses.
    """
    scale = np.array([ROTATION_RANGE] * 3 + [POSITION_RANGE] * 3)
    scale = np.append(scale, [FOCAL_RANGE * p.f, CENTRE_RANGE, CENTRE_RANGE])
    x0 = to_vector(p, p.T_WC)
    uv, z = project(p.K(), p.T_WC, points)
    h, w = DATASET_IMAGE_SIZE
    ok = (z > 0.05) & np.all((uv >= -50) & (uv <= [w + 50, h + 50]), axis=1)
    if ok.sum() < 20:
        ok = z > 0.05
    if ok.sum() < 3:  # the robot is behind the camera: no information, take the ranges
        return np.diag(scale)[:, :n_free]
    J = np.empty((2 * int(ok.sum()), n_free))
    for j in range(n_free):
        e = np.zeros(9)
        e[j] = 1e-3 * scale[j]
        a, b = (from_vector(x0 + s * e, p.T_WC) for s in (1, -1))
        d = project(a.K(), a.T_WC, points[ok])[0] - project(b.K(), b.T_WC, points[ok])[0]
        J[:, j] = (d / 2e-3).ravel()
    var, V = np.linalg.eigh(J.T @ J / ok.sum())  # px^2 per squared range
    size = np.minimum(1.0, step / np.sqrt(np.maximum(var, 1e-12)))
    out = np.zeros((9, n_free))
    out[:n_free] = scale[:n_free, None] * V * size
    return out


class _Fitter:
    """Nelder-Mead runs on one renderer and its observed masks."""

    def __init__(self, renderer: SilhouetteRenderer, observed: np.ndarray, n_free: int):
        self.renderer, self.observed, self.n_free = renderer, observed, n_free
        self.areas = np.count_nonzero(observed, axis=(1, 2))
        self.n_evals = 0

    def loss(self, p: CameraParams) -> float:
        self.n_evals += 1
        return loss(self.renderer, p, self.observed, self.areas)

    def run(self, p: CameraParams, step: float, max_evals: int) -> tuple[CameraParams, float]:
        from scipy.optimize import minimize

        n, D = self.n_free, _directions(self.renderer.points, p, self.n_free, step)
        x0 = to_vector(p, p.T_WC)
        r = minimize(
            lambda z: self.loss(from_vector(x0 + D @ z, p.T_WC)),
            np.zeros(n),
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([np.zeros(n), np.eye(n)]),
                "maxfev": max_evals,
                "xatol": 1e-2,
                "fatol": 1e-6,
                "adaptive": True,
            },
        )
        return from_vector(x0 + D @ r.x, p.T_WC), float(r.fun)

    def stage(self, p: CameraParams, runs, repeat: int, rounds: int, gain: float):
        best = np.inf
        for step, max_evals in runs:
            p, best = self.run(p, step, max_evals)
        for _ in range(rounds - 1):
            before = best
            for step, max_evals in runs[-repeat:]:
                p, best = self.run(p, step, max_evals)
            if before - best < gain:
                break
        return p, best


def fit_camera(
    camera: str,
    links: Sequence[str],
    q: np.ndarray,
    masks: np.ndarray,
    init: CameraParams,
    *,
    known_intrinsics: bool = False,
    n_starts: int = 5,
    n_refined: int = 2,
    seed: int | Sequence[int] = 0,
    schedule: Schedule = DEFAULT_SCHEDULE,
) -> CameraFit:
    """Fit ``camera`` to the observed robot masks ``masks`` (N, 480, 640) at the joints ``q``.

    ``links``: the links that count. ``init``: the initial guess; the ``n_starts`` starts are
    ``init`` and guesses around it (``perturb``, from ``seed``). Every start is fitted at quarter
    resolution and the best ``n_refined`` at full resolution; the lowest full-resolution loss wins.
    ``known_intrinsics``: f, cx, cy stay at ``init``'s.
    """
    t0 = time.perf_counter()
    masks = np.asarray(masks, dtype=bool)
    h, w = DATASET_IMAGE_SIZE
    if masks.shape != (len(q), h, w):
        raise ValueError(f"masks have shape {masks.shape}, expected {(len(q), h, w)}")
    n_free = 6 if known_intrinsics else 9
    rng = np.random.default_rng(seed)
    guesses = [init]
    for _ in range(n_starts - 1):
        guesses.append(perturb(init, rng, known_intrinsics=known_intrinsics))
    hc, wc = h // COARSE, w // COARSE
    small = masks.reshape(len(q), hc, COARSE, wc, COARSE).mean(axis=(2, 4)) >= 0.5
    starts = []
    with SilhouetteRenderer(camera, links, q, hc, wc) as r:
        coarse = _Fitter(r, small, n_free)
        for g in guesses:
            p, value = coarse.stage(
                g, schedule.coarse, 2, schedule.max_rounds, schedule.coarse_gain
            )
            starts.append(StartResult(g, value, p))
    with SilhouetteRenderer(camera, links, q) as r:
        full = _Fitter(r, masks, n_free)
        for s in sorted(starts, key=lambda s: s.loss_coarse)[:n_refined]:
            # the coarse stage may have left a guess that was better at full resolution
            p = min((s.guess, s.params), key=full.loss)
            s.params, s.loss = full.stage(
                p, schedule.full, 1, schedule.max_rounds, schedule.full_gain
            )
        best = min((s for s in starts if s.loss is not None), key=lambda s: s.loss)
        ious = r.ious(best.params, masks)
    return CameraFit(
        camera=camera,
        params=best.params,
        loss=float(1.0 - ious.mean()),
        ious=ious,
        starts=starts,
        known_intrinsics=known_intrinsics,
        n_evals=coarse.n_evals + full.n_evals,
        seconds=time.perf_counter() - t0,
    )


# --- the measures --------------------------------------------------------------------------------


def pose_errors(a: CameraParams, b: CameraParams) -> tuple[float, float]:
    """Distance between the camera centres [m] and the angle between the orientations [rad]."""
    pos = float(np.linalg.norm(a.T_WC[:3, 3] - b.T_WC[:3, 3]))
    return pos, float(geodesic_angle(a.T_WC[:3, :3], b.T_WC[:3, :3]))


def workspace_grid(geometry: LaptopGeometry, margin: float = 0.10, top: float = 0.30):
    """``(27, 3)`` world points spanning the laptop's working volume (spec §1): the placeholder
    laptop's footprint and ``margin`` around it, from the table up to ``top``."""
    g = geometry
    yaw = g.forward_yaw
    _, p = laptop_base_pose(g, hinge_xy_from_tcp(g.closed_lid_tcp, yaw, g), yaw)
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-u[1], u[0]])
    length = g.depth * np.cos(g.base_tilt)
    pts = []
    for x in np.linspace(-margin, length + margin, 3):
        for y in np.linspace(-(g.width / 2 + margin), g.width / 2 + margin, 3):
            for z in np.linspace(0.0, top, 3):
                pts.append([*(p[:2] + x * u + y * v), g.table_z + z])
    return np.array(pts)


def reprojection(a: CameraParams, b: CameraParams, points: np.ndarray) -> np.ndarray:
    """Pixel distance between the images of ``points`` (N, 3) in two cameras; infinite for a
    point behind either."""
    (ua, za), (ub, zb) = (project(p.K(), p.T_WC, points) for p in (a, b))
    e = np.linalg.norm(ua - ub, axis=1)
    return np.where((za > 0) & (zb > 0), e, np.inf)


def noisy_masks(
    labels: np.ndarray, rng: np.random.Generator, *, max_px: int = 2, p_drop: float = 0.1
) -> np.ndarray:
    """Synthetic observed masks from the true ``labels`` (N, H, W) of ``SilhouetteRenderer``.

    Per frame: with probability ``p_drop`` one link that shows is removed; then the boundary is
    eroded or dilated (equal chance) by 0 ... ``max_px`` px (equal chance, Euclidean). The image
    border is not a boundary: the mask is cut there, as a real one is.
    """
    from scipy.ndimage import distance_transform_edt

    out = np.empty(labels.shape, dtype=bool)
    for k, lab in enumerate(labels):
        mask = lab > 0
        drop, pick, width, grow = rng.random(4)
        seen = np.unique(lab[mask])
        if drop < p_drop and seen.size:
            mask &= lab != seen[int(pick * seen.size)]
        px = int(width * (max_px + 1))
        if px and mask.any() and not mask.all():
            if grow < 0.5:
                mask = distance_transform_edt(~mask) <= px
            else:
                mask = distance_transform_edt(mask) > px
        out[k] = mask
    return out


# --- Step 0b: the frames -------------------------------------------------------------------------


def tcp_speed(q: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """TCP speed [m/s] at each row of consecutive joints ``q`` (L, 6), from the positions two
    frames before and after; infinite for the first and last two rows."""
    p = fk(q)[:, :3, 3]
    v = np.full(len(q), np.inf)
    if len(q) > 4:
        v[2:-2] = np.linalg.norm(p[4:] - p[:-4], axis=1) * fps / 4
    return v


def candidate_frames(
    data, episodes: Sequence[int], max_speed: float = MAX_SPEED
) -> list[tuple[int, int]]:
    """``(episode, frame)`` of every row slower than ``max_speed``, home rows left out."""
    from twin.demo_data import home_target_mask

    home = home_target_mask(data)
    out = []
    for e in episodes:
        rows = data.rows(e)
        ok = (tcp_speed(data.joint_state[rows, :6]) <= max_speed) & ~home[rows]
        out += [(int(e), int(f)) for f in np.flatnonzero(ok)]
    return out


def farthest_point_order(q: np.ndarray, n: int, seed: int = 0) -> list[int]:
    """Up to ``n`` row numbers of ``q``: a random first one, then each the farthest (Euclidean,
    joint space) from those already taken."""
    q = np.asarray(q, dtype=np.float64)
    order = [int(np.random.default_rng(seed).integers(len(q)))]
    dist = np.linalg.norm(q - q[order[0]], axis=1)
    while len(order) < min(n, len(q)):
        k = int(np.argmax(dist))
        order.append(k)
        dist = np.minimum(dist, np.linalg.norm(q - q[k], axis=1))
    return order


def reject_reason(maskset: MaskSet, *, min_gap: float = MIN_GAP_PX) -> str | None:
    """Why a frame cannot be used, or None: ``no robot``, ``no laptop``, ``touching`` (the two
    masks are less than ``min_gap`` px apart, so one may hide the other) or ``links`` (the mask
    does not agree with the camera's link list about the shoulder housing)."""
    from scipy.ndimage import distance_transform_edt

    robot, laptop = maskset.masks.get("robot"), maskset.masks.get("laptop")
    if robot is None or not robot.any():
        return "no robot"
    if laptop is None or not laptop.any():
        return "no laptop"
    if distance_transform_edt(~laptop)[robot].min() < min_gap:
        return "touching"
    x0, y0, x1, y1 = SHOULDER_BOX[maskset.camera]
    share = robot[y0:y1, x0:x1].mean()
    counted = "shoulder_link" in ROBOT_LINKS_SEEN[maskset.camera]
    if share < 0.9 if counted else share > 0.1:
        return "links"
    return None


def build_sets(
    fit_half: Sequence[tuple[int, int]],
    calibration_half: Sequence[tuple[int, int]],
    split: dict,
    *,
    n_fit: int = 40,
    n_held_out: int = 20,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The fit set and the held-out set: the first kept ``(episode, frame)`` of each half.

    Raises ``ValueError`` if a frame's episode is not in its half of ``split``
    (``configs/close_twin_split.json``), so no episode is ever in both.
    """
    fit, held_out = list(fit_half)[:n_fit], list(calibration_half)[:n_held_out]
    if not {e for e, _ in fit} <= set(split["fit"]):
        raise ValueError("the fit set holds frames of the calibration half")
    if not {e for e, _ in held_out} <= set(split["calibration"]):
        raise ValueError("the held-out set holds frames of the fitting half")
    return fit, held_out


# --- the result ----------------------------------------------------------------------------------


def write_fit(raw: dict, camera: str, params: CameraParams, source: str, uncertainty: str) -> dict:
    """A copy of the camera config ``raw`` with ``camera``'s values replaced by the fit.

    ``source``: ``"WP 3.3 fit, <date>, <n> frames"``; ``uncertainty``: how well the values are
    known. ``load_cameras`` gives back ``params``.
    """
    out = copy.deepcopy(raw)
    T = params.T_WC
    values = {
        "fx": params.f,
        "fy": params.f,
        "cx": params.cx,
        "cy": params.cy,
        "position": [float(x) for x in T[:3, 3]],
        "target": [float(x) for x in T[:3, 3] + T[:3, 2]],
        "up": [float(-x) for x in T[:3, 1]],
    }
    for key, value in values.items():
        leaf = out[camera][key]
        leaf.update(value=value, source=source, uncertainty=uncertainty)
        leaf["note"] = "fitted to SAM 3's robot masks (progress.md, WP 3.3)"
    return out
