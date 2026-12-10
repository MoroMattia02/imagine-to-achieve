"""WP 3.1: cameras and rendered masks, ``docs/thesis/wp31_cameras_spec.md`` §1, §3, §4.

Criteria C1-C5 and C8 of spec §5, fixed before the first run; the evaluation details are in
progress.md (9 Dec). A failed criterion is reported, never tuned away. Every camera number is a
labelled placeholder (``configs/twin_cameras.json``, O28), for synthetic tests only. The test
scenes use the measured joints of the fitting half and skip without the lab dataset, as A7 does.
Report-only numbers (R4) are printed (run with ``-s``).
"""

from __future__ import annotations

import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin import cameras as tc  # noqa: E402
from twin import render as tr  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.masks import MaskSet, load_masksets, mask_iou, part_ious, save_masksets  # noqa: E402
from twin.transforms import invert_T  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
SPLIT = REPO / "configs/close_twin_split.json"
SEED = 20261209
H, W = tc.DATASET_IMAGE_SIZE
DEG = math.pi / 180.0
FIXED = ("d405_0_rgb", "d405_1_rgb")
WRIST = "d435_rgb"
SCENE_PARTS = ("robot", "lid", "base", "laptop", "table", "background")
OFF_CENTRE = tc.CameraIntrinsics(610.0, 590.0, 339.5, 224.5, 640, 480)
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")


# --- fixtures ------------------------------------------------------------------------------------


def _gl_or_skip():
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    try:  # environment check only: is an OpenGL context available at all?
        mujoco.Renderer(m, height=8, width=8).close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL context for off-screen rendering: {exc!r}")


@pytest.fixture(scope="module")
def cameras():
    return tc.load_cameras()


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


@pytest.fixture(scope="module")
def scene(cfg):
    return ts.LaptopScene(cfg)


@pytest.fixture(scope="module")
def renderer(scene):
    _gl_or_skip()
    r = tr.TwinRenderer(scene.model, H, W)
    yield r
    r.close()


class _OwnIds:
    """The test's own geom-id image: ``mujoco.Renderer``, default geom groups, sites hidden.

    Without multisampling (run 4, 10 Dec): with it, pixels where two geoms meet get blended ids.
    """

    def __init__(self, model):
        self.model = model
        samples = int(model.vis.quality.offsamples)
        model.vis.quality.offsamples = 0
        self.r = mujoco.Renderer(model, H, W)
        model.vis.quality.offsamples = samples
        self.r.enable_segmentation_rendering()
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0

    def __call__(self, data, camera):
        self.r.update_scene(data, camera, self.opt)
        seg = self.r.render()
        assert set(np.unique(seg[..., 1])) <= {-1, int(mujoco.mjtObj.mjOBJ_GEOM)}
        return seg[..., 0].copy()

    def close(self):
        self.r.close()


class _Silhouettes:
    """A part's silhouette: an RGB render in which only that part's geoms are visible.

    No id image is involved, so a defect of the id render cannot hide here. In a model copy of
    its own: every geom white under ambient light only, on MuJoCo's black background, and no
    multisampling, so each pixel is exactly background (0) or part (255).
    """

    def __init__(self, model):
        self.m = copy.copy(model)
        self.m.vis.quality.offsamples = 0
        self.m.vis.headlight.ambient[:] = 1.0
        self.m.vis.headlight.diffuse[:] = 0.0
        self.m.vis.headlight.specular[:] = 0.0
        self.m.light_active[:] = 0
        self.m.geom_matid[:] = -1
        self.m.geom_rgba[:] = 1.0
        self.drawn = model.geom_group <= 2  # MuJoCo's default groups
        self.r = mujoco.Renderer(self.m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0

    def __call__(self, data, camera, geoms):
        self.m.geom_group[:] = 5  # hidden
        self.m.geom_group[[g for g in geoms if self.drawn[g]]] = 0
        self.r.update_scene(data, camera, self.opt)
        img = self.r.render()
        assert np.isin(img, (0, 255)).all()
        return img.any(axis=-1)

    def close(self):
        self.r.close()


@pytest.fixture(scope="module")
def silhouettes(scene):
    _gl_or_skip()
    x = _Silhouettes(scene.model)
    yield x
    x.close()


@pytest.fixture(scope="module")
def own(scene):
    _gl_or_skip()
    o = _OwnIds(scene.model)
    yield o
    o.close()


@pytest.fixture(scope="module")
def states(cfg):
    """The 20 test scenes of spec §4 (seed 20261209; progress.md, 9 Dec)."""
    if not DATASET.exists():
        pytest.skip("needs the lab dataset (laptop_data/)")
    from twin import demo_data as dd

    data = dd.load_demo_data(DATASET)
    fit = json.loads(SPLIT.read_text())["fit"]
    rows = np.concatenate([data.rows(e) for e in fit])
    rng = np.random.default_rng(SEED)
    pick = rows[rng.choice(len(rows), size=20, replace=False)]
    lids = rng.uniform(0.0, 50.0 * DEG, size=20)
    g = ts.LaptopGeometry.from_config(cfg)
    xy = ts.hinge_xy_from_tcp(g.closed_lid_tcp, g.forward_yaw, g)
    print(
        "\ntest scenes (episode, frame, lid deg):",
        [
            (int(data.episode_index[r]), int(data.frame_index[r]), round(lid / DEG, 1))
            for r, lid in zip(pick, lids, strict=True)
        ],
    )
    return [
        ts.SceneState(
            laptop_xy=xy,
            laptop_yaw=g.forward_yaw,
            lid_angle=float(lid),
            q=data.joint_state[r, :6].copy(),
            gripper=1.0,
        )
        for r, lid in zip(pick, lids, strict=True)
    ]


def _subtree(model, root: str) -> set[int]:
    root_id = model.body(root).id
    out = set()
    for b in range(model.nbody):
        x = b
        while x not in (0, root_id):
            x = int(model.body_parentid[x])
        if x == root_id:
            out.add(b)
    return out


def _expected_geoms(model) -> dict[str, set[int]]:
    """Parts by name, independent of twin.render: robot = every geom under body ``base``."""
    robot = _subtree(model, "base")
    return {
        "robot": {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in robot},
        "lid": {model.geom("laptop_lid_box").id},
        "base": {model.geom("laptop_base_box").id, model.geom("laptop_battery").id},
        "table": {model.geom("table").id},
    }


# --- the camera config and the MJCF camera -------------------------------------------------------


def test_camera_config_values_are_labelled_placeholders(cameras):
    raw = json.loads(tc.DEFAULT_CAMERA_CONFIG.read_text())
    assert set(cameras) == set(tc.PHYSICAL_CAMERAS)
    for name in tc.PHYSICAL_CAMERAS:
        for key, leaf in raw[name].items():
            assert {"value", "unit", "source", "item"} <= set(leaf), (name, key)
            if key in ("fx", "fy", "cx", "cy"):
                assert leaf["source"] == "placeholder" and leaf["item"] == "O28"
                assert "not an estimate; for synthetic tests only" in leaf["note"]
            if key in ("position", "target", "up"):
                assert leaf["source"] == "placeholder" and leaf["item"] == "O28"
                assert "by eye; for synthetic tests only" in leaf["note"]
        K = cameras[name].intrinsics
        assert (K.fx, K.fy, K.cx, K.cy, K.width, K.height) == (600, 600, 319.5, 239.5, 640, 480)
    assert not cameras["d405_0_rgb"].attached and not cameras["d405_1_rgb"].attached
    wrist = cameras[WRIST]
    assert wrist.attached and wrist.body == "wrist_3_link" and wrist.T_EC.shape == (4, 4)


def test_look_at_gives_opencv_axes():
    T = tc.look_at([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    R = T[:3, :3]
    assert np.allclose(R[:, 2], [0, 0, -1]) and np.allclose(R[:, 1], [0, -1, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    K = OFF_CENTRE.K()
    uv, z = tc.project(K, T, np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.0]]))
    assert np.allclose(uv[0], [339.5, 224.5]) and np.allclose(z, 1.0)
    assert uv[1, 0] > uv[0, 0] and uv[1, 1] < uv[0, 1]  # world +x right, +y up in this view


def test_camera_mjcf_holds_the_exact_pinhole(cameras):
    cam = tc.Camera("d405_0_rgb", OFF_CENTRE, T_WC=cameras["d405_0_rgb"].T_WC)
    el = tc.camera_mjcf(cam)
    assert el.tag == "camera" and el.get("name") == "d405_0_rgb"
    root = ET.Element("mujoco")
    ET.SubElement(root, "worldbody").append(el)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert tuple(m.cam_resolution[0]) == (640, 480)
    sx, sy = m.cam_sensorsize[0]
    assert m.cam_intrinsic[0][0] == pytest.approx(610 * sx / 640)
    assert m.cam_intrinsic[0][1] == pytest.approx(590 * sy / 480)


def test_scene_has_the_physical_cameras_and_keeps_the_old_ones(scene, cfg):
    m = scene.model
    names = [m.camera(i).name for i in range(m.ncam)]
    assert {"overview", "side_approx", *tc.PHYSICAL_CAMERAS} <= set(names)
    assert m.body(int(m.cam_bodyid[m.camera(WRIST).id])).name == "wrist_3_link"
    for name in FIXED:
        assert m.cam_bodyid[m.camera(name).id] == 0
    root = ET.fromstring(scene.mjcf_xml())
    for name in ("overview", "side_approx"):
        el = next(c for c in root.iter("camera") if c.get("name") == name)
        assert el.get("mode") == "targetbody" and el.get("target") == "laptop_base"
        pos = [float(x) for x in el.get("pos").split()]
        assert pos == list(cfg.value(f"cameras.{name}"))


# --- C1: projection vs render, fixed cameras -----------------------------------------------------


def _radius(Z: float, ray_C: np.ndarray, diameter_px: float, f2: float) -> float:
    """Sphere radius whose image has the area-equivalent diameter ``diameter_px``.

    On the optical axis the image diameter is 2 f r / Z; at an angle theta off the axis the
    image is an ellipse whose area-equivalent diameter is larger by 1 / sqrt(cos theta).
    ``f2`` = fx + fy; ``ray_C`` = the direction to the centre in camera coordinates.
    """
    cos_theta = ray_C[2] / np.linalg.norm(ray_C)
    return Z * diameter_px * math.sqrt(cos_theta) / f2


def _wholly_in_view(p_C: np.ndarray, r: float, K: np.ndarray, near: float) -> bool:
    """Sphere (centre ``p_C`` in camera coordinates, radius ``r``) wholly in view (C2, run 3).

    Wholly beyond the near clipping plane (depth - r >= ``near``) and wholly inside the image:
    the tangent rays of the sphere in the x-z and the y-z plane bound its image exactly.
    """
    if p_C[2] - r < near:
        return False
    for axis, size in ((0, W), (1, H)):
        mid = math.atan2(p_C[axis], p_C[2])
        half = math.asin(r / math.hypot(p_C[axis], p_C[2]))
        for a in (mid - half, mid + half):
            if abs(a) >= math.pi / 2:
                return False
            if not -0.5 <= K[axis, axis] * math.tan(a) + K[axis, 2] <= size - 0.5:
                return False
    return True


def _marker_grid(cam: tc.Camera, rng, cols: int, rows: int, depth=(0.4, 2.0)):
    """One marker per grid cell: (name, centre in W, radius), diameter U(6.5, 11.5) px."""
    K = cam.intrinsics.K()
    Kinv = np.linalg.inv(K)
    f2 = cam.intrinsics.fx + cam.intrinsics.fy
    out = []
    for j in range(rows):
        for i in range(cols):
            u = rng.uniform(i * W / cols - 0.5 + 10, (i + 1) * W / cols - 0.5 - 10)
            v = rng.uniform(j * H / rows - 0.5 + 10, (j + 1) * H / rows - 0.5 - 10)
            Z = rng.uniform(*depth)
            ray_C = Kinv @ np.array([u, v, 1.0])
            r = _radius(Z, ray_C, rng.uniform(6.5, 11.5), f2)
            p_C = Z * ray_C
            p_W = cam.T_WC[:3, :3] @ p_C + cam.T_WC[:3, 3]
            out.append((f"marker_{len(out):02d}", p_W, r))
    return out


def _centroids(ms: MaskSet, names) -> np.ndarray:
    rows, cols = np.mgrid[0:H, 0:W]
    out = []
    for n in names:
        mk = ms.masks[n]
        if not mk.any():
            out.append((np.nan, np.nan, 0.0))
            continue
        out.append((cols[mk].mean(), rows[mk].mean(), 2.0 * math.sqrt(mk.sum() / math.pi)))
    return np.array(out)


@pytest.mark.parametrize("which", ["d405_0_rgb", "d405_1_rgb", "off_centre"])
def test_c1_markers_render_where_project_puts_them(cameras, which):
    """C1: 50 markers per camera; every mask centroid within 0.5 px of ``project()``."""
    _gl_or_skip()
    if which == "off_centre":
        cam = tc.Camera("d405_0_rgb", OFF_CENTRE, T_WC=cameras["d405_0_rgb"].T_WC)
    else:
        cam = cameras[which]
    rng = np.random.default_rng([SEED, ["d405_0_rgb", "d405_1_rgb", "off_centre"].index(which)])
    markers = _marker_grid(cam, rng, 10, 5)
    root = ET.Element("mujoco", model="wp31_c1")
    wb = ET.SubElement(root, "worldbody")
    wb.append(tc.camera_mjcf(cam))
    for name, p, r in markers:
        ET.SubElement(
            wb,
            "geom",
            name=name,
            type="sphere",
            size=repr(float(r)),
            pos=" ".join(repr(float(x)) for x in p),
            contype="0",
            conaffinity="0",
        )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    names = [n for n, _, _ in markers]
    with tr.TwinRenderer(m, H, W, extra_parts={n: (n,) for n in names}) as r:
        ms = r.render_masks(d, cam.name, parts=tuple(names))
    c = _centroids(ms, names)
    uv, z = tc.project(cam.intrinsics.K(), cam.T_WC, np.array([p for _, p, _ in markers]))
    err = np.linalg.norm(c[:, :2] - uv, axis=1)
    print(
        f"\nC1 {which}: 50 markers, diameter {np.nanmin(c[:, 2]):.1f}-{np.nanmax(c[:, 2]):.1f} px, "
        f"error median {np.nanmedian(err):.3f} px, max {np.nanmax(err):.3f} px"
    )
    assert (z > 0).all()
    assert not np.isnan(err).any(), f"{int(np.isnan(err).sum())} markers not rendered"
    assert c[:, 2].min() >= 6.0 and c[:, 2].max() <= 12.0  # the setup: 6-12 px
    assert err.max() <= 0.5


# --- C2: the attached camera ---------------------------------------------------------------------


@needs_data
def test_c2_wrist_camera_follows_the_arm(scene, cameras, states):
    """C2: 10 configurations x 20 markers; within 0.5 px using ``camera_pose_world``.

    Run 3 (10 Dec): a marker is in view only if it is wholly beyond MuJoCo's near clipping plane
    and wholly inside the image (``_wholly_in_view``); run 2 failed on markers that cannot be
    rendered (progress.md).
    """
    _gl_or_skip()
    root = ET.fromstring(scene.mjcf_xml())
    wb = root.find("worldbody")
    names = [f"marker_{k:02d}" for k in range(20)]
    for n in names:
        b = ET.SubElement(wb, "body", name=n, mocap="true", pos="0 0 -5")
        ET.SubElement(b, "geom", name=n, type="sphere", size="0.005", contype="0", conaffinity="0")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=scene.assets)
    # the parked markers (z = -5 m) enlarge stat.extent and so the near clipping plane
    # (vis.map.znear x extent); give the test model the scene's own statistics
    m.stat.extent = scene.model.stat.extent
    m.stat.center[:] = scene.model.stat.center
    near = float(m.vis.map.znear * m.stat.extent)  # depth of the near clipping plane [m]
    d = mujoco.MjData(m)
    robot = _expected_geoms(m)["robot"]
    gids = [m.geom(n).id for n in names]
    mocap = [int(m.body_mocapid[m.body(n).id]) for n in names]
    cam = cameras[WRIST]
    K = cam.intrinsics.K()
    Kinv = np.linalg.inv(K)
    f2 = cam.intrinsics.fx + cam.intrinsics.fy
    rng = np.random.default_rng([SEED, 2])
    rr, cc = np.mgrid[0:H, 0:W]
    own2 = _OwnIds(m)
    errs = []
    try:
        with tr.TwinRenderer(m, H, W, extra_parts={n: (n,) for n in names}) as r:
            for k, st in enumerate(states[:10]):
                scene.place(st)
                d.qpos[:] = scene.data.qpos
                d.mocap_pos[:] = (0.0, 0.0, -5.0)
                mujoco.mj_forward(m, d)
                T = tc.camera_pose_world(cam, d)
                ids = own2(d, WRIST)
                placed = []
                for cell in rng.permutation(30):
                    if len(placed) == 20:
                        break
                    i, j = int(cell) % 6, int(cell) // 6
                    for _ in range(50):
                        u = rng.uniform(i * W / 6 - 0.5 + 10, (i + 1) * W / 6 - 0.5 - 10)
                        v = rng.uniform(j * H / 5 - 0.5 + 10, (j + 1) * H / 5 - 0.5 - 10)
                        s = rng.uniform(6.5, 11.5)
                        rad = s / 2 + 2
                        disc = (cc - u) ** 2 + (rr - v) ** 2 <= rad * rad
                        if np.isin(ids[disc], list(robot)).any() or len(np.unique(ids[disc])) > 1:
                            continue
                        ray = T[:3, :3] @ (Kinv @ np.array([u, v, 1.0]))
                        ray /= np.linalg.norm(ray)
                        hit = mujoco.mj_ray(m, d, T[:3, 3], ray, None, 1, -1, np.zeros(1, np.int32))
                        t = rng.uniform(0.3, 0.7) * (min(hit, 1.5) if hit > 0 else 1.5)
                        p = T[:3, 3] + t * ray
                        p_C = (invert_T(T) @ np.r_[p, 1.0])[:3]
                        rad_m = _radius(p_C[2], p_C, s, f2)
                        if not _wholly_in_view(p_C, rad_m, K, near):
                            continue  # run 3: in front of the near plane nothing is rendered
                        placed.append((p, rad_m))
                        break
                assert len(placed) == 20, f"configuration {k}: only {len(placed)} markers placed"
                for (p, rad_m), gid, mid in zip(placed, gids, mocap, strict=True):
                    d.mocap_pos[mid] = p
                    m.geom_size[gid, 0] = rad_m
                    m.geom_rbound[gid] = rad_m
                mujoco.mj_forward(m, d)
                ms = r.render_masks(d, WRIST, parts=tuple(names))
                c = _centroids(ms, names)
                centres = np.array([p for p, _ in placed])
                uv, _ = tc.project(K, tc.camera_pose_world(cam, d), centres)
                e = np.linalg.norm(c[:, :2] - uv, axis=1)
                errs.append(e)
                print(
                    f"C2 configuration {k}: diameter {np.nanmin(c[:, 2]):.1f}-"
                    f"{np.nanmax(c[:, 2]):.1f} px, error max {np.nanmax(e):.3f} px, "
                    f"missing {int(np.isnan(e).sum())}"
                )
    finally:
        own2.close()
    errs = np.array(errs)
    med, top = np.nanmedian(errs), np.nanmax(errs)
    print(f"C2: 10 x 20 markers, error median {med:.3f} px, max {top:.3f} px")
    assert not np.isnan(errs).any(), f"{int(np.isnan(errs).sum())} markers not rendered"
    assert errs.max() <= 0.5


# --- C3: masks (and R4, report only) -------------------------------------------------------------


@needs_data
def test_c3_masks_partition_follow_the_geoms_and_round_trip(scene, renderer, own, states, tmp_path):
    m, d = scene.model, scene.data
    parts = _expected_geoms(m)
    hidden = {g for g in range(m.ngeom) if m.geom_group[g] >= 3}
    capsules = {m.geom(n).id for n in ("base_geom", *(f"{x}_geom" for x in ts.ARM_LINKS))}
    assert scene.robot_visual == "mesh" and capsules <= hidden
    assert any(m.geom_group[g] == 3 for g in parts["robot"])  # the gripper's collision geoms
    sets, areas = [], {cam: [] for cam in FIXED}
    for k, st in enumerate(states):
        scene.place(st)
        for cam in FIXED:
            ms = renderer.render_masks(d, cam, parts=SCENE_PARTS, image_id=f"wp31/s{k:02d}/{cam}")
            ids = own(d, cam)
            assert isinstance(ms, MaskSet) and ms.source == "render" and ms.camera == cam
            assert (ms.height, ms.width) == (H, W) and set(ms.masks) == set(SCENE_PARTS)
            for p, mk in ms.masks.items():
                assert mk.dtype == np.bool_ and mk.shape == (H, W) and ms.scores[p] == 1.0
            stack = np.stack([ms.masks[p] for p in ("robot", "lid", "base", "table", "background")])
            assert (stack.sum(axis=0) == 1).all(), (k, cam)
            assert np.array_equal(ms.masks["laptop"], ms.masks["lid"] | ms.masks["base"])
            for p, geoms in parts.items():
                assert set(np.unique(ids[ms.masks[p]]).tolist()) <= geoms, (k, cam, p)
                assert np.array_equal(ms.masks[p], np.isin(ids, list(geoms))), (k, cam, p)
            assert (ids[ms.masks["background"]] == -1).all()
            assert not np.isin(ids, list(hidden)).any(), (k, cam)
            sets.append(ms)
            areas[cam].append([int(ms.masks[p].sum()) for p in SCENE_PARTS])
    for cam in FIXED:  # R4, report only
        a = np.array(areas[cam])
        print(f"\nR4 {cam} mask areas over 20 scenes (px: min / median / max):")
        for i, p in enumerate(SCENE_PARTS):
            print(f"  {p:10s} {a[:, i].min():7d} {int(np.median(a[:, i])):7d} {a[:, i].max():7d}")
    save_masksets(sets, tmp_path / "render")
    back = load_masksets(tmp_path / "render")
    assert list(back) == [s.image_id for s in sets]
    for s in sets:
        b = back[s.image_id]
        assert b.source == "render" and b.scores == s.scores and list(b.masks) == list(s.masks)
        for p in s.masks:
            assert b.masks[p].dtype == np.bool_ and np.array_equal(b.masks[p], s.masks[p])
    s0 = sets[0]
    sam = MaskSet(
        image_id="laptop/ep999/d405_0_rgb/f0",
        camera=s0.camera,
        height=H,
        width=W,
        masks={"robot": np.roll(s0.masks["robot"], 3, axis=1), "laptop": s0.masks["laptop"].copy()},
        scores={"robot": 0.8, "laptop": 0.5},
        source="sam3",
        flags=("count_mismatch:laptop",),
    )
    ious = part_ious(sam, s0)
    assert set(ious) == {"robot", "laptop"} and ious["laptop"] == 1.0
    assert ious["robot"] == mask_iou(sam.masks["robot"], s0.masks["robot"])


# --- added after the multisampling defect (10 Dec; not a change to C3) --------------------------


@needs_data
def test_each_mask_lies_inside_its_parts_own_silhouette(scene, renderer, silhouettes, states):
    """Every part's mask in the full scene lies inside the silhouette of that part alone.

    Regression test for the defect found after run 3: the id image was multisampled, so pixels
    where two geoms meet got blended ids (stray gripper pixels on the laptop's front edge), and
    C3's reference had the same defect. The silhouettes come from RGB renders, not from ids.
    """
    m, d = scene.model, scene.data
    geoms = _expected_geoms(m)
    geoms["laptop"] = geoms["lid"] | geoms["base"]
    for link in tr.ROBOT_LINKS:
        body = m.body(link).id
        geoms[f"robot.{link}"] = {g for g in range(m.ngeom) if m.geom_bodyid[g] == body}
    outside, seen = {}, dict.fromkeys(geoms, 0)
    for st in states:
        scene.place(st)
        for cam in (*FIXED, WRIST):
            ms = renderer.render_masks(d, cam, parts=tuple(geoms))
            for p, ids in geoms.items():
                n = int((ms.masks[p] & ~silhouettes(d, cam, ids)).sum())
                seen[p] += bool(ms.masks[p].any())
                if n:
                    outside.setdefault((cam, p), []).append(n)
    print(f"\nsilhouettes: of {3 * len(states)} (scene, camera) pairs, each part shows in: {seen}")
    for (cam, p), ns in outside.items():
        print(f"  {cam} {p}: {min(ns)}-{max(ns)} px outside its silhouette in {len(ns)} scenes")
    assert all(seen[p] for p in ("robot", "lid", "base", "table", "robot.gripper"))
    assert not outside, {key: max(ns) for key, ns in outside.items()}


# --- C4: the TCP inside the robot ---------------------------------------------------------------


@needs_data
def test_c4_tcp_projects_inside_the_robot_mask(scene, renderer, cameras, states):
    m, d = scene.model, scene.data
    robot_bodies = _subtree(m, "base")
    nonrobot = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) not in robot_bodies]
    assert all(m.geom_group[g] == 0 for g in nonrobot)
    group0 = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    tcp = m.site("tcp").id
    tested = []
    for k, st in enumerate(states):
        scene.place(st)
        p = d.site_xpos[tcp].copy()
        for cam in FIXED:
            c = cameras[cam]
            (u, v), z = (x[0] for x in tc.project(c.intrinsics.K(), c.T_WC, p))
            if not (z > 0 and 0 <= u <= W - 1 and 0 <= v <= H - 1):
                continue
            o = c.T_WC[:3, 3]
            dist = float(np.linalg.norm(p - o))
            hit = mujoco.mj_ray(m, d, o, (p - o) / dist, group0, 1, -1, np.zeros(1, np.int32))
            if 0 <= hit < dist:
                continue
            robot = renderer.render_masks(d, cam, parts=("robot",)).masks["robot"]
            rr, cc = np.nonzero(robot)
            dmin = float(np.hypot(cc - u, rr - v).min()) if rr.size else math.inf
            tested.append((k, cam, round(dmin, 3)))
    print(f"\nC4: {len(tested)} (scene, camera) pairs tested; nearest robot pixel (px):", tested)
    assert len(tested) >= 1
    assert max(t[2] for t in tested) <= 2.0


# --- C5: lid sensitivity ------------------------------------------------------------------------


def test_c5_lid_mask_iou_falls_with_the_angle_change(scene, renderer):
    from twin.demo_data import HOME_JOINTS

    g = scene.geometry
    xy = ts.hinge_xy_from_tcp(g.closed_lid_tcp, g.forward_yaw, g)

    def lid(theta):
        scene.place(ts.SceneState(xy, g.forward_yaw, theta, HOME_JOINTS.copy(), 1.0))
        return renderer.render_masks(scene.data, "d405_1_rgb", parts=("lid",)).masks["lid"]

    deltas = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
    for theta in (10.0, 30.0, 45.0):
        ref = lid(theta * DEG)
        ious = [mask_iou(ref, lid((theta + dl) * DEG)) for dl in deltas]
        print(f"\nC5 theta {theta} deg: lid {int(ref.sum())} px; IoU over delta {deltas}:", ious)
        assert ref.sum() > 0
        assert ious[0] >= 0.99
        assert all(a > b for a, b in zip(ious, ious[1:], strict=False)), ious


# --- C8: a subset of the robot's links ----------------------------------------------------------


@needs_data
def test_c8_robot_subset_without_the_base_still_occludes(scene, renderer, states):
    others = tuple(link for link in tr.ROBOT_LINKS if link != "base")
    per_link = tuple(f"robot.{link}" for link in tr.ROBOT_LINKS)
    d = scene.data
    visible = 0
    for k, st in enumerate(states):
        scene.place(st)
        for cam in FIXED:
            full = renderer.render_masks(d, cam, parts=("robot",)).masks["robot"]
            ms = renderer.render_masks(
                d,
                cam,
                parts=("robot", *per_link, "table", "background", "lid", "base"),
                robot_links=others,
            )
            union = np.zeros((H, W), dtype=bool)
            for link in others:
                union |= ms.masks[f"robot.{link}"]
            assert np.array_equal(ms.masks["robot"], union), (k, cam)
            b = ms.masks["robot.base"]
            for p in ("robot", "table", "background", "lid", "base"):
                assert not (b & ms.masks[p]).any(), (k, cam, p)
            assert np.array_equal(ms.masks["robot"] | b, full), (k, cam)
            visible += int(b.any())
    print(f"\nC8: the robot's base is visible in {visible} of {2 * len(states)} (scene, camera)")
    assert visible >= 1


# --- render_masks: the interface ----------------------------------------------------------------


def test_render_masks_refuses_unknown_names_and_sizes(scene, renderer):
    scene.place(ts.SceneState(q=np.array([0.0, -1.2, 1.5, -1.9, -1.57, 0.4]), lid_angle=0.5))
    with pytest.raises(KeyError, match="no_such_part"):
        renderer.render_masks(scene.data, "d405_0_rgb", parts=("no_such_part",))
    with pytest.raises(ValueError, match="robot_links"):
        renderer.render_masks(scene.data, "d405_0_rgb", robot_links=("elbow_link",))
    with pytest.raises(KeyError):
        renderer.render_masks(scene.data, "no_such_camera")
    with tr.TwinRenderer(scene.model) as small:  # 192 x 320: masks are native size only
        with pytest.raises(ValueError, match="480"):
            small.render_masks(scene.data, "d405_0_rgb")
    default = renderer.render_masks(scene.data, "d405_0_rgb")
    assert tuple(default.masks) == ("robot", "laptop", "lid", "base")
