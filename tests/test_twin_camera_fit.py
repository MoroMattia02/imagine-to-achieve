"""WP 3.3: the camera fit from robot silhouettes, ``docs/thesis/wp33_camera_fit_spec.md``.

Unit tests on synthetic data only, at invented arm poses, so they need no lab dataset. The
acceptance runs (Part A, Part B) are ``scripts/camera_fit_run.py``; their criteria and their
reading are in ``docs/thesis/progress.md`` (10 Dec). The fits here are small (few frames, one
start), so that the file stays fast.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("scipy")

from twin import camera_fit as cf  # noqa: E402
from twin import cameras as tc  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.masks import MaskSet, mask_iou  # noqa: E402
from twin.render import ROBOT_LINKS, TwinRenderer  # noqa: E402
from twin.transforms import geodesic_angle, make_T, rotvec_to_matrix  # noqa: E402

MAIN, SIDE = "d405_0_rgb", "d405_1_rgb"
H, W = tc.DATASET_IMAGE_SIZE
DEG = math.pi / 180.0
# invented arm poses, in the range of the laptop demos
Q_MID = np.array([0.0, -1.7, 1.95, -1.7, -1.6, 0.0])
Q = Q_MID + np.random.default_rng(3).uniform(-1, 1, (8, 6)) * [0.15, 0.25, 0.45, 0.5, 0.1, 0.15]


@pytest.fixture(scope="module")
def placeholders():
    """The two fixed cameras at the WP 3.1 placeholder values (written out, so that a fitted
    camera in the config changes nothing here)."""
    k = tc.CameraIntrinsics(600.0, 600.0, 319.5, 239.5, 640, 480)
    up = [0.0, 0.0, 1.0]
    poses = {
        MAIN: tc.look_at([-0.95, 0.11, 0.65], [-0.15, -0.05, 0.0], up),
        SIDE: tc.look_at([0.14, 0.5, 0.6], [-0.32, -0.08, 0.03], up),
    }
    return {n: cf.CameraParams.from_camera(tc.Camera(n, k, T_WC=T)) for n, T in poses.items()}


@pytest.fixture(scope="module")
def gl():
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    try:  # environment check only
        mujoco.Renderer(m, height=8, width=8).close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL context for off-screen rendering: {exc!r}")


def _off_centre(p: cf.CameraParams) -> cf.CameraParams:
    return cf.CameraParams(p.T_WC, 620.0, 341.0, 226.0)


def _moved(p: cf.CameraParams, *, rot=(0.0, 0.0, 0.0), pos=(0.0, 0.0, 0.0), f=1.0, c=(0.0, 0.0)):
    T = make_T(p.T_WC[:3, :3] @ rotvec_to_matrix(np.array(rot) * DEG), p.T_WC[:3, 3] + pos)
    return cf.CameraParams(T, p.f * f, p.cx + c[0], p.cy + c[1])


# --- parameters ----------------------------------------------------------------------------------


def test_the_parameter_vector_round_trips(placeholders):
    ref = placeholders[MAIN]
    x = np.array([0.02, -0.05, 0.01, 0.03, -0.02, 0.04, 587.0, 331.0, 228.0])
    p = cf.from_vector(x, ref.T_WC)
    assert np.allclose(cf.to_vector(p, ref.T_WC), x, atol=1e-12)
    assert (p.f, p.cx, p.cy) == (587.0, 331.0, 228.0)
    q = cf.from_vector(cf.to_vector(ref, ref.T_WC), ref.T_WC)
    assert np.allclose(q.T_WC, ref.T_WC, atol=1e-14)
    cam = p.to_camera(MAIN)
    assert (cam.intrinsics.fx, cam.intrinsics.fy) == (587.0, 587.0)
    assert (cam.intrinsics.cx, cam.intrinsics.cy) == (331.0, 228.0)
    assert (cam.intrinsics.width, cam.intrinsics.height) == (640, 480)


def test_the_vector_is_the_pose_relative_to_the_reference(placeholders):
    ref = placeholders[SIDE]
    p = cf.from_vector(np.array([0.0, 0.0, 0.1, 0.02, 0, 0, 600, 319.5, 239.5]), ref.T_WC)
    assert geodesic_angle(p.T_WC[:3, :3], ref.T_WC[:3, :3]) == pytest.approx(0.1)
    assert np.allclose(p.T_WC[:3, 3] - ref.T_WC[:3, 3], 0.02 * ref.T_WC[:3, 0])  # camera x


# --- the fast silhouette renderer ----------------------------------------------------------------


@pytest.fixture(scope="module")
def slow_masks(gl):
    """The reference: ``TwinRenderer.render_masks`` on a scene compiled with the camera."""

    def run(name, params, links, q):
        scene = ts.LaptopScene(cameras={name: params.to_camera(name)})
        for g in range(scene.model.ngeom):  # the robot alone
            if scene.model.geom(g).name in ("table", *_LAPTOP):
                scene.model.geom_group[g] = 5
        out = []
        with TwinRenderer(scene.model, H, W) as r:
            for x in q:
                scene.data.qpos[:6] = x
                mujoco.mj_forward(scene.model, scene.data)
                ms = r.render_masks(scene.data, name, parts=("robot",), robot_links=links)
                out.append(ms.masks["robot"])
        return np.array(out)

    return run


_LAPTOP = ("laptop_base_box", "laptop_battery", "laptop_lid_box")


@pytest.mark.parametrize("name", [MAIN, SIDE])
@pytest.mark.parametrize("off_centre", [False, True])
def test_the_fast_renderer_equals_render_masks(placeholders, slow_masks, name, off_centre):
    """Same pixels as WP 3.1's tested renderer, at a camera set after compiling."""
    p = _off_centre(placeholders[name]) if off_centre else placeholders[name]
    links = cf.ROBOT_LINKS_SEEN[name]
    with cf.SilhouetteRenderer(name, links, Q[:3]) as r:
        r.masks(placeholders[MAIN])  # another camera first: nothing of it may stay behind
        got = r.masks(p)
    want = slow_masks(name, p, links, Q[:3])
    assert want.any(axis=(1, 2)).all()
    assert np.array_equal(got, want)


def test_excluded_links_hide_but_do_not_count(placeholders, gl):
    links = ("gripper", "upper_arm_link")
    p = placeholders[MAIN]
    with cf.SilhouetteRenderer(MAIN, links, Q[:3]) as r:
        part, labels = r.masks(p), r.labels(p)
    with cf.SilhouetteRenderer(MAIN, ROBOT_LINKS, Q[:3]) as r:
        full, full_labels = r.masks(p), r.labels(p)
    for k in range(3):
        want = np.isin(full_labels[k], [1 + ROBOT_LINKS.index(x) for x in links])
        assert np.array_equal(part[k], want)
        assert part[k].sum() < full[k].sum()
    assert set(np.unique(labels)) == {0, 1, 2}


def test_the_loss_counts_only_the_counted_links(placeholders, gl):
    """The observed mask of the counted links, against the render of the same camera: loss 0."""
    p = placeholders[SIDE]
    links = cf.ROBOT_LINKS_SEEN[SIDE]
    assert "shoulder_link" not in links and "upper_arm_link" not in links
    with cf.SilhouetteRenderer(SIDE, ROBOT_LINKS, Q[:4]) as r:
        lab = r.labels(p)
    seen = np.isin(lab, [1 + ROBOT_LINKS.index(x) for x in links])
    assert ((lab > 0) & ~seen).any()  # an excluded link is in view
    with cf.SilhouetteRenderer(SIDE, links, Q[:4]) as r:
        assert cf.loss(r, p, seen) == 0.0


def test_the_iou_is_the_mask_iou(placeholders, gl):
    p = placeholders[MAIN]
    q = _moved(p, rot=(0.0, 1.0, 0.0))
    with cf.SilhouetteRenderer(MAIN, ROBOT_LINKS, Q[:3]) as r:
        a, b, ious = r.masks(p), r.masks(q), r.ious(p, r.masks(q))
        assert cf.loss(r, p, b) == pytest.approx(1 - np.mean(ious))
    assert ious == pytest.approx([mask_iou(x, y) for x, y in zip(a, b, strict=True)])
    assert 0.5 < ious.min() and ious.max() < 0.99


# --- the synthetic noise -------------------------------------------------------------------------


def _labels(n=1200):
    """Two linked squares (labels 1 and 2), away from the border."""
    lab = np.zeros((n, 60, 80), dtype=np.uint8)
    lab[:, 10:40, 10:40] = 1
    lab[:, 10:40, 40:70] = 2
    return lab


def test_noise_changes_the_masks_by_the_expected_amount():
    lab = _labels()
    clean = lab > 0
    noisy = cf.noisy_masks(lab, np.random.default_rng(0))
    h, w = 30, 60
    grown, shrunk = (h + 4) * (w + 4) - 4 * 3, (h - 4) * (w - 4)  # minus 3 px at each corner
    same = [np.array_equal(a, b) for a, b in zip(clean, noisy, strict=True)]
    assert np.mean(same) == pytest.approx(0.9 / 3, abs=0.05)  # no drop and 0 px
    size = noisy.sum(axis=(1, 2))
    assert size.max() == grown
    assert np.mean(size == grown) == pytest.approx(0.9 / 6, abs=0.04)
    assert np.mean(size == shrunk) == pytest.approx(0.9 / 6, abs=0.04)
    dropped = [not m[:, :35].any() or not m[:, 45:].any() for m in noisy]
    assert np.mean(dropped) == pytest.approx(0.1, abs=0.04)
    twice = cf.noisy_masks(lab, np.random.default_rng(0), max_px=4, p_drop=0.2)
    assert twice.sum(axis=(1, 2)).max() > size.max()
    again = cf.noisy_masks(lab, np.random.default_rng(0))
    assert np.array_equal(noisy, again)


def test_the_image_border_is_not_a_boundary():
    lab = np.zeros((200, 40, 40), dtype=np.uint8)
    lab[:, :20, :] = 1  # cut by three borders
    noisy = cf.noisy_masks(lab, np.random.default_rng(1), p_drop=0.0)
    rows = noisy.any(axis=2).sum(axis=1)
    assert set(rows) == {18, 19, 20, 21, 22}
    assert noisy[:, :18].all()


def test_a_dropped_link_shows_in_the_frame():
    lab = _labels(50)
    lab[:, 10:40, 40:70] = 1  # link 2 is counted but never visible
    noisy = cf.noisy_masks(lab, np.random.default_rng(2), max_px=0, p_drop=1.0)
    assert not noisy.any()  # so link 1, the only visible one, is the one removed


# --- the fit -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", [MAIN, SIDE])
def test_clean_masks_from_the_true_start_give_the_truth(placeholders, gl, name):
    links = cf.ROBOT_LINKS_SEEN[name]
    truth = placeholders[name]
    with cf.SilhouetteRenderer(name, links, Q) as r:
        masks = r.masks(truth)
    fit = cf.fit_camera(name, links, Q, masks, truth, n_starts=1)
    e = cf.reprojection(fit.params, truth, _grid())
    assert e.max() <= 0.05
    assert fit.loss == 0.0


def _grid():
    return cf.workspace_grid(ts.LaptopGeometry.from_config(ts.load_scene_config()))


def test_a_wrong_pose_is_recovered_with_known_intrinsics(placeholders, gl):
    """A1 in small: an optimiser that returns its start fails here."""
    truth = placeholders[MAIN]
    with cf.SilhouetteRenderer(MAIN, ROBOT_LINKS, Q) as r:
        masks = r.masks(truth)
    start = _moved(truth, rot=(1.5, -2.0, 1.0), pos=(0.03, -0.02, 0.02))
    fit = cf.fit_camera(MAIN, ROBOT_LINKS, Q, masks, start, known_intrinsics=True, n_starts=1)
    pos, rot = cf.pose_errors(fit.params, truth)
    assert (fit.params.f, fit.params.cx, fit.params.cy) == (truth.f, truth.cx, truth.cy)
    assert pos <= 0.003 and rot <= 0.1 * DEG
    assert np.median(cf.reprojection(fit.params, truth, _grid())) <= 0.5
    assert len(fit.starts) == 1 and fit.n_evals > 100 and fit.ious.shape == (len(Q),)


def test_wrong_intrinsics_are_recovered(placeholders, gl):
    """A2 in small, at an off-centre principal point: swapping cx and cy fails here."""
    truth = _off_centre(placeholders[MAIN])
    with cf.SilhouetteRenderer(MAIN, ROBOT_LINKS, Q) as r:
        masks = r.masks(truth)
    start = _moved(truth, rot=(-1.0, 1.0, 1.0), pos=(-0.02, 0.02, 0.01), f=1.06, c=(12.0, -9.0))
    fit = cf.fit_camera(MAIN, ROBOT_LINKS, Q, masks, start, n_starts=1)
    e = cf.reprojection(fit.params, truth, _grid())
    assert np.median(e) <= 1.0 and e.max() <= 3.0
    assert fit.params.f == pytest.approx(truth.f, rel=0.015)
    assert abs(fit.params.cx - truth.cx) <= 5 and abs(fit.params.cy - truth.cy) <= 5


def test_the_best_start_wins(placeholders, gl):
    truth = placeholders[MAIN]
    with cf.SilhouetteRenderer(MAIN, ROBOT_LINKS, Q[:4]) as r:
        masks = r.masks(truth)
    quick = cf.Schedule(coarse=((8.0, 60),), full=((1.0, 30),), max_rounds=1)
    fit = cf.fit_camera(MAIN, ROBOT_LINKS, Q[:4], masks, truth, n_starts=4, schedule=quick, seed=5)
    assert len(fit.starts) == 4
    refined = [s for s in fit.starts if s.loss is not None]
    assert len(refined) == 2
    assert fit.loss == min(s.loss for s in refined)
    coarse = sorted(s.loss_coarse for s in fit.starts)
    assert sorted(s.loss_coarse for s in refined) == coarse[:2]
    again = cf.fit_camera(
        MAIN, ROBOT_LINKS, Q[:4], masks, truth, n_starts=4, schedule=quick, seed=5
    )
    assert np.array_equal(again.params.T_WC, fit.params.T_WC)


def test_perturb_stays_in_its_ranges(placeholders):
    p = placeholders[MAIN]
    rng = np.random.default_rng(0)
    many = [cf.perturb(p, rng) for _ in range(300)]
    dp = np.array([q.T_WC[:3, 3] - p.T_WC[:3, 3] for q in many])
    ang = np.array([geodesic_angle(q.T_WC[:3, :3], p.T_WC[:3, :3]) for q in many]) / DEG
    f = np.array([q.f / p.f - 1 for q in many])
    c = np.array([[q.cx - p.cx, q.cy - p.cy] for q in many])
    for x, lim in ((dp, 0.05), (ang, 5.0), (f, 0.1), (c, 20.0)):
        assert 0.9 * lim < np.abs(x).max() <= lim
    known = cf.perturb(p, rng, known_intrinsics=True)
    assert (known.f, known.cx, known.cy) == (p.f, p.cx, p.cy)


# --- the measures --------------------------------------------------------------------------------


def test_a_one_degree_error_moves_the_workspace(placeholders):
    p = placeholders[MAIN]
    g = _grid()
    assert np.all(cf.reprojection(p, p, g) == 0)
    e = cf.reprojection(p, _moved(p, rot=(0.0, 1.0, 0.0)), g)
    assert e.min() > 0
    assert 0.5 < np.median(e) / (p.f * math.tan(DEG)) < 2.0
    assert np.allclose(e, cf.reprojection(_moved(p, rot=(0.0, 1.0, 0.0)), p, g))


def test_points_behind_a_camera_are_infinitely_far_off(placeholders):
    p = placeholders[MAIN]
    back = _moved(p, rot=(0.0, 180.0, 0.0))
    assert np.isinf(cf.reprojection(p, back, _grid())).all()


def test_the_workspace_grid_spans_the_laptop():
    g = ts.LaptopGeometry.from_config(ts.load_scene_config())
    pts = cf.workspace_grid(g)
    assert pts.shape == (27, 3)
    assert sorted(set(np.round(pts[:, 2], 12))) == [0.0, 0.15, 0.3]
    floor = pts[pts[:, 2] == 0]
    R, p = ts.laptop_base_pose(
        g, ts.hinge_xy_from_tcp(g.closed_lid_tcp, g.forward_yaw, g), g.forward_yaw
    )
    u = np.array([math.cos(g.forward_yaw), math.sin(g.forward_yaw)])
    v = np.array([-u[1], u[0]])
    along, across = (floor[:, :2] - p[:2]) @ u, (floor[:, :2] - p[:2]) @ v
    assert along.min() == pytest.approx(-0.10) and across.max() == pytest.approx(g.width / 2 + 0.10)
    assert along.max() == pytest.approx(g.depth * math.cos(g.base_tilt) + 0.10, abs=1e-3)
    assert across.min() == pytest.approx(-(g.width / 2 + 0.10))


def test_pose_errors(placeholders):
    p = placeholders[MAIN]
    pos, rot = cf.pose_errors(_moved(p, rot=(0, 0, 2.0), pos=(0.003, 0, 0.004)), p)
    assert pos == pytest.approx(0.005) and rot == pytest.approx(2.0 * DEG)


# --- Step 0b: the frames -------------------------------------------------------------------------


def _maskset(robot=None, laptop=None, camera=MAIN):
    masks = {}
    for name, box in (("robot", robot), ("laptop", laptop)):
        if box is not None:
            m = np.zeros((H, W), dtype=bool)
            for x0, y0, x1, y1 in box:
                m[y0:y1, x0:x1] = True
            masks[name] = m
    return MaskSet(
        "laptop/ep002/" + camera + "/f9", camera, H, W, masks, dict.fromkeys(masks, 1.0), "sam3"
    )


SHOULDER = cf.SHOULDER_BOX[MAIN]


@pytest.mark.parametrize(
    ("robot", "laptop", "reason"),
    [
        ([SHOULDER, (400, 0, 500, 200)], [(100, 250, 500, 400)], None),
        ([SHOULDER, (400, 0, 500, 200)], [(100, 232, 500, 400)], None),  # 11 px apart
        ([SHOULDER, (400, 0, 500, 200)], [(100, 226, 500, 400)], "touching"),  # 5 px
        ([SHOULDER, (400, 0, 500, 300)], [(100, 250, 500, 400)], "touching"),
        ([SHOULDER, (400, 0, 500, 200)], None, "no laptop"),
        (None, [(100, 250, 500, 400)], "no robot"),
        ([(400, 0, 500, 200)], [(100, 250, 500, 400)], "links"),
    ],
)
def test_a_frame_is_kept_only_if_it_is_usable(robot, laptop, reason):
    assert cf.reject_reason(_maskset(robot, laptop)) == reason


def test_on_the_side_camera_the_shoulder_must_not_be_in_the_mask():
    arm, lap = (300, 0, 400, 100), [(200, 200, 400, 400)]
    assert cf.reject_reason(_maskset([arm], lap, SIDE)) is None
    assert cf.reject_reason(_maskset([arm, cf.SHOULDER_BOX[SIDE]], lap, SIDE)) == "links"


def test_farthest_point_order_is_spread_out_and_repeatable():
    q = np.random.default_rng(0).uniform(-1, 1, (200, 6))
    order = cf.farthest_point_order(q, 40, seed=0)
    assert len(order) == len(set(order)) == 40
    assert order == cf.farthest_point_order(q, 40, seed=0)
    assert order[:10] == cf.farthest_point_order(q, 10, seed=0)
    d = np.linalg.norm(q - q[order[0]], axis=1)
    assert order[1] == int(np.argmax(d))
    assert len(cf.farthest_point_order(q[:5], 40, seed=0)) == 5


def test_tcp_speed_is_the_two_sided_mean():
    q = np.linspace(Q_MID, Q_MID + [0.1, 0, 0, 0, 0, 0], 21)
    v = cf.tcp_speed(q)
    assert np.isinf(v[[0, 1, -2, -1]]).all()
    from twin.robot import fk

    r = np.linalg.norm(fk(Q_MID)[:2, 3])  # joint 0 turns the TCP about the base's z axis
    assert v[2:-2] == pytest.approx(r * 0.1 / 20 * 30, rel=1e-3)


SPLIT = {"fit": [2, 4, 5], "calibration": [0, 1, 3]}


def test_the_sets_keep_the_halves_apart():
    fit = [(2, 10), (4, 20), (5, 30)]
    cal = [(0, 5), (1, 6)]
    a, b = cf.build_sets(fit, cal, SPLIT, n_fit=2, n_held_out=2)
    assert a == [(2, 10), (4, 20)] and b == [(0, 5), (1, 6)]
    assert not set(a) & set(b)
    with pytest.raises(ValueError, match="calibration half"):
        cf.build_sets([*fit, (1, 6)], cal, SPLIT, n_fit=4)
    with pytest.raises(ValueError, match="fitting half"):
        cf.build_sets(fit, [*cal, (4, 20)], SPLIT)
    with pytest.raises(ValueError, match="fitting half"):
        cf.build_sets(fit, fit, SPLIT)


# --- writing the result --------------------------------------------------------------------------


def test_a_fit_goes_into_the_config_and_comes_back(placeholders, tmp_path):
    raw = json.loads(tc.DEFAULT_CAMERA_CONFIG.read_text())
    p = _off_centre(_moved(placeholders[MAIN], rot=(2.0, -1.0, 3.0), pos=(0.01, 0.02, -0.01)))
    new = cf.write_fit(raw, MAIN, p, "WP 3.3 fit, 2026-12-10, 32 frames", "0.4 px (B2)")
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps(new))
    cam = tc.load_cameras(path)[MAIN]
    assert np.allclose(cam.T_WC, p.T_WC, atol=1e-9)
    assert (cam.intrinsics.fx, cam.intrinsics.fy) == (p.f, p.f)
    assert (cam.intrinsics.cx, cam.intrinsics.cy) == (p.cx, p.cy)
    for key in ("fx", "fy", "cx", "cy", "position", "target", "up"):
        leaf = new[MAIN][key]
        assert leaf["source"].startswith("WP 3.3 fit") and "0.4 px (B2)" in leaf["uncertainty"]
        assert "placeholder" not in leaf["note"]
    assert new[SIDE] == raw[SIDE] and new["d435_rgb"] == raw["d435_rgb"]
    new[MAIN]["fx"]["source"] = "a guess"
    path.write_text(json.dumps(new))
    with pytest.raises(ValueError, match="unknown source"):
        tc.load_cameras(path)
