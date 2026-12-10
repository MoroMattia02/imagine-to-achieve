"""Headless rendering of the twin: RGB and rendered masks (milestones T0 and T4).

T0 (done, WP 1.1): off-screen RGB frames from a named MJCF camera with ``mujoco.Renderer``,
192x320 by default (the Ctrl-World view size). Backend: ``MUJOCO_GL=egl`` on Linux (set by
tests/conftest.py for pytest), MuJoCo's default GL on Windows; EGL on the GH200 nodes (check).

WP 3.1 (``docs/thesis/wp31_cameras_spec.md`` §3): ``render_masks`` returns **visible-part masks**
in WP 4.3's format (``twin.masks.MaskSet``, ``source="render"``, native 480x640, score 1.0), from
MuJoCo's segmentation rendering (per pixel, the geom it shows). Geoms are assigned to parts:

- the robot links ``ROBOT_LINKS``: every geom of a UR5 link body (``base``, the six arm links)
  or of the gripper body with its mount (``gripper``), found by walking up the body tree;
- ``lid``: ``laptop_lid_box``; ``base``: ``laptop_base_box`` and the battery capsule
  ``laptop_battery``; ``table``: ``table`` (``SCENE_GEOMS``);
- ``background``: no geom;
- extra parts named by geom (``extra_parts``, e.g. test markers).

Derived parts: ``robot`` is the union of the selected links (``robot_links``, all by default),
``laptop`` is ``lid | base``, and ``robot.<link>`` is one link's mask. Only geoms the RGB render
shows count: one ``MjvOption`` serves both renders (MuJoCo's default geom groups 0-2, sites
hidden), so the gripper's collision geoms (group 3) and the hidden capsules (mesh mode) never
appear. A part hidden behind another is not in its mask, as with SAM 3. Excluded links are drawn
(they still occlude) but not counted. A visible geom that belongs to no part raises.

The id image is drawn **without multisampling**, in a GL context of its own (``geom_ids``).
MuJoCo's default 4x multisampling averages the samples' colours, and in an id image the colour is
the geom id. Where two geoms touch or nearly touch (the laptop on the table, the lid on the base),
a pixel can so get the id of a geom that is not there (found 10 Dec, WP 3.1: about 96 "gripper"
pixels on the laptop's front edge). The RGB stays antialiased.
"""

from __future__ import annotations

import numpy as np

from twin.cameras import DATASET_IMAGE_SIZE
from twin.masks import MaskSet

ROBOT_LINKS = (
    "base",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "gripper",
)
LINK_PREFIX = "robot."  # per-link parts: robot.base, ..., robot.gripper
SCENE_GEOMS = {
    "lid": ("laptop_lid_box",),
    "base": ("laptop_base_box", "laptop_battery"),
    "table": ("table",),
}
DERIVED_PARTS = ("robot", "laptop", "background")
DEFAULT_PARTS = ("robot", "laptop", "lid", "base")
_UNASSIGNED = -2


class TwinRenderer:
    """Off-screen renderer for one ``MjModel``; reuse it across frames and cameras.

    The OpenGL contexts are costly, so each is created once: one for RGB (antialiased), and one
    for the id image of the masks (not), on first use. The rendered state is whatever ``data``
    holds: call ``mj_forward`` (or ``mj_kinematics``) after changing ``qpos``. Rendering never
    modifies ``data``. ``extra_parts`` maps a part name to geom names, for geoms that are not
    robot, laptop or table (e.g. test markers). Masks need ``height, width = 480, 640``.
    """

    def __init__(
        self,
        model,
        height: int = 192,
        width: int = 320,
        *,
        extra_parts: dict[str, tuple[str, ...]] | None = None,
    ):
        import mujoco

        self._mujoco = mujoco
        self.model = model
        self.height = height
        self.width = width
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._id_renderer = None  # unsampled, made on the first geom_ids call
        self.scene_option = mujoco.MjvOption()  # default geom groups (0-2 drawn), no sites
        self.scene_option.sitegroup[:] = 0
        self.extra_parts = dict(extra_parts or {})
        clash = set(self.extra_parts) & {*SCENE_GEOMS, *DERIVED_PARTS}
        if clash or any(p.startswith(LINK_PREFIX) for p in self.extra_parts):
            raise ValueError(f"extra part names clash with the scene's parts: {sorted(clash)}")
        # element keys: robot.<link> for the links (the laptop's "base" is a part of its own)
        self._elements = (*(LINK_PREFIX + x for x in ROBOT_LINKS), *SCENE_GEOMS, *self.extra_parts)
        self._index = {e: i for i, e in enumerate(self._elements)}
        self._lut = self._geom_elements()

    def _geom_elements(self) -> np.ndarray:
        """Per geom id + 1 (0 = background): the element index, or ``_UNASSIGNED``."""
        m = self.model
        names = {m.geom(g).name: g for g in range(m.ngeom)}
        lut = np.full(m.ngeom + 1, _UNASSIGNED, dtype=np.int64)
        lut[0] = -1  # background
        link_of_body = {}
        for b in range(m.nbody):
            x = b
            while x != 0 and m.body(x).name not in ROBOT_LINKS:
                x = int(m.body_parentid[x])
            if x != 0:
                link_of_body[b] = self._index[LINK_PREFIX + m.body(x).name]
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b in link_of_body:
                lut[g + 1] = link_of_body[b]
        for part, geoms in (*SCENE_GEOMS.items(), *self.extra_parts.items()):
            for name in geoms:
                if name in names:
                    if lut[names[name] + 1] != _UNASSIGNED:
                        raise ValueError(f"geom {name!r} is in two parts")
                    lut[names[name] + 1] = self._index[part]
        return lut

    def _check_camera(self, camera: str) -> None:
        mj = self._mujoco
        if mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_CAMERA, camera) < 0:
            names = [self.model.camera(i).name for i in range(self.model.ncam)]
            raise KeyError(f"no camera {camera!r} in the model; cameras: {names}")

    def render(self, data, camera: str) -> np.ndarray:
        """RGB ``(H, W, 3)`` uint8 from the MJCF camera named ``camera`` (a new array each call).

        Geom groups 0-2 are drawn (MuJoCo's default); sites are hidden (WP 3.1), so the RGB shows
        the same objects as ``render_masks``.
        """
        self._check_camera(camera)
        self._renderer.update_scene(data, camera=camera, scene_option=self.scene_option)
        return self._renderer.render()

    def _make_id_renderer(self):
        """A segmentation renderer without multisampling (``offsamples`` is read at creation)."""
        quality = self.model.vis.quality
        samples = int(quality.offsamples)
        quality.offsamples = 0
        try:
            r = self._mujoco.Renderer(self.model, height=self.height, width=self.width)
        finally:
            quality.offsamples = samples
        r.enable_segmentation_rendering()
        return r

    def geom_ids(self, data, camera: str) -> np.ndarray:
        """``int32 (H, W)``: the geom id each pixel shows, -1 for none (segmentation render).

        Drawn without multisampling (module docstring): every id is that of the geom at the
        pixel's centre, never a blend of two.
        """
        self._check_camera(camera)
        if self._id_renderer is None:
            self._id_renderer = self._make_id_renderer()
        r = self._id_renderer
        r.update_scene(data, camera=camera, scene_option=self.scene_option)
        seg = r.render()
        types = seg[..., 1]
        other = (types != -1) & (types != int(self._mujoco.mjtObj.mjOBJ_GEOM))
        if other.any():
            raise ValueError(f"non-geom objects visible: types {np.unique(types[other])}")
        return seg[..., 0].copy()

    def _part_names(self, parts) -> tuple[str, ...]:
        parts = tuple(parts)
        for p in parts:
            if p not in self._index and p not in DERIVED_PARTS:
                hint = f" (a link's mask is {LINK_PREFIX}{p})" if p in ROBOT_LINKS else ""
                raise KeyError(f"unknown part {p!r}{hint}")
        if len(set(parts)) != len(parts):
            raise ValueError(f"parts repeated: {parts}")
        return parts

    def render_masks(
        self,
        data,
        camera: str,
        *,
        parts=DEFAULT_PARTS,
        robot_links=None,
        image_id: str | None = None,
    ) -> MaskSet:
        """Visible-part masks of ``camera`` (a physical camera name) as a ``MaskSet``.

        ``parts``: any of ``robot``, ``laptop``, ``lid``, ``base`` (the laptop base), ``table``,
        ``background``, ``robot.<link>`` (one link of ``ROBOT_LINKS``) and the extra parts.
        ``robot_links``: the links counted in ``robot`` (default: all); the others are still
        drawn and occlude (O42). ``source="render"``, 480x640, score 1.0 per part;
        ``image_id`` defaults to ``render/<camera>``.
        """
        if (self.height, self.width) != DATASET_IMAGE_SIZE:
            raise ValueError(
                f"masks are native size {DATASET_IMAGE_SIZE} (480 x 640); this renderer is "
                f"{self.height} x {self.width}"
            )
        links = ROBOT_LINKS if robot_links is None else tuple(robot_links)
        bad = [x for x in links if x not in ROBOT_LINKS]
        if bad:
            raise ValueError(f"robot_links: unknown links {bad}; links are {ROBOT_LINKS}")
        parts = self._part_names(parts)
        ids = self.geom_ids(data, camera)
        elem = self._lut[ids + 1]
        if (elem == _UNASSIGNED).any():
            unknown = np.unique(ids[elem == _UNASSIGNED])
            lost = sorted({self.model.geom(int(g)).name for g in unknown})
            raise ValueError(f"visible geoms belong to no part: {lost}")
        masks = {}
        for p in parts:
            if p == "robot":
                masks[p] = np.isin(elem, [self._index[LINK_PREFIX + x] for x in links])
            elif p == "laptop":
                masks[p] = (elem == self._index["lid"]) | (elem == self._index["base"])
            elif p == "background":
                masks[p] = ids == -1
            else:  # a link (robot.<link>), lid, base, table or an extra part
                masks[p] = elem == self._index[p]
        return MaskSet(
            image_id=f"render/{camera}" if image_id is None else image_id,
            camera=camera,
            height=self.height,
            width=self.width,
            masks=masks,
            scores={p: 1.0 for p in parts},
            source="render",
        )

    def close(self) -> None:
        """Free both OpenGL contexts."""
        self._renderer.close()
        if self._id_renderer is not None:
            self._id_renderer.close()
            self._id_renderer = None

    def __enter__(self) -> TwinRenderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
