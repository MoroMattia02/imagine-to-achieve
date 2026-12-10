"""Load and check the recorded laptop dataset in the lab's LeRobot v3 layout (WP 6.1, G2).

The checker asserts the layout *as found* in ``close_desktop_lerobot_joint_3cam`` on 30 Nov 2026
(``docs/thesis/data_inventory.md`` section 2), so that a different file, or a wrong assumption in
the twin, fails loudly instead of sitting silently in both the code and its tests:

- ``meta/info.json``: LeRobot ``v3.0``, ``robot_type`` ur5, 30 fps; ``observation.state`` and
  ``action`` are 7 x float32 named ``x_pos y_pos z_pos r_x r_y r_z gripper_qpos`` (absolute EEF
  poses in m and rad, rotation vector, not a quaternion); three cameras ``d405_0_rgb``,
  ``d405_1_rgb``, ``d435_rgb``, each AV1 640x480 yuv420p at 30 fps, RGB, no depth;
- rows: ``frame_index`` 0..L-1 per episode, ``timestamp = frame_index / fps``, ``next.done`` on
  the last frame, ``index`` contiguous; the episode table's lengths agree;
- cameras aligned: per episode the same ``from_timestamp`` for all three, ``(to - from) fps = L``,
  episodes back to back in each file;
- gripper = k/255 in [0, 1]; positions within the UR5's reach; ``|r| <= 3.31`` (above pi occurs:
  each episode was unwrapped on 6 Jun, so rotations must be compared by geodesic angle);
- the **home-target rows** (V25): frame 0 and the last two frames of every episode command the
  joints ``HOME_JOINTS``, and only they do;
- the joint backup (``*.bak_joint_to_eef_20260606``): same rows, joints ``joint_0..5``, and the
  UR5 FK of its joint action equals the EEF action (home rows excepted);
- optionally the videos (``VideoTools``): codec, size, fps and frame count by ffprobe, and RGB
  order and frame indexing against the lab's decoded PNG of frame 0.

``rotvec_branches`` finds the episodes whose state rotation vector sits on the other branch from
the actions (V24). Video access uses the system ``ffmpeg``/``ffprobe`` through ``subprocess``.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import numpy as np

from twin.robot import fk
from twin.transforms import geodesic_angle, rotvec_to_matrix

STATE_KEY = "observation.state"
ACTION_KEY = "action"
EEF_NAMES = ("x_pos", "y_pos", "z_pos", "r_x", "r_y", "r_z", "gripper_qpos")
JOINT_NAMES = (*(f"joint_{i}" for i in range(6)), "gripper_qpos")
CAMERA_KEYS = (
    "observation.images.d405_0_rgb",
    "observation.images.d405_1_rgb",
    "observation.images.d435_rgb",
)
HOME_JOINTS = np.array([0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
JOINT_BACKUP_SUFFIX = ".bak_joint_to_eef_20260606"


@dataclass(frozen=True)
class ExpectedLayout:
    """The layout as found on 30 Nov 2026. Tolerances are a margin above the values found."""

    codebase_version: str = "v3.0"
    robot_type: str = "ur5"
    fps: int = 30
    n_episodes: int | None = 40
    state_names: tuple[str, ...] = EEF_NAMES
    joint_names: tuple[str, ...] = JOINT_NAMES
    camera_keys: tuple[str, ...] = CAMERA_KEYS
    video_codec: str = "av1"
    video_hw: tuple[int, int] = (480, 640)
    video_pix_fmt: str = "yuv420p"
    gripper_levels: int = 255
    gripper_tol: float = 1e-3  # in levels: |255 g - round(255 g)|
    position_norm_max: float = 1.2  # m; UR5 reach 0.85 m plus the 0.18 m TCP
    rotvec_norm_max: float = 3.31  # rad; found [2.93, 3.30]
    timestamp_tol: float = 1e-4  # s; found 4.5e-7
    home_tol: float = 1e-6  # rad, joint target equal to HOME_JOINTS
    fk_action_pos_tol: float = 1e-6  # m; found 3.2e-8
    fk_action_rot_tol: float = 1e-4  # rad; found 6.1e-6
    rgb_mse_max: float = 1.0  # decoded frame vs the lab's PNG (8-bit levels squared); found 0.00


LAPTOP_LAYOUT = ExpectedLayout()


# --- loading ---------------------------------------------------------------------------------


def _columns(path: Path, columns: list[str] | None = None) -> dict[str, np.ndarray]:
    """Parquet columns as numpy; list columns of numbers become ``(rows, dim)`` float64."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns, use_threads=False)
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        col = table.column(name).combine_chunks()
        if pa.types.is_list(col.type) or pa.types.is_fixed_size_list(col.type):
            if not (
                pa.types.is_floating(col.type.value_type)
                or pa.types.is_integer(col.type.value_type)
            ):
                continue  # e.g. the episode table's task strings
            rows = col.to_pylist()
            dims = {len(r) for r in rows}
            if len(dims) != 1:
                raise ValueError(f"{path}: column {name} has rows of lengths {sorted(dims)}")
            out[name] = np.asarray(rows, dtype=np.float64).reshape(len(rows), dims.pop())
        else:
            out[name] = col.to_numpy(zero_copy_only=False)
    return out


@dataclass
class DemoData:
    """One recorded dataset: rows sorted by ``index``; float32 values stored as float64."""

    root: Path
    info: dict
    episodes: dict[str, np.ndarray]  # meta/episodes, numeric columns
    index: np.ndarray
    episode_index: np.ndarray
    frame_index: np.ndarray
    timestamp: np.ndarray
    state: np.ndarray  # (N, D) observation.state
    action: np.ndarray  # (N, D) action
    done: np.ndarray | None = None
    info_joints: dict | None = None
    joint_state: np.ndarray | None = None  # (N, 7) measured joints + gripper (backup)
    joint_action: np.ndarray | None = None  # (N, 7) commanded joints + gripper (backup)
    joint_rows_match: bool | None = None  # backup has the same episode, frame and timestamp
    _rows: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def episode_ids(self) -> list[int]:
        return sorted(int(e) for e in np.unique(self.episode_index))

    def rows(self, episode: int) -> np.ndarray:
        """Row numbers of ``episode``, in frame order."""
        if episode not in self._rows:
            rows = np.flatnonzero(self.episode_index == episode)
            self._rows[episode] = rows[np.argsort(self.frame_index[rows], kind="stable")]
        return self._rows[episode]

    def video_path(self, camera: str, episode: int) -> Path:
        i = int(np.flatnonzero(self.episodes["episode_index"] == episode)[0])
        pre = f"videos/{camera}/"
        rel = self.info["video_path"].format(
            video_key=camera,
            chunk_index=int(self.episodes[pre + "chunk_index"][i]),
            file_index=int(self.episodes[pre + "file_index"][i]),
        )
        return self.root / rel


def load_demo_data(root: Path | str, *, joint_backup: str | None = JOINT_BACKUP_SUFFIX) -> DemoData:
    """Read ``meta/info.json``, ``meta/episodes`` and every ``data/chunk-*/file-*.parquet``.

    With ``joint_backup`` set and present, the same rows of the joint version are read too.
    Nothing is checked here; ``check_layout`` does that.
    """
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    ep_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    ep_parts = [_columns(p) for p in ep_files]
    episodes = {k: np.concatenate([p[k] for p in ep_parts]) for k in ep_parts[0]}

    files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data/chunk-*/file-*.parquet under {root}")
    parts = [_columns(p) for p in files]
    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(cols["index"], kind="stable")
    cols = {k: v[order] for k, v in cols.items()}
    data = DemoData(
        root=root,
        info=info,
        episodes=episodes,
        index=cols["index"].astype(np.int64),
        episode_index=cols["episode_index"].astype(np.int64),
        frame_index=cols["frame_index"].astype(np.int64),
        timestamp=cols["timestamp"].astype(np.float64),
        state=np.asarray(cols[STATE_KEY], dtype=np.float64),
        action=np.asarray(cols[ACTION_KEY], dtype=np.float64),
        done=cols["next.done"].astype(bool) if "next.done" in cols else None,
    )
    if joint_backup:
        backups = [Path(f"{p}{joint_backup}") for p in files]
        if all(p.is_file() for p in backups):
            jparts = [_columns(p) for p in backups]
            jcols = {k: np.concatenate([p[k] for p in jparts]) for k in jparts[0]}
            jorder = np.argsort(jcols["index"], kind="stable")
            jcols = {k: v[jorder] for k, v in jcols.items()}
            data.joint_state = np.asarray(jcols[STATE_KEY], dtype=np.float64)
            data.joint_action = np.asarray(jcols[ACTION_KEY], dtype=np.float64)
            data.joint_rows_match = bool(
                len(jcols["index"]) == len(data.index)
                and np.array_equal(jcols["episode_index"], data.episode_index)
                and np.array_equal(jcols["frame_index"], data.frame_index)
                and np.array_equal(jcols["timestamp"].astype(np.float64), data.timestamp)
            )
            info_bak = root / f"meta/info.json{joint_backup}"
            if info_bak.is_file():
                data.info_joints = json.loads(info_bak.read_text())
    return data


# --- row classes -----------------------------------------------------------------------------


def home_target_mask(data: DemoData, *, tol: float = 1e-6) -> np.ndarray:
    """Rows whose command is the home pose (V25).

    From the joint backup when present (joint target equal to ``HOME_JOINTS``), otherwise from
    the EEF action's position (within 0.1 mm of FK(home); the home rows' rotation carries a 4 deg
    conversion artefact, so it is not used).
    """
    if data.joint_action is not None:
        return np.all(np.abs(data.joint_action[:, :6] - HOME_JOINTS) < tol, axis=1)
    p_home = fk(HOME_JOINTS)[:3, 3]
    return np.linalg.norm(data.action[:, :3] - p_home, axis=1) < 1e-4


@dataclass
class BranchReport:
    """State vs action rotation vectors, row by row (V24)."""

    rows: np.ndarray  # (N,) bool: same rotation (geodesic) but vectors more than pi apart
    episodes: list[int]
    euclidean: np.ndarray  # (N,) |r_state - r_action|
    geodesic: np.ndarray  # (N,) angle between the rotations, rad


def rotvec_branches(data: DemoData, *, max_geodesic: float = 0.5) -> BranchReport:
    """Rows where state and action encode nearby rotations on different rotvec branches.

    Two rotation vectors of the same rotation on different branches differ by 2 pi along the
    axis, so they are more than pi apart while their geodesic angle is small. Comparing the
    vectors themselves would report a ~6 rad error for a ~0 rad difference. Home-target rows are
    left out: their action is the home command, not a pose along the motion.
    """
    r_s, r_a = data.state[:, 3:6], data.action[:, 3:6]
    euclid = np.linalg.norm(r_s - r_a, axis=1)
    geo = geodesic_angle(rotvec_to_matrix(r_s), rotvec_to_matrix(r_a))
    rows = (euclid > np.pi) & (geo < max_geodesic) & ~home_target_mask(data)
    return BranchReport(rows, sorted({int(e) for e in data.episode_index[rows]}), euclid, geo)


# --- videos ----------------------------------------------------------------------------------


class VideoTools(Protocol):
    def probe(self, path: Path) -> dict: ...

    def read_frame(self, path: Path, n: int) -> np.ndarray: ...

    def read_png(self, path: Path) -> np.ndarray: ...


class FfmpegVideo:
    """``VideoTools`` with the system ffprobe/ffmpeg (AV1 through libdav1d).

    ``read_frame`` selects by decode index (``select=eq(n,N)``), never by time seeking, and
    returns an ``(H, W, 3)`` float64 RGB array. ``iter_gray`` streams every frame of a file in
    decode order as a gray crop (WP 6.3), so a whole video is read once without holding it in
    memory. ``decoder=None`` lets ffmpeg choose the decoder (tests with a non-AV1 file).
    """

    def __init__(self, decoder: str | None = "libdav1d"):
        self.decoder = decoder

    def _decoder_args(self) -> list[str]:
        return ["-c:v", self.decoder] if self.decoder else []

    def probe(self, path: Path) -> dict:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,nb_read_packets",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stream = json.loads(out)["streams"][0]
        if not str(stream.get("nb_frames", "")).isdigit():
            stream["nb_frames"] = stream.get("nb_read_packets")
        return stream

    def read_frame(self, path: Path, n: int) -> np.ndarray:
        info = self.probe(path)
        h, w = int(info["height"]), int(info["width"])
        res = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                *self._decoder_args(),
                "-i",
                str(path),
                "-vf",
                f"select='eq(n\\,{int(n)})'",
                "-vsync",
                "0",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            check=True,
            capture_output=True,
        )
        if len(res.stdout) != h * w * 3:
            raise RuntimeError(f"{path}: frame {n} not decoded ({len(res.stdout)} bytes)")
        return np.frombuffer(res.stdout, np.uint8).reshape(h, w, 3).astype(np.float64)

    def read_png(self, path: Path) -> np.ndarray:
        info = self.probe(path)
        h, w = int(info["height"]), int(info["width"])
        res = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(res.stdout, np.uint8).reshape(h, w, 3).astype(np.float64)

    def iter_gray(self, path: Path, box: tuple[int, int, int, int]) -> Iterator[np.ndarray]:
        """Every frame of ``path`` in decode order, as a uint8 gray crop ``(y1 - y0, x1 - x0)``.

        ``box = (x0, y0, x1, y1)`` in pixels. One ffmpeg process (``crop``, ``format=gray``,
        ``-vsync 0``: no frame dropped or duplicated), read from a pipe one frame at a time; the
        n-th array is decode index n. Stopping early kills the process.
        """
        x0, y0, x1, y1 = (int(v) for v in box)
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            raise ValueError(f"empty crop box {box}")
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *self._decoder_args(), "-i", str(path)]
        cmd += ["-vf", f"crop={w}:{h}:{x0}:{y0},format=gray", "-vsync", "0"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "gray", "-"]
        yield from self._stream(path, cmd, (h, w))

    def iter_rgb(self, path: Path, first: int, count: int) -> Iterator[np.ndarray]:
        """Frames ``first`` .. ``first + count - 1`` (decode indices) as uint8 RGB ``(H, W, 3)``.

        Selected by decode index, as ``read_frame`` does, in one ffmpeg process. Raises if the
        file holds fewer frames.
        """
        info = self.probe(path)
        shape = (int(info["height"]), int(info["width"]), 3)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", *self._decoder_args(), "-i", str(path)]
        cmd += ["-vf", f"select='between(n\\,{int(first)}\\,{int(first) + int(count) - 1})'"]
        cmd += ["-vsync", "0", "-frames:v", str(int(count))]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        n = 0
        for frame in self._stream(path, cmd, shape):
            n += 1
            yield frame
        if n != count:
            raise RuntimeError(f"{path}: {n} of {count} frames from {first} decoded")

    @staticmethod
    def _stream(path: Path, cmd: list[str], shape: tuple[int, ...]) -> Iterator[np.ndarray]:
        """The uint8 frames of ``shape`` an ffmpeg command writes to its stdout, one at a time."""
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        size = int(np.prod(shape))
        finished = False
        try:
            while True:
                buf = proc.stdout.read(size)
                if not buf:
                    break
                if len(buf) != size:
                    raise RuntimeError(f"{path}: truncated frame ({len(buf)} of {size} bytes)")
                yield np.frombuffer(buf, np.uint8).reshape(shape)
            finished = True
        finally:
            proc.stdout.close()
            if not finished:
                proc.kill()
            err = proc.stderr.read().decode(errors="replace")
            proc.stderr.close()
            code = proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg failed on {path} ({code}): {err.strip()}")

    @staticmethod
    def version() -> str:
        """First line of ``ffmpeg -version``, for the report."""
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
        return out.splitlines()[0] if out else "ffmpeg not found"


def _check_videos(data: DemoData, ex: ExpectedLayout, video: VideoTools, facts: dict) -> list[str]:
    errors = []
    lengths = {e: len(data.rows(e)) for e in data.episode_ids()}
    for cam in ex.camera_keys:
        if f"videos/{cam}/from_timestamp" not in data.episodes:
            continue  # reported by the metadata checks
        per_file: dict[Path, int] = {}
        for e in data.episode_ids():
            path = data.video_path(cam, e)
            per_file[path] = per_file.get(path, 0) + lengths[e]
        for path, n_frames in per_file.items():
            p = video.probe(path)
            if p.get("codec_name") != ex.video_codec:
                errors.append(f"{cam}: codec {p.get('codec_name')} != {ex.video_codec}")
            if (int(p.get("height", 0)), int(p.get("width", 0))) != ex.video_hw:
                errors.append(f"{cam}: size {p.get('width')}x{p.get('height')}")
            if Fraction(str(p.get("r_frame_rate", "0/1"))) != ex.fps:
                errors.append(f"{cam}: video fps {p.get('r_frame_rate')} != {ex.fps}")
            if str(p.get("nb_frames")) != str(n_frames):
                errors.append(f"{cam}: {p.get('nb_frames')} frames in {path.name}, rows {n_frames}")
    # RGB order and frame indexing: the lab's decoded PNG of the first episode's frame 0.
    e0 = data.episode_ids()[0]
    checked = False
    for cam in ex.camera_keys:
        png = data.root / f"images/{cam}/episode-{e0:06d}/frame-000000.png"
        if not png.is_file() or f"videos/{cam}/from_timestamp" not in data.episodes:
            continue
        i = int(np.flatnonzero(data.episodes["episode_index"] == e0)[0])
        t0 = float(data.episodes[f"videos/{cam}/from_timestamp"][i])
        n = frame_number(t0 + float(data.timestamp[data.rows(e0)[0]]), ex.fps)
        x = video.read_frame(data.video_path(cam, e0), n)
        y = video.read_png(png)
        mse = float(np.mean((x - y) ** 2))
        swapped = float(np.mean((x[..., ::-1] - y) ** 2))
        facts["rgb_mse"], facts["rgb_mse_swapped"] = mse, swapped
        if not (mse <= ex.rgb_mse_max and swapped > mse):
            errors.append(
                f"{cam}: decoded frame {n} vs the lab PNG: MSE {mse:.1f}, channels swapped "
                f"{swapped:.1f} (RGB order or frame index wrong)"
            )
        checked = True
        break
    if not checked:
        facts["rgb_mse"] = None
    return errors


# --- the checker -----------------------------------------------------------------------------


@dataclass
class LayoutReport:
    ok: bool
    errors: list[str]
    warnings: list[str]
    facts: dict


def _names(feature: dict | None) -> tuple[str, ...]:
    names = (feature or {}).get("names") or {}
    return tuple(names.get("waypoint", ())) if isinstance(names, dict) else tuple(names)


def check_layout(
    data: DemoData, expected: ExpectedLayout = LAPTOP_LAYOUT, *, video: VideoTools | None = None
) -> LayoutReport:
    """Check ``data`` against the layout as found (see the module docstring)."""
    ex = expected
    errors: list[str] = []
    warnings: list[str] = []
    facts: dict = {}

    def need(ok: bool, message: str) -> None:
        if not ok:
            errors.append(message)

    info = data.info
    feats = info.get("features", {})
    need(
        info.get("codebase_version") == ex.codebase_version,
        f"codebase_version {info.get('codebase_version')} != {ex.codebase_version}",
    )
    need(
        info.get("robot_type") == ex.robot_type,
        f"robot_type {info.get('robot_type')} != {ex.robot_type}",
    )
    need(info.get("fps") == ex.fps, f"info fps {info.get('fps')} != {ex.fps}")
    facts["fps"] = info.get("fps")
    eps = data.episode_ids()
    facts["episodes"], facts["frames"] = len(eps), len(data.index)
    if ex.n_episodes is not None:
        need(
            len(eps) == ex.n_episodes == info.get("total_episodes"),
            f"{len(eps)} episodes in the data, {info.get('total_episodes')} in info.json, "
            f"expected {ex.n_episodes}",
        )
    need(
        info.get("total_frames") == len(data.index),
        f"total_frames {info.get('total_frames')} != {len(data.index)} rows",
    )

    # Features: EEF vectors and three RGB cameras.
    for key, arr in ((STATE_KEY, data.state), (ACTION_KEY, data.action)):
        f = feats.get(key) or {}
        need(
            f.get("dtype") == "float32" and f.get("shape") == [7],
            f"{key}: dtype {f.get('dtype')} shape {f.get('shape')}, expected float32 [7]",
        )
        need(
            _names(f) == ex.state_names, f"{key}: names {list(_names(f))} != {list(ex.state_names)}"
        )
        need(arr.shape[1:] == (7,), f"{key}: {arr.shape[1:]} values per row, expected 7")
    cams = sorted(k for k, v in feats.items() if (v or {}).get("dtype") == "video")
    facts["cameras"] = cams
    need(cams == sorted(ex.camera_keys), f"camera keys {cams} != {sorted(ex.camera_keys)}")
    h, w = ex.video_hw
    for cam in ex.camera_keys:
        f = feats.get(cam)
        if f is None:
            continue
        vi = f.get("info", {})
        need(
            f.get("shape") == [h, w, 3] and f.get("names") == ["height", "width", "channels"],
            f"{cam}: shape {f.get('shape')} names {f.get('names')}, expected [{h}, {w}, 3]",
        )
        need(
            vi.get("video.codec") == ex.video_codec,
            f"{cam}: codec {vi.get('video.codec')} != {ex.video_codec}",
        )
        need(vi.get("video.fps") == ex.fps, f"{cam}: video fps {vi.get('video.fps')} != {ex.fps}")
        need(
            vi.get("video.pix_fmt") == ex.video_pix_fmt
            and vi.get("video.channels") == 3
            and vi.get("video.is_depth_map") is False,
            f"{cam}: pix_fmt {vi.get('video.pix_fmt')}, channels {vi.get('video.channels')}, "
            f"depth {vi.get('video.is_depth_map')}: expected 3-channel colour",
        )

    # Rows and timestamps.
    need(np.array_equal(data.index, np.arange(len(data.index))), "index is not 0..N-1")
    lengths = {}
    for e in eps:
        rows = data.rows(e)
        n = lengths[e] = len(rows)
        need(
            np.array_equal(data.frame_index[rows], np.arange(n)),
            f"episode {e}: frame_index is not 0..{n - 1}",
        )
        ts_err = float(np.max(np.abs(data.timestamp[rows] - np.arange(n) / ex.fps)))
        need(
            ts_err <= ex.timestamp_tol,
            f"episode {e}: timestamp != frame_index / fps (max error {ts_err:.2e} s)",
        )
        if data.done is not None:
            need(
                np.array_equal(data.done[rows], np.arange(n) == n - 1),
                f"episode {e}: next.done is not True exactly on the last frame",
            )
    table_len = dict(
        zip(data.episodes["episode_index"].tolist(), data.episodes["length"].tolist(), strict=True)
    )
    need(table_len == lengths, "meta/episodes lengths differ from the rows in data/")

    # Cameras aligned in time.
    ep_ids = data.episodes["episode_index"].astype(int)
    order = np.argsort(ep_ids)
    present = [c for c in ex.camera_keys if f"videos/{c}/from_timestamp" in data.episodes]
    need(
        len(present) == len(ex.camera_keys),
        f"meta/episodes has video columns for {present} only (camera missing)",
    )
    if present:
        starts = np.stack([data.episodes[f"videos/{c}/from_timestamp"][order] for c in present])
        stops = np.stack([data.episodes[f"videos/{c}/to_timestamp"][order] for c in present])
        for j, e in enumerate(ep_ids[order]):
            need(
                bool(np.all(starts[:, j] == starts[0, j])),
                f"episode {e}: from_timestamp differs across cameras {starts[:, j].tolist()}",
            )
            span = (stops[:, j] - starts[:, j]) * ex.fps - lengths.get(int(e), -1)
            need(
                bool(np.all(np.abs(span) < 1e-3)),
                f"episode {e}: (to_timestamp - from_timestamp) * fps != length",
            )
        same_file = np.ones(len(order) - 1, dtype=bool)
        for c in present:
            for k in ("chunk_index", "file_index"):
                col = data.episodes[f"videos/{c}/{k}"][order]
                same_file &= col[1:] == col[:-1]
        gap = np.abs(starts[:, 1:] - stops[:, :-1])[:, same_file]
        need(
            bool(np.all(gap < 1e-6)),
            "episodes are not back to back in the video files "
            "(from_timestamp of an episode != to_timestamp of the previous one)",
        )

    # Values: gripper, units, rotation vectors.
    for key, arr in ((STATE_KEY, data.state), (ACTION_KEY, data.action)):
        if arr.shape[1] < 7:
            continue
        g = arr[:, 6]
        k = g * ex.gripper_levels
        off = float(np.max(np.abs(k - np.round(k))))
        need(
            off <= ex.gripper_tol and g.min() >= 0 and g.max() <= 1,
            f"{key}: gripper is not k/{ex.gripper_levels} in [0, 1] (max offset {off:.2e} levels)",
        )
        facts[f"{key}_gripper_levels"] = sorted({int(v) for v in np.round(k)})
        p = float(np.linalg.norm(arr[:, :3], axis=1).max())
        need(p <= ex.position_norm_max, f"{key}: position norm up to {p:.3f} m (units?)")
        rn = np.linalg.norm(arr[:, 3:6], axis=1)
        need(
            float(rn.max()) <= ex.rotvec_norm_max,
            f"{key}: |rotvec| up to {rn.max():.3f} > {ex.rotvec_norm_max}",
        )
        facts[f"{key}_rotvec_norm"] = [float(rn.min()), float(rn.max())]
    norms = np.linalg.norm(np.vstack([data.state[:, 3:6], data.action[:, 3:6]]), axis=1)
    facts["rotvec_norm_max"] = float(norms.max())
    facts["rows_with_rotvec_above_pi"] = int((norms > np.pi).sum())

    # Home-target rows: frame 0 and the last two frames of every episode, and nothing else.
    home = home_target_mask(data, tol=ex.home_tol)
    expected_home = np.zeros(len(home), dtype=bool)
    for e in eps:
        rows = data.rows(e)
        expected_home[rows[[0, -2, -1]]] = True
    need(
        np.array_equal(home, expected_home),
        f"home-target rows ({int(home.sum())}) are not exactly frame 0 and the last two frames "
        f"of each episode ({int(expected_home.sum())})",
    )
    facts["home_rows"] = int(home.sum())

    # The joint backup and FK.
    if data.joint_action is None:
        warnings.append("no joint backup: no FK check; home rows found by EEF position")
    else:
        need(
            bool(data.joint_rows_match),
            "joint backup: episode, frame or timestamp differ from the main file",
        )
        if data.info_joints is not None:
            for key in (STATE_KEY, ACTION_KEY):
                got = _names(data.info_joints["features"].get(key))
                need(
                    got == ex.joint_names,
                    f"joint backup {key}: names {list(got)} != {list(ex.joint_names)}",
                )
        keep = ~home
        T = fk(data.joint_action[:, :6])
        dp = np.linalg.norm(T[:, :3, 3] - data.action[:, :3], axis=1)[keep]
        dr = geodesic_angle(T[:, :3, :3], rotvec_to_matrix(data.action[:, 3:6]))[keep]
        need(
            dp.max() <= ex.fk_action_pos_tol and dr.max() <= ex.fk_action_rot_tol,
            f"FK of the joint action != the EEF action: {dp.max():.2e} m, {dr.max():.2e} rad "
            f"(tolerance {ex.fk_action_pos_tol:g} m, {ex.fk_action_rot_tol:g} rad)",
        )
        facts["fk_action_pos_max_m"], facts["fk_action_rot_max_rad"] = (
            float(dp.max()),
            float(dr.max()),
        )
        Ts = fk(data.joint_state[:, :6])
        sp = np.linalg.norm(Ts[:, :3, 3] - data.state[:, :3], axis=1)
        sr = geodesic_angle(Ts[:, :3, :3], rotvec_to_matrix(data.state[:, 3:6]))
        facts["fk_state_pos_median_m"], facts["fk_state_pos_max_m"] = (
            float(np.median(sp)),
            float(sp.max()),
        )
        facts["fk_state_rot_median_rad"] = float(np.median(sr))

    branches = rotvec_branches(data)
    facts["other_branch_episodes"] = branches.episodes
    facts["other_branch_rows"] = int(branches.rows.sum())

    if video is not None:
        errors += _check_videos(data, ex, video, facts)
    return LayoutReport(ok=not errors, errors=errors, warnings=warnings, facts=facts)


def frame_number(t: float, fps: int) -> int:
    """Decode index of video time ``t``; raises if ``t`` is off the frame grid."""
    n = round(t * fps)
    if abs(n - t * fps) > 1e-3:
        raise ValueError(f"time {t} s is not on the {fps} fps frame grid")
    return n
