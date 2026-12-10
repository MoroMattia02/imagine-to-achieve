#!/usr/bin/env python3
"""Videos of the twin replaying demos, next to the real main camera (report only; lab PC).

    export MUJOCO_GL=egl
    python scripts/twin_make_videos.py                          # episodes 4, 14, 24
    python scripts/twin_make_videos.py --drive commanded        # through the controller model
    python scripts/twin_make_videos.py --episodes 4 --export-only

Writes to ``outputs/videos/`` (gitignored), per episode and drive, at 30 frames per second:

- ``ep004_twin_<camera>_<drive>.mp4``: the twin from each camera;
- ``ep004_side_by_side_<drive>.mp4``: the twin's main camera (left) and the real one (right);
- ``ep004_replay.npz`` (``ep004_replay_commanded.npz`` for the other drive): the states, for
  ``scripts/twin_view.py --scene laptop --replay``.

The twin's cameras are placeholders set by eye (O28), so the views only resemble the real ones,
and the two halves of a side-by-side do not line up. What each drive does: ``twin.replay``.

**Privacy.** Only the main camera's real video is used: the side camera shows people. Before an
episode's side-by-side, one real frame in every 30 goes to a contact sheet in
``outputs/video_checks/`` (local), to be checked by eye. ``PEOPLE_CHECK`` records the episodes
checked so far; any other episode gets no side-by-side until it is checked and named with
``--checked``, and an episode with a person never gets one. Guide: ``docs/code/visualise.md``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from twin import demo_data as dd  # noqa: E402
from twin import replay as tp  # noqa: E402
from twin import scene as ts  # noqa: E402

DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
OUT = REPO / "outputs/videos"
CHECKS = REPO / "outputs/video_checks"
EPISODES = (4, 14, 24)
CAMERAS = ("d405_0_rgb", "d405_1_rgb", "overview")
MAIN = "d405_0_rgb"
REAL_CAMERA = "observation.images.d405_0_rgb"  # never the side camera: it shows people
HEIGHT, WIDTH = 480, 640  # every view; the overview's size in the WP 2.3 scripts too
SHEET_EVERY = 30  # frames
TWIN_LABEL = "twin, placeholder camera (not calibrated)"
REAL_LABEL = "real, main camera"
# Episodes whose main-camera contact sheet was checked by eye: True = nobody visible.
PEOPLE_CHECK: dict[int, bool] = {4: True, 14: True, 24: True}  # 10 Dec


@dataclass(frozen=True)
class Written:
    path: Path
    seconds: float


class Mp4Writer:
    """RGB frames to an H.264 MP4 through the system ffmpeg, one frame at a time."""

    def __init__(self, path: Path, width: int, height: int, fps: float = tp.FPS):
        self.path, self.shape, self.fps, self.frames = Path(path), (height, width, 3), fps, 0
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        cmd += ["-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-", "-an"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError(f"frame must be uint8 {self.shape}, got {frame.dtype} {frame.shape}")
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            self._finish()  # ffmpeg stopped: raise with its own message
        self.frames += 1

    def _finish(self) -> None:
        try:
            self._proc.stdin.close()
        except BrokenPipeError:
            pass
        err = self._proc.stderr.read().decode(errors="replace").strip()
        self._proc.stderr.close()
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {self.path}: {err}")

    def close(self) -> Written:
        self._finish()
        return Written(self.path, self.frames / self.fps)

    def __enter__(self) -> Mp4Writer:
        return self

    def __exit__(self, exc_type, *exc) -> None:
        if exc_type is not None:
            self._proc.kill()
            self._proc.wait()
        elif not self._proc.stdin.closed:
            self._finish()


def _label(frame: np.ndarray, text: str) -> np.ndarray:
    """``frame`` with ``text`` on a dark strip in the top left corner (a copy)."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    x0, y0, x1, y1 = draw.textbbox((12, 10), text, font=font)
    draw.rectangle((x0 - 6, y0 - 5, x1 + 6, y1 + 5), fill=(0, 0, 0))
    draw.text((12, 10), text, font=font, fill=(255, 255, 255))
    return np.asarray(image)


def side_by_side(twin: np.ndarray, real: np.ndarray) -> np.ndarray:
    """The twin's frame (left) and the real one (right), each with its label."""
    return np.hstack([_label(twin, TWIN_LABEL), _label(real, REAL_LABEL)])


def _first_frame(data, episode: int) -> int:
    """Decode index of the episode's frame 0 in the main camera's video file."""
    i = int(np.flatnonzero(data.episodes["episode_index"] == episode)[0])
    t0 = float(data.episodes[f"videos/{REAL_CAMERA}/from_timestamp"][i])
    return dd.frame_number(t0, int(tp.FPS))


def real_frames(data, episode: int, frames: np.ndarray):
    """The main camera's real frames ``frames`` (consecutive) of ``episode``, as uint8 RGB."""
    if (np.diff(frames) != 1).any():
        raise ValueError(f"episode {episode}: the replay's frames are not consecutive")
    path = data.video_path(REAL_CAMERA, episode)
    first = _first_frame(data, episode) + int(frames[0])
    return dd.FfmpegVideo().iter_rgb(path, first, len(frames))


def contact_sheet(data, episode: int, out: Path = CHECKS) -> Path:
    """One real main-camera frame in every 30, and the last, on one local sheet."""
    from PIL import Image

    n = len(data.rows(episode))
    tiles = [
        _label(frame, f"frame {i}")
        for i, frame in enumerate(real_frames(data, episode, np.arange(n)))
        if i % SHEET_EVERY == 0 or i == n - 1
    ]
    columns = 4
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k : k + columns]) for k in range(0, len(tiles), columns)]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ep{episode:03d}_main_every{SHEET_EVERY}.png"
    Image.fromarray(np.vstack(rows)).save(path)
    return path


def may_show_real(episode: int, checked=()) -> tuple[bool, str]:
    """May this episode's real main-camera video be shown? (yes or no, why not)"""
    if PEOPLE_CHECK.get(episode) is False:
        return False, "a person is visible in its main-camera frames"
    if episode in PEOPLE_CHECK or episode in checked:
        return True, ""
    return False, "its main-camera frames have not been checked for people yet"


def write_videos(
    replay: tp.SceneReplay, cameras, out: Path, real=None, scene: ts.LaptopScene | None = None
) -> list[Written]:
    """The twin's videos of ``replay``, plus the side-by-side when ``real`` gives real frames.

    ``real``: an iterator of the real frames that belong to the replay's rows, or None. The states
    are set frame by frame, with no simulation, as in the viewer.
    """
    from twin.render import TwinRenderer

    scene = ts.LaptopScene(ts.load_scene_config()) if scene is None else scene
    model, d = scene.model, scene.data
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"ep{replay.episode:03d}"
    writers = {
        c: Mp4Writer(out / f"{stem}_twin_{c}_{replay.drive}.mp4", WIDTH, HEIGHT, replay.fps)
        for c in cameras
    }
    pair = None
    if real is not None:
        path = out / f"{stem}_side_by_side_{replay.drive}.mp4"
        pair = Mp4Writer(path, 2 * WIDTH, HEIGHT, replay.fps)
    with TwinRenderer(model, HEIGHT, WIDTH) as renderer:
        for qpos in replay.qpos:
            tp.show_frame(model, d, qpos)
            views = {c: renderer.render(d, c) for c in {*writers, *([MAIN] if pair else [])}}
            for c, w in writers.items():
                w.write(views[c])
            if pair is not None:
                pair.write(side_by_side(views[MAIN], next(real)))
    return [w.close() for w in (*writers.values(), *([pair] if pair else []))]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, nargs="+", default=list(EPISODES))
    ap.add_argument("--drive", choices=tp.DRIVES, default="measured")
    ap.add_argument("--cameras", nargs="+", default=list(CAMERAS))
    ap.add_argument("--export-only", action="store_true", help="write only the .npz replays")
    ap.add_argument(
        "--checked",
        type=int,
        nargs="+",
        default=[],
        help="episodes whose contact sheet you checked by eye: nobody is visible",
    )
    ap.add_argument("--root", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=OUT)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = ts.load_scene_config()
    data = dd.load_demo_data(args.root)
    scene = ts.LaptopScene(cfg)
    written: list[Written] = []
    suffix = "" if args.drive == "measured" else f"_{args.drive}"
    for e in args.episodes:
        t0 = time.perf_counter()
        replay = tp.build_replay(data, e, args.drive, cfg)
        path = args.out / f"ep{e:03d}_replay{suffix}.npz"
        written.append(Written(tp.save_replay(path, replay), replay.seconds))
        t1 = time.perf_counter()
        if args.export_only:
            print(f"episode {e}: simulated in {t1 - t0:.1f} s")
            continue
        sheet = contact_sheet(data, e)
        ok, why = may_show_real(e, args.checked)
        real = real_frames(data, e, replay.frames) if ok else None
        if not ok:
            print(f"episode {e}: NO side-by-side: {why}. Contact sheet: {sheet}")
            if PEOPLE_CHECK.get(e) is not False:
                print(f"  look at the sheet; if nobody is visible, run again with --checked {e}")
        videos = write_videos(replay, args.cameras, args.out, real, scene)
        t2 = time.perf_counter()
        written += videos
        print(
            f"episode {e}, {args.drive}: {len(replay.qpos)} frames ({replay.frames[0]}-"
            f"{replay.frames[-1]} of the demo); simulated in {t1 - t0:.1f} s, {len(videos)} "
            f"videos rendered and encoded in {t2 - t1:.1f} s"
        )
    print("\nwritten:")
    for w in written:
        print(f"  {w.path}  {w.seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
