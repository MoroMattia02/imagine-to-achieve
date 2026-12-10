"""Replays of demos in the laptop scene: built on the lab PC, played anywhere (10 Dec).

Report-only tools for videos and the GUI viewer (``scripts/twin_make_videos.py``,
``scripts/twin_view.py``). A ``SceneReplay`` holds the scene's full ``qpos`` per frame, so
playing it is kinematic: the video and the viewer set the same stored states, and neither
simulates. Nothing here is used by a criterion or a result.

Building one needs the lab dataset (``build_replay``) and drives the scene in one of two ways:

- ``measured``: the arm at the demo's measured joints (``twin.scene.replay_measured_joints``, WP
  2.3);
- ``commanded``: the recorded commands through the whole chain of WP 6.2's end-to-end run (R4):
  the policy's 10-D windows, ``ActionsToJoints``, then the controller model M1. It covers whole
  64-frame chunks only, so it ends a little before the demo does. Needs torch.

Either way the laptop is placed from the episode's own WP 6.3 descent, as in WP 2.3.

The file is an ``.npz``. ``load_replay`` refuses one made with another scene config, camera config
or MuJoCo version, because the scene it is played in would not be the one it was made in. The
config hashes are taken over the parsed JSON, so a Windows checkout gives the lab PC's hash.
Loading needs numpy and mujoco only. Frames are 30 per second, the data's row rate; whether the
rows are really 1/30 s apart is not known (V28).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twin import scene as ts
from twin.cameras import DEFAULT_CAMERA_CONFIG

SCENE_CONFIG = ts.DEFAULT_CONFIG_PATH
CAMERA_CONFIG = DEFAULT_CAMERA_CONFIG
DRIVES = ("measured", "commanded")
FPS = 30.0  # the data's row rate


class ReplayMismatch(ValueError):
    """The file is not a replay of this scene, these cameras and this MuJoCo version."""


@dataclass(frozen=True, eq=False)
class SceneReplay:
    """One demo played in the laptop scene: the state per frame, and what it was made with."""

    qpos: np.ndarray  # (N, nq): the scene's full qpos at the end of each frame
    frames: np.ndarray  # (N,): the demo's frame each row belongs to
    fps: float
    episode: int
    drive: str  # one of DRIVES
    scene_config_sha256: str
    camera_config_sha256: str
    mujoco_version: str

    @property
    def seconds(self) -> float:
        return len(self.qpos) / self.fps


def config_sha256(path: Path | str) -> str:
    """sha256 of a JSON config's content: line endings, spacing and key order do not matter."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _made_with() -> dict[str, str]:
    import mujoco

    return {
        "scene_config_sha256": config_sha256(SCENE_CONFIG),
        "camera_config_sha256": config_sha256(CAMERA_CONFIG),
        "mujoco_version": mujoco.__version__,
    }


def new_replay(qpos, *, episode: int, drive: str, frames) -> SceneReplay:
    """A replay of ``qpos (N, nq)`` made with this machine's configs and MuJoCo."""
    qpos = np.asarray(qpos, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.int64)
    if qpos.ndim != 2 or len(qpos) == 0 or frames.shape != (len(qpos),):
        raise ValueError(f"qpos must be (N, nq) and frames (N,), got {qpos.shape}, {frames.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError("qpos contains NaN or Inf")
    return SceneReplay(qpos, frames, FPS, int(episode), drive, **_made_with())


def build_replay(
    data, episode: int, drive: str = "measured", config: ts.SceneConfig | None = None
) -> SceneReplay:
    """Drive the laptop scene with one demo (``twin.demo_data.DemoData``; module docstring)."""
    if drive not in DRIVES:
        raise ValueError(f"drive: {drive!r} (one of {DRIVES})")
    cfg = ts.load_scene_config() if config is None else config
    demo = ts.replay_measured_joints(cfg, data, episode)
    if drive == "measured":
        return new_replay(demo.rollout.qpos, episode=episode, drive=drive, frames=demo.frames)

    from twin.controller import ControllerModel, load_controller_params
    from twin.demo_check import track_episode

    track = track_episode(data, episode)  # commands -> 10-D windows -> ActionsToJoints
    q_meas = data.joint_state[data.rows(episode), :6]
    controller = ControllerModel.from_params(load_controller_params())
    controller.reset(q_meas[0])
    n = len(track.q_twin)
    chunks = [controller.step(track.q_twin[i : i + 64]) for i in range(0, n, 64)]
    scene = ts.LaptopScene(cfg)
    scene.reset(dataclasses.replace(demo.reset_state, q=q_meas[0].copy()))
    rollout = scene.step_chunk(np.vstack(chunks), np.ones(n))
    return new_replay(rollout.qpos, episode=episode, drive=drive, frames=track.frames)


def save_replay(path: Path | str, replay: SceneReplay) -> Path:
    """Write ``replay`` as a compressed ``.npz`` (gitignored); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {f.name: getattr(replay, f.name) for f in dataclasses.fields(replay)}
    with path.open("wb") as f:
        np.savez_compressed(f, **fields)
    return path


def load_replay(path: Path | str) -> SceneReplay:
    """Read a replay; ``ReplayMismatch`` if it was made with other configs or another MuJoCo."""
    path = Path(path)
    names = [f.name for f in dataclasses.fields(SceneReplay)]
    with np.load(path, allow_pickle=False) as raw:
        missing = sorted(set(names) - set(raw.files))
        if missing:
            raise ReplayMismatch(
                f"{path.name} is not a laptop replay (no {', '.join(missing)}). Make one with "
                "scripts/twin_make_videos.py; a joint trajectory plays without --scene laptop."
            )
        v = {name: raw[name] for name in names}
    replay = SceneReplay(
        qpos=v["qpos"],
        frames=v["frames"],
        fps=float(v["fps"]),
        episode=int(v["episode"]),
        **{k: str(v[k]) for k in ("drive", *_made_with())},
    )
    here, wrong = _made_with(), []
    if replay.mujoco_version != here["mujoco_version"]:
        wrong.append(
            f"MuJoCo: the file was made with {replay.mujoco_version}, "
            f"this machine has {here['mujoco_version']}"
        )
    for key, config in (
        ("scene_config_sha256", SCENE_CONFIG),
        ("camera_config_sha256", CAMERA_CONFIG),
    ):
        if getattr(replay, key) != here[key]:
            wrong.append(f"configs/{config.name} is not the one the file was made with")
    if wrong:
        raise ReplayMismatch(
            f"{path.name} does not match this machine, so it is not played:\n"
            + "".join(f"  - {w}\n" for w in wrong)
            + "Run `git pull` on both machines, install the MuJoCo version of pyproject.toml, and "
            "make the file again on the lab PC:\n"
            f"  python scripts/twin_make_videos.py --episodes {replay.episode} --export-only"
        )
    return replay


def show_frame(model, data, qpos: np.ndarray) -> None:
    """Put one stored state into ``data`` (no simulation): the same call for video and viewer."""
    import mujoco

    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
