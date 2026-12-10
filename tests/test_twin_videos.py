"""Videos and the GUI viewer of the laptop scene (10 Dec): ``twin.replay`` and the two scripts.

Report-only tools. These tests check what can be checked without the lab dataset or a display:
the replay file round-trips and refuses a mismatch, the MP4 writer writes every frame, and the
viewer sets exactly the stored states. The two ``build_replay`` tests need the lab dataset.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from twin import demo_data as dd  # noqa: E402
from twin import replay as tp  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.demo_data import HOME_JOINTS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "laptop_data/dataset/close_desktop_lerobot_joint_3cam"
needs_data = pytest.mark.skipif(not DATASET.exists(), reason="needs the lab dataset (laptop_data/)")
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg"
)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def video_script():
    return _script("twin_make_videos")


@pytest.fixture(scope="module")
def view_script():
    return _script("twin_view")


@pytest.fixture(scope="module")
def scene():
    return ts.LaptopScene(ts.load_scene_config())


@pytest.fixture(scope="module")
def replay(scene):
    """Ten frames without the dataset: the arm at the home pose, the lid closing."""
    qpos = []
    for lid in np.linspace(0.8, 0.1, 10):
        scene.place(ts.SceneState(q=HOME_JOINTS.copy(), lid_angle=float(lid)))
        qpos.append(scene.data.qpos.copy())
    return tp.new_replay(np.array(qpos), episode=4, drive="measured", frames=np.arange(2, 12))


# --- the replay file ---------------------------------------------------------------------------


def test_replay_round_trips_bit_exactly(replay, tmp_path):
    path = tp.save_replay(tmp_path / "ep004_replay.npz", replay)
    back = tp.load_replay(path)
    for f in dataclasses.fields(replay):
        a, b = getattr(replay, f.name), getattr(back, f.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), f.name
        else:
            assert a == b and type(a) is type(b), f.name
    assert back.fps == 30.0 and back.mujoco_version == mujoco.__version__


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("scene_config_sha256", "0" * 64, "twin_laptop_scene.json"),
        ("camera_config_sha256", "0" * 64, "twin_cameras.json"),
        ("mujoco_version", "3.1.4", "3.1.4"),
    ],
)
def test_replay_of_another_config_or_mujoco_is_refused(
    replay, tmp_path, view_script, monkeypatch, capsys, field, value, message
):
    path = tp.save_replay(tmp_path / "r.npz", dataclasses.replace(replay, **{field: value}))
    with pytest.raises(tp.ReplayMismatch, match=message):
        tp.load_replay(path)
    monkeypatch.setattr(view_script, "play_scene", lambda *a, **k: pytest.fail("it was played"))
    assert view_script.main(["--scene", "laptop", "--replay", str(path)]) == 2
    err = capsys.readouterr().err
    assert message in err and "git pull" in err


def test_a_joint_trajectory_is_not_a_scene_replay(tmp_path):
    np.savez(tmp_path / "q.npz", q=np.zeros((3, 6)), fps=30.0)
    with pytest.raises(tp.ReplayMismatch, match="not a laptop replay"):
        tp.load_replay(tmp_path / "q.npz")


def test_config_hash_ignores_line_endings_and_key_order(tmp_path):
    """A Windows checkout must give the lab PC's hash; a changed value must not."""
    doc = {"b": {"value": 1.5}, "a": [1, 2]}
    (tmp_path / "lf.json").write_bytes(json.dumps(doc, indent=1).encode())
    crlf = json.dumps(dict(reversed(doc.items())), indent=2).replace("\n", "\r\n")
    (tmp_path / "crlf.json").write_bytes(crlf.encode())
    (tmp_path / "other.json").write_bytes(json.dumps({**doc, "a": [1, 3]}).encode())
    a, b, c = (tp.config_sha256(tmp_path / f"{n}.json") for n in ("lf", "crlf", "other"))
    assert a == b != c
    for path in (tp.SCENE_CONFIG, tp.CAMERA_CONFIG):  # no encoding to get wrong on Windows
        assert path.read_bytes().isascii(), path


def test_loading_a_replay_needs_neither_torch_nor_the_dataset_libraries(replay, tmp_path):
    """The laptop without the dataset installs only numpy and mujoco."""
    path = tp.save_replay(tmp_path / "r.npz", replay)
    code = (
        "import sys; sys.path.insert(0, 'src')\n"
        "from twin import replay, scene\n"
        f"r = replay.load_replay({str(path)!r}); scene.LaptopScene(scene.load_scene_config())\n"
        "bad = {'torch', 'pandas', 'pyarrow', 'yaml', 'PIL'} & set(sys.modules)\n"
        "assert not bad, bad"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


# --- the viewer ----------------------------------------------------------------------------------


class _FakeViewer:
    """Stands in for mujoco.viewer's handle: records the state at every sync."""

    def __init__(self, model, data, n):
        self.data, self.n, self.seen = data, n, []
        self.opt = mujoco.MjvOption()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def is_running(self):
        return len(self.seen) < self.n

    def lock(self):
        return self

    def sync(self):
        self.seen.append(self.data.qpos.copy())


@pytest.mark.parametrize("loop", [False, True])
def test_viewer_shows_exactly_the_stored_states(replay, view_script, monkeypatch, loop):
    viewers, sleeps = [], []
    module = type(sys)("mujoco.viewer")

    def launch_passive(model, data):
        viewers.append(_FakeViewer(model, data, 14))
        return viewers[-1]

    module.launch_passive = launch_passive
    monkeypatch.setitem(sys.modules, "mujoco.viewer", module)
    monkeypatch.setattr(mujoco, "viewer", module, raising=False)
    monkeypatch.setattr(view_script, "check_display", lambda: None)
    monkeypatch.setattr(view_script.time, "sleep", sleeps.append)
    view_script.play_scene(replay, speed=0.5, loop=loop)
    tail = [0, 1, 2, 3] if loop else [9, 9, 9, 9]  # restart, or hold the last frame
    want = replay.qpos[[*range(10), *tail]]
    np.testing.assert_array_equal(np.array(viewers[0].seen), want)
    assert not viewers[0].opt.sitegroup.any()  # as in the videos
    assert max(sleeps) <= 2 / 30.0 and max(sleeps) > 1 / 30.0  # half speed


def test_viewer_options(replay, view_script, tmp_path, monkeypatch):
    path = tp.save_replay(tmp_path / "r.npz", replay)
    calls = []
    monkeypatch.setattr(
        view_script, "play_scene", lambda r, *, speed, loop: calls.append((r.episode, speed, loop))
    )
    laptop = ["--scene", "laptop"]
    assert view_script.main([*laptop, "--replay", str(path)]) == 0
    assert view_script.main([*laptop, "--replay", str(path), "--speed", "0.5", "--loop"]) == 0
    assert calls == [(4, 1.0, False), (4, 0.5, True)]
    for bad in (
        laptop,  # nothing to play
        ["--episode", "4"],  # only with the laptop scene
        [*laptop, "--demo-chunk"],  # the arm alone
        [*laptop, "--replay", str(path), "--speed", "0"],
    ):
        with pytest.raises(SystemExit):
            view_script.main(bad)


# --- the videos ----------------------------------------------------------------------------------


def _probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-of", "json"]
        + ["-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames"]
        + [str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)["streams"][0]


@needs_ffmpeg
def test_video_script_writes_every_frame(replay, video_script, tmp_path):
    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    try:  # environment check only: is an OpenGL context available at all?
        mujoco.Renderer(m, height=8, width=8).close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenGL context for off-screen rendering: {exc!r}")
    written = video_script.write_videos(replay, ["d405_0_rgb"], tmp_path)
    path = tmp_path / "ep004_twin_d405_0_rgb_measured.mp4"
    assert [w.path for w in written] == [path]
    p = _probe(path)
    assert int(p["nb_read_frames"]) == 10 and p["r_frame_rate"] == "30/1"
    assert (p["codec_name"], p["pix_fmt"]) == ("h264", "yuv420p")
    assert (p["width"], p["height"]) == (640, 480)
    assert written[0].seconds == pytest.approx(10 / 30)


@needs_ffmpeg
def test_mp4_writer_reports_a_failing_encoder(video_script, tmp_path):
    with pytest.raises(RuntimeError, match="ffmpeg"):
        with video_script.Mp4Writer(tmp_path / "no_such_folder" / "x.mp4", 64, 48) as w:
            for _ in range(50):
                w.write(np.zeros((48, 64, 3), np.uint8))


@needs_ffmpeg
def test_iter_rgb_reads_the_asked_frames(tmp_path):
    video = tmp_path / "test.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=30"]
        + ["-frames:v", "12", "-pix_fmt", "rgb24", "-c:v", "ffv1", str(video)],
        check=True,
    )
    reader = dd.FfmpegVideo(decoder=None)
    frames = list(reader.iter_rgb(video, 3, 5))
    assert len(frames) == 5 and frames[0].shape == (48, 64, 3) and frames[0].dtype == np.uint8
    for k, f in enumerate(frames):
        np.testing.assert_array_equal(f, reader.read_frame(video, 3 + k))


def test_side_by_side_is_the_twin_then_the_real_frame_with_labels(video_script):
    twin = np.full((480, 640, 3), 40, np.uint8)
    real = np.full((480, 640, 3), 200, np.uint8)
    out = video_script.side_by_side(twin, real)
    assert out.shape == (480, 1280, 3) and out.dtype == np.uint8
    below = out[60:]  # under the labels nothing is changed
    assert (below[:, :640] == 40).all() and (below[:, 640:] == 200).all()
    assert (out[:60, :640] != 40).any() and (out[:60, 640:] != 200).any()
    assert "not calibrated" in video_script.TWIN_LABEL and "main" in video_script.REAL_LABEL


def test_real_frames_are_the_main_camera_and_only_after_the_people_check(video_script, monkeypatch):
    """Privacy: the side camera shows people, so its real video is never read."""
    assert video_script.REAL_CAMERA == "observation.images.d405_0_rgb"
    ok, why = video_script.may_show_real(99, checked=())
    assert not ok and "check" in why
    assert video_script.may_show_real(99, checked=(99,))[0]
    monkeypatch.setitem(video_script.PEOPLE_CHECK, 99, True)
    assert video_script.may_show_real(99, checked=())[0]
    monkeypatch.setitem(video_script.PEOPLE_CHECK, 99, False)  # a person always wins
    ok, why = video_script.may_show_real(99, checked=(99,))
    assert not ok and "person" in why


# --- building a replay from a demo -------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    return dd.load_demo_data(DATASET)


@needs_data
def test_measured_replay_is_wp23s(data):
    r = tp.build_replay(data, 14, "measured")
    want = ts.replay_measured_joints(None, data, 14)
    assert r.qpos.tobytes() == want.rollout.qpos.tobytes()
    np.testing.assert_array_equal(r.frames, want.frames)
    assert r.drive == "measured" and r.episode == 14 and r.fps == 30.0


@needs_data
def test_commanded_replay_is_the_end_to_end_chain(data):
    """Recorded commands -> policy windows -> ActionsToJoints -> M1 -> the scene (WP 6.2, R4)."""
    pytest.importorskip("torch")
    from twin import controller as tc
    from twin.demo_check import track_episode

    r = tp.build_replay(data, 14, "commanded")
    tr = track_episode(data, 14)
    assert len(r.qpos) == len(tr.frames) == 64 * len(tr.starts) and r.drive == "commanded"
    np.testing.assert_array_equal(r.frames, tr.frames)
    q_meas = data.joint_state[data.rows(14), :6]
    params = tc.load_controller_params()
    assert params.model == "M1"
    gain = np.broadcast_to(np.asarray(params.gain, dtype=np.float64), (1, 6))
    q_hat = tc.simulate(tr.q_twin[None], q_meas[:1], params.delay, gain)[0, 0]
    arm = r.qpos[:, ts.LaptopScene(ts.load_scene_config())._arm_q]
    err = np.abs(arm - q_hat).max(axis=1)
    assert np.median(err) < 1e-2  # rad: the near-ideal servo follows M1's output


@needs_data
def test_unknown_drive_is_an_error(data):
    with pytest.raises(ValueError, match="drive"):
        tp.build_replay(data, 4, "dreamed")
