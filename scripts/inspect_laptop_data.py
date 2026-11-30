"""Read-only facts about the AWYI laptop-closing data (data onboarding, 30 Nov 2026).

Prints the facts recorded in ``docs/thesis/data_inventory.md`` so they can be reproduced:
features and units; the FK check that settles O1 (joint backup -> UR5 FK -> recorded EEF);
the action-to-state lag; gripper values; episodes and the 32/8 split; cameras, timestamps
and a frame-accuracy check; the dataset's own statistics (not the production files); and
which production files from ``configs/close.yaml`` are still missing.

With ``--frames`` it also writes frame 0 of every episode and camera (laptop, duck, Push-T,
cups) to ``laptop_data/other/g1_first_frames/<task>/`` and preview sheets to
``laptop_data/other/previews/``.

CPU only. Needs the system ``ffmpeg``/``ffprobe`` with an AV1 decoder (libdav1d); frames
are selected by decode index (``select=eq(n,N)``), never by approximate ``-ss`` seeking,
and each frame's pts is checked against the parquet timestamp. Nothing under the dataset
is written. This is not the G2 data checker.

Usage: python scripts/inspect_laptop_data.py [--frames]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from twin.robot import dh_transform, fk  # noqa: E402
from twin.transforms import geodesic_angle, rotvec_to_matrix, so3_log  # noqa: E402

LAPTOP = REPO / "laptop_data"
DATASET = LAPTOP / "dataset" / "close_desktop_lerobot_joint_3cam"
AWYI = REPO / "data_awyi"
G1_DATASETS = {
    "duck": "duck_0731",
    "push_t": "push_T_0807_filtered_avg010",
    "cups": "nest_four_cups",
}
JOINT_BAK = ".bak_joint_to_eef_20260606"
UNWRAP_BAK = ".bak_rotvec_unwrap_20260606"
# Nominal UR5e DH (a, d, alpha), only to show which arm the recorded EEF poses fit.
UR5E_DH = (
    (0.0, 0.1625, np.pi / 2),
    (-0.425, 0.0, 0.0),
    (-0.3922, 0.0, 0.0),
    (0.0, 0.1333, np.pi / 2),
    (0.0, 0.0997, -np.pi / 2),
    (0.0, 0.0996, 0.0),
)
# configs/close.yaml key -> expected_sha256 key.
PRODUCTION = {
    "checkpoint_path": "cosmos_checkpoint",
    "checkpoint_config_path": "cosmos_checkpoint_config",
    "action_stats_path": "cosmos_action_stats",
    "ctrl_world_checkpoint": "ctrl_world_checkpoint",
    "ctrl_world_stats": "ctrl_world_stats",
    "close": "reward_model_close",
}
HASH_LIMIT = 20 * 2**30


def section(title: str) -> None:
    print(f"\n== {title}")


def table(path: Path, columns: list[str] | None = None) -> dict[str, np.ndarray]:
    """Parquet columns as numpy arrays (list columns of numbers as float64 ``(rows, dim)``)."""
    t = pq.read_table(path, columns=columns, use_threads=False)
    out = {}
    for name in t.column_names:
        col = t.column(name).to_pylist()
        out[name] = np.asarray(col, dtype=np.float64 if isinstance(col[0], list) else None)
    return out


def episodes_table(root: Path) -> dict[str, np.ndarray]:
    """Episode index, length and per-camera video location from ``meta/episodes``."""
    path = next((root / "meta/episodes").rglob("*.parquet"))
    names = pq.read_schema(path).names
    return table(
        path, [n for n in names if n in ("episode_index", "length") or n.startswith("videos/")]
    )


def fk_dh(q: np.ndarray, dh) -> np.ndarray:
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    for j, (a, d, alpha) in enumerate(dh):
        T = T @ dh_transform(a, d, alpha, q[..., j])
    T_tcp = np.eye(4)
    T_tcp[2, 3] = 0.18
    return T @ T_tcp


def deg(x) -> np.ndarray:
    return np.degrees(x)


# --- ffmpeg helpers -------------------------------------------------------------------------


def probe(video: Path) -> dict:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,time_base,nb_frames,start_time",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)["streams"][0]


def select_frames(video: Path, frames: list[int], dest: str, vf_tail: str = "", raw: bool = False):
    """Decode ``video`` sequentially and keep the frames with decode index in ``frames``.

    Returns ``(pts_seconds, stdout_bytes)``: the exact pts (Fraction, from the stream time base)
    of each kept frame in increasing index order, and the raw rgb24 bytes if ``raw``.
    """
    expr = "+".join(f"eq(n\\,{n})" for n in sorted(set(frames)))
    vf = f"select='{expr}',showinfo" + (f",{vf_tail}" if vf_tail else "")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-c:v",
        "libdav1d",
        "-i",
        str(video),
        "-vf",
        vf,
        "-vsync",
        "0",
    ]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"] if raw else ["-y", dest]
    res = subprocess.run(cmd, capture_output=True, check=True)
    tb = Fraction(probe(video)["time_base"])
    pts = [
        int(m.group(1)) * tb
        for m in re.finditer(rb"showinfo.*?\bn:\s*\d+\s+pts:\s*(-?\d+)", res.stderr)
    ]
    if len(pts) != len(set(frames)):
        raise RuntimeError(f"{video}: asked for {len(set(frames))} frames, ffmpeg kept {len(pts)}")
    return pts, res.stdout


def read_png(path: Path) -> np.ndarray:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    )
    w, h = (int(probe(path)[k]) for k in ("width", "height"))
    return np.frombuffer(res.stdout, np.uint8).reshape(h, w, 3).astype(np.float64)


def video_index(
    root: Path, info: dict, episodes: dict, cam_key: str, ep: int
) -> tuple[Path, float]:
    """Video file and start time (s) of episode ``ep`` for camera ``cam_key``."""
    i = int(np.where(episodes["episode_index"] == ep)[0][0])
    pre = f"videos/{cam_key}/"
    rel = info["video_path"].format(
        video_key=cam_key,
        chunk_index=int(episodes[pre + "chunk_index"][i]),
        file_index=int(episodes[pre + "file_index"][i]),
    )
    return root / rel, float(episodes[pre + "from_timestamp"][i])


def frame_number(t: float, fps: int) -> int:
    n = round(t * fps)
    if abs(n - t * fps) > 1e-3:
        raise ValueError(f"time {t} s is not on the {fps} fps frame grid")
    return n


# --- facts ----------------------------------------------------------------------------------


def facts() -> None:
    info = json.loads((DATASET / "meta/info.json").read_text())
    info_bak = json.loads((DATASET / f"meta/info.json{JOINT_BAK}").read_text())
    section("Files and features (meta/info.json)")
    print(f"dataset: {DATASET} -> {DATASET.resolve()}")
    print(
        f"codebase {info['codebase_version']}, robot_type {info['robot_type']!r}, "
        f"fps {info['fps']}, episodes {info['total_episodes']}, frames {info['total_frames']}, "
        f"splits {info['splits']}"
    )
    for key in ("observation.state", "action"):
        f, fb = info["features"][key], info_bak["features"][key]
        print(f"{key}: {f['dtype']} {f['shape']} names {f['names']}")
        print(f"  (info.json{JOINT_BAK}: {fb['names']})")

    data = DATASET / "data/chunk-000/file-000.parquet"
    cur, jnt, unw = (
        table(data),
        table(Path(f"{data}{JOINT_BAK}")),
        table(Path(f"{data}{UNWRAP_BAK}")),
    )
    same = all(
        np.array_equal(cur[c], jnt[c]) for c in ("episode_index", "frame_index", "timestamp")
    )
    S, A = cur["observation.state"], cur["action"]
    SJ, AJ = jnt["observation.state"], jnt["action"]
    ep, fr = cur["episode_index"], cur["frame_index"]
    first, last = fr == 0, np.r_[ep[1:] != ep[:-1], True]

    section("O1: joints or EEF? FK of the joint backup against the current file")
    print(f"rows aligned with the joint backup (episode, frame, timestamp): {same}")
    print(f"current state row 0: {np.round(S[0], 4)}\njoint backup row 0:  {np.round(SJ[0], 4)}")
    R_rec = rotvec_to_matrix(S[:, 3:6])
    for name, T in (
        ("UR5 (twin.robot.fk, TCP 0.18 m)", fk(SJ[:, :6])),
        ("UR5e nominal DH, TCP 0.18 m", fk_dh(SJ[:, :6], UR5E_DH)),
    ):
        dp = np.linalg.norm(T[:, :3, 3] - S[:, :3], axis=1) * 1e3
        g = deg(geodesic_angle(T[:, :3, :3], R_rec))
        print(
            f"state, {name}: position error median {np.median(dp):.2f} mm, max {dp.max():.2f} mm; "
            f"rotation median {np.median(g):.3f} deg, max {g.max():.3f} deg"
        )
    T = fk(SJ[:, :6])
    res_p = np.einsum("nji,nj->ni", T[:, :3, :3], S[:, :3] - T[:, :3, 3]) * 1e3
    res_r = deg(so3_log(np.swapaxes(T[:, :3, :3], 1, 2) @ R_rec))
    print(
        f"state residual in the tool frame: position mean {np.round(res_p.mean(0), 2)} mm "
        f"(std {np.round(res_p.std(0), 2)}), rotation mean {np.round(res_r.mean(0), 3)} deg "
        f"(std {np.round(res_r.std(0), 3)})"
    )
    TA = fk(AJ[:, :6])
    dpa = np.linalg.norm(TA[:, :3, 3] - A[:, :3], axis=1) * 1e3
    ga = deg(geodesic_angle(TA[:, :3, :3], rotvec_to_matrix(A[:, 3:6])))
    home = np.all(
        np.abs(AJ[:, :6] - [0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0]) < 1e-6, axis=1
    )
    print(
        f"action, UR5 FK of the joint action vs EEF action: position max {dpa.max():.2e} mm; "
        f"rotation max {ga[~home].max():.2e} deg off the home target, {ga[home].max():.3f} deg "
        f"on the {home.sum()} rows whose joint target is home [0, -pi/2, pi/2, -pi/2, -pi/2, 0]"
    )
    ends = bool(np.all(first[home] | last[home] | np.r_[last[1:], False][home]))
    print(
        f"home-target rows are frame 0 or one of the last two frames of an episode: {ends}; "
        f"EEF action rotvec there {np.round(A[home][0, 3:6], 4)}, "
        f"FK gives {np.round(so3_log(TA[home][0, :3, :3]), 4)}"
    )
    far = np.abs(np.linalg.norm(S[:, 3:6], axis=1) - np.pi) > 0.1
    g_pos = deg(geodesic_angle(T[far, :3, :3], R_rec[far]))
    g_neg = deg(geodesic_angle(T[far, :3, :3], rotvec_to_matrix(-S[far, 3:6])))
    print(
        f"rotation sign ({far.sum()} rows with | |r| - pi | > 0.1): "
        f"+rotvec max {g_pos.max():.2f} deg, -rotvec min {g_neg.min():.2f} deg"
    )
    SU = unw["observation.state"]
    n_cur, n_unw = np.linalg.norm(S[:, 3:6], axis=1), np.linalg.norm(SU[:, 3:6], axis=1)
    changed = int((np.abs(SU[:, 3:6] - S[:, 3:6]).max(1) > 1e-6).sum())
    moved = deg(geodesic_angle(rotvec_to_matrix(SU[:, 3:6]), R_rec)).max()
    print(
        f"|rotvec| state: current [{n_cur.min():.4f}, {n_cur.max():.4f}], "
        f"before unwrap [{n_unw.min():.4f}, {n_unw.max():.4f}]; unwrap changed {changed} "
        f"state rows, rotation change max {moved:.1e} deg"
    )
    other = np.linalg.norm(S[:, 3:6] - A[:, 3:6], axis=1) > 1.0
    plus = first & (S[:, 3] > 0)
    print(
        f"episodes whose state rx at frame 0 is > 0: {ep[plus].tolist()} "
        f"({int(plus.sum())} of {int(first.sum())}); "
        f"action rx > 0 anywhere: {int((A[:, 3] > 0).sum())} rows; "
        f"rows with |r_state - r_action| > 1 rad: {int(other.sum())} "
        f"in episodes {sorted(set(ep[other].tolist()))}"
    )

    section("Units and ranges")
    print(f"EEF position [m] min {np.round(S[:, :3].min(0), 4)} max {np.round(S[:, :3].max(0), 4)}")
    qmin, qmax = np.round(SJ[:, :6].min(0), 3), np.round(SJ[:, :6].max(0), 3)
    print(f"joints [rad] (backup) min {qmin} max {qmax}")
    q0 = SJ[first, :6]
    print(f"joints at frame 0 [rad] min {np.round(q0.min(0), 3)} max {np.round(q0.max(0), 3)}")
    for name, g in (("state", S[:, 6]), ("action", A[:, 6])):
        v, c = np.unique(np.round(g * 255, 3), return_counts=True)
        print(f"gripper {name} x 255: {dict(zip(v.tolist(), c.tolist(), strict=True))}")
    qd = deg(np.abs(np.diff(SJ[:, :6], axis=0))[ep[1:] == ep[:-1]] * info["fps"])
    p99 = np.round(np.percentile(qd, 99, axis=0), 1)
    print(f"measured joint speed [deg/s]: p99 {p99} max {np.round(qd.max(0), 1)}")
    i = np.arange(len(ep) - 2)
    ok = (ep[i + 2] == ep[i]) & ~home[i] & ~home[i + 2]  # 15 Hz = every 2nd frame, no home rows
    dp = np.linalg.norm(A[i + 2, :3] - A[i, :3], axis=1)[ok] * 1e3
    dr = deg(geodesic_angle(rotvec_to_matrix(A[i, 3:6]), rotvec_to_matrix(A[i + 2, 3:6])))[ok]
    print(
        f"commanded waypoint step at 15 Hz (home rows excluded): position median "
        f"{np.median(dp):.2f} p99 {np.percentile(dp, 99):.2f} max {dp.max():.2f} mm; rotation "
        f"median {np.median(dr):.3f} p99 {np.percentile(dr, 99):.3f} max {dr.max():.3f} deg"
    )

    section("Commanded joints vs measured joints: lag")
    lags = []
    for k in range(16):
        i = np.where(ep[k:] == ep[: len(ep) - k])[0]
        lags.append(np.linalg.norm(AJ[i, :6] - SJ[i + k, :6], axis=1).mean())
    k = int(np.argmin(lags))
    print("mean |q_cmd(t) - q(t+k)| [rad] for k = 0..15: " + " ".join(f"{x:.4f}" for x in lags))
    print(f"best k = {k} frames = {1000 * k / info['fps']:.0f} ms at {info['fps']} fps")

    section("Episodes and split")
    episodes = episodes_table(DATASET)
    lens = episodes["length"].astype(int)
    print(
        f"{len(lens)} episodes, lengths min {lens.min()} median {int(np.median(lens))} "
        f"max {lens.max()}, total {lens.sum()}; lengths {lens.tolist()}"
    )
    ts_err = np.abs(cur["timestamp"] - fr / info["fps"]).max()
    print(f"timestamp == frame_index / fps: max error {ts_err:.1e} s")
    # Rollout chunk k (32 actions at 15 Hz) ends at 30 Hz frame 64 k; a demo covers it if it exists.
    cover = [int((lens >= 64 * k + 1).sum()) for k in range(1, 6)]
    print(
        f"duration {lens.min() / info['fps']:.1f}-{lens.max() / info['fps']:.1f} s; demos covering "
        f"rollout chunk k = 1..5 (frame 64 k exists): {cover}"
    )
    done_ok = bool(np.array_equal(cur["next.done"].astype(bool), last))
    print(f"next.done is True exactly on the last frame of each episode: {done_ok}")
    tree = ast.parse((REPO / "src/rlinf_modified/tasks.py").read_text())
    train = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_CLOSE_TRAIN"
    )
    evals = sorted(set(range(len(lens))) - set(train))
    print(
        f"split (src/rlinf_modified/tasks.py): {len(train)} train, {len(evals)} eval {evals}; "
        f"eval lengths {lens[evals].tolist()}"
    )
    png_eps = sorted(
        int(p.name.split("-")[1])
        for p in (DATASET / "images/observation.images.d405_0_rgb").iterdir()
    )
    print(
        f"decoded PNG frames exist for d405_0_rgb episodes {png_eps} "
        f"({sum(1 for _ in (DATASET / 'images').rglob('*.png'))} files)"
    )

    section("Cameras")
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    for cam in cams:
        v = info["features"][cam]["info"]
        p = probe(DATASET / info["video_path"].format(video_key=cam, chunk_index=0, file_index=0))
        print(
            f"{cam}: info {v['video.codec']} {v['video.width']}x{v['video.height']} "
            f"{v['video.pix_fmt']} {v['video.fps']} fps | ffprobe {p['codec_name']} "
            f"{p['width']}x{p['height']} {p['r_frame_rate']} nb_frames {p['nb_frames']} "
            f"time_base {p['time_base']} start {p['start_time']}"
        )
    starts = np.stack([episodes[f"videos/{c}/from_timestamp"] for c in cams])
    stops = np.stack([episodes[f"videos/{c}/to_timestamp"] for c in cams])
    span_err = np.abs((stops - starts) * info["fps"] - lens).max()
    print(
        f"from_timestamp identical across cameras: {bool(np.all(starts == starts[0]))}; "
        f"(to - from) * fps == length: max error {span_err:.1e} frames"
    )
    print("frame-accuracy check (d405_0_rgb; expected time = from_timestamp + parquet timestamp):")
    cam = "observation.images.d405_0_rgb"
    for e, f in ((1, 0), (3, 110)):
        video, t0 = video_index(DATASET, info, episodes, cam, e)
        t = t0 + float(cur["timestamp"][(ep == e) & (fr == f)][0])
        n = frame_number(t, info["fps"])
        pts, raw = select_frames(video, [n], "", raw=True)
        x = np.frombuffer(raw, np.uint8).reshape(480, 640, 3).astype(np.float64)
        mse = {
            k: (
                (x - read_png(DATASET / f"images/{cam}/episode-{e:06d}/frame-{k:06d}.png")) ** 2
            ).mean()
            for k in (f - 1, f, f + 1)
            if k >= 0
        }
        print(
            f"  episode {e} frame {f}: index n = {n}, pts {float(pts[0]):.6f} s vs expected "
            f"{t:.6f} s (diff {1e3 * (float(pts[0]) - t):.3f} ms); MSE vs lab PNG frames "
            + ", ".join(f"{k}: {m:.2f}" for k, m in mse.items())
        )
    ver = subprocess.run(
        ["ffmpeg", "-version"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    dec = [
        ln.strip()
        for ln in subprocess.run(
            ["ffmpeg", "-hide_banner", "-decoders"], capture_output=True, text=True
        ).stdout.splitlines()
        if "libdav1d" in ln
    ]
    print(f"{ver}; decoder used: {dec[0] if dec else 'libdav1d NOT AVAILABLE'}")
    calib = [
        p
        for p in AWYI.rglob("*")
        if re.search(
            r"intrinsic|extrinsic|calib|camera_info|\.urdf$|\.xml$|\.stl$|\.obj$|\.dae$",
            p.name,
            re.I,
        )
    ]
    print(
        f"files named like calibration, URDF, MJCF, meshes in data_awyi/: {len(calib)} {calib[:5]}"
    )

    section("Statistics: dataset stats (meta/stats.json), NOT the production files")
    st = json.loads((DATASET / "meta/stats.json").read_text())
    for key in ("observation.state", "action"):
        for q in ("q01", "q99"):
            print(f"{key} {q}: {np.round(np.asarray(st[key][q]), 4).tolist()}")
    print(
        "production reads Ctrl-World stat.json keys 'state_01'/'state_99' "
        "(world_model_ctrl_world_env.py:1220) and the policy action stats' q01/q99 (qnorm)"
    )

    section("Production files named in configs/close.yaml")
    cfg = (REPO / "configs/close.yaml").read_text()
    sha = dict(re.findall(r"^\s+(\w+): ([0-9a-f]{64})$", cfg, re.M))
    roots = [LAPTOP / "stats", LAPTOP / "checkpoints", AWYI]
    found_paths = [str(p) for r in roots if r.exists() for p in r.rglob("*")]
    for key, sha_key in PRODUCTION.items():
        expected = re.search(rf"^\s+{key}: (\S+)$", cfg, re.M).group(1)
        tail = "/".join(Path(expected).parts[-2:])
        hits = [p for p in found_paths if p.endswith(tail)]
        status = "MISSING"
        if hits:
            p = Path(hits[0])
            if p.is_file() and p.stat().st_size < HASH_LIMIT:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                status = f"FOUND {p}, sha256 {'matches' if h == sha.get(sha_key) else 'DIFFERS'}"
            else:
                status = f"FOUND {p}, not hashed"
        print(f"{key}: {status}  (expects .../{tail})")


# --- frames ---------------------------------------------------------------------------------


def first_frames(task: str, root: Path, out: Path) -> tuple[int, int]:
    """Frame 0 of every episode and camera of ``root`` as ``out/ep{e:03d}_{cam}.png``."""
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    episodes = episodes_table(root)
    parts = [
        table(p, ["episode_index", "frame_index", "timestamp"])
        for p in sorted((root / "data").glob("*/*.parquet"))
    ]
    data = {
        k: np.concatenate([t[k] for t in parts])
        for k in ("episode_index", "frame_index", "timestamp")
    }
    t_first = {
        int(e): float(
            data["timestamp"][(data["episode_index"] == e) & (data["frame_index"] == 0)][0]
        )
        for e in episodes["episode_index"]
    }
    out.mkdir(parents=True, exist_ok=True)
    count, worst = 0, 0.0
    for cam in [k for k, v in info["features"].items() if v["dtype"] == "video"]:
        by_file: dict[Path, list[tuple[int, int, float]]] = {}
        for e in episodes["episode_index"].astype(int):
            video, t0 = video_index(root, info, episodes, cam, e)
            t = t0 + t_first[e]
            by_file.setdefault(video, []).append((frame_number(t, fps), e, t))
        for video, items in by_file.items():
            items.sort()
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                pts, _ = select_frames(video, [n for n, _, _ in items], f"{tmp}/f_%05d.png")
                for (_n, e, t), p, src in zip(
                    items, pts, sorted(Path(tmp).glob("f_*.png")), strict=True
                ):
                    worst = max(worst, abs(float(p) - t))
                    shutil.move(src, out / f"ep{e:03d}_{cam.split('.')[-1]}.png")
                    count += 1
    size = sum(p.stat().st_size for p in out.glob("*.png"))
    print(
        f"{task}: {count} PNGs, {size / 2**20:.1f} MiB, "
        f"max |pts - expected| = {1e3 * worst:.3f} ms -> {out}"
    )
    return count, size


def previews(
    out: Path, episodes_shown=(0, 6, 20, 37), sheet_episode: int = 0, steps: int = 8
) -> None:
    info = json.loads((DATASET / "meta/info.json").read_text())
    episodes = episodes_table(DATASET)
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    out.mkdir(parents=True, exist_ok=True)
    for cam in cams:  # 2x2 sheet of frame 0 of four episodes (train 0, eval 6, 20, 37)
        frames = [
            frame_number(video_index(DATASET, info, episodes, cam, e)[1], info["fps"])
            for e in episodes_shown
        ]
        video = video_index(DATASET, info, episodes, cam, episodes_shown[0])[0]
        select_frames(
            video,
            frames,
            str(out / f"first_frames_{cam.split('.')[-1]}.png"),
            vf_tail="scale=320:240,tile=2x2",
        )
    length = int(episodes["length"][sheet_episode])
    picks = np.linspace(0, length - 1, steps).round().astype(int)
    rows = []
    for cam in cams:  # contact sheet: one row per camera, `steps` evenly spaced frames
        video, t0 = video_index(DATASET, info, episodes, cam, sheet_episode)
        n0 = frame_number(t0, info["fps"])
        dest = out / f"_row_{cam.split('.')[-1]}.png"
        select_frames(
            video, [n0 + int(k) for k in picks], str(dest), vf_tail=f"scale=320:240,tile={steps}x1"
        )
        rows.append(dest)
    sheet = out / f"contact_sheet_ep{sheet_episode:03d}.png"
    inputs = [a for r in rows for a in ("-i", str(r))]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            *inputs,
            "-filter_complex",
            f"vstack=inputs={len(rows)}",
            "-y",
            str(sheet),
        ],
        check=True,
    )
    for r in rows:
        r.unlink()
    names = sorted(p.name for p in out.glob("*.png"))
    print(f"previews: {names} (contact sheet frames {picks.tolist()}, rows {cams})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--frames", action="store_true", help="also write first frames and previews"
    )
    args = parser.parse_args()
    if not DATASET.exists():
        sys.exit(f"dataset not found: {DATASET} (see laptop_data/MANIFEST.md)")
    facts()
    if args.frames:
        section("Frames")
        other = LAPTOP / "other"
        total = [first_frames("laptop", DATASET, other / "g1_first_frames/laptop")]
        total += [
            first_frames(t, AWYI / d, other / "g1_first_frames" / t) for t, d in G1_DATASETS.items()
        ]
        print(f"total: {sum(c for c, _ in total)} PNGs, {sum(s for _, s in total) / 2**20:.1f} MiB")
        previews(other / "previews")


if __name__ == "__main__":
    main()
