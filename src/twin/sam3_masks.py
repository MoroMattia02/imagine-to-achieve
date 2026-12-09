"""SAM 3 masks in the main environment: the adapter around the runner (WP 4.3, spec §2).

SAM 3 needs Python >= 3.12 and CUDA, so it runs in its own environment (``/data/moro/envs/sam3``)
as a separate process, ``scripts/sam3_runner.py``. This module never imports SAM 3 or torch:

- ``run_sam3`` writes a job file, calls the runner with the SAM 3 environment's Python as a
  subprocess (``HF_HOME`` set, ``HF_HUB_OFFLINE=1``, no ``PYTHONPATH``) and reads its files back
  as ``Instance``s. Errors are explicit: ``Sam3RunnerNotFound`` (Python or runner missing),
  ``FileNotFoundError`` (an image, before the call), ``Sam3CudaUnavailable`` (the runner's exit
  code 3), ``Sam3RunnerFailed`` (any other non-zero exit code, with the runner's stderr) and
  ``Sam3OutputError`` (missing or malformed output).
- ``select_instances`` / ``merge_instances`` apply one part's rule of the frozen prompt config
  (``configs/sam3_prompts.json``): the top ``expected`` instances with score >= ``min_score``,
  named left to right by mask centroid, with ``count_mismatch:<part>`` when a different number
  passes; or the union of every piece >= ``min_score`` (the robot), with ``empty:<part>`` when none
  passes. ``to_maskset`` builds the ``twin.masks.MaskSet`` of one image from a task and camera's
  parts.
- ``first_frame_images`` lists the first frames of the four tasks without the dev set, and
  ``coverage_table`` counts, per task, camera and part, the frames whose part is right; it refuses
  dev frames (they are excluded from every reported number).
- ``check_environment_report`` is S1's check of the runner's ``--check-env`` report: SAM 3
  imports, CUDA is there, the commit is known, and the weights lie under ``/data/moro`` (not the
  home folder) with the frozen sha256.

Image ids: ``"<task>/ep<NNN>/<dataset camera key>/f<frame>"``. The other three tasks call the
first D405 ``d405_rgb``; its physical name is ``d405_0_rgb``, as in the laptop dataset
(``data_inventory.md`` §1.3; the same physical camera is assumed, check).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from twin.cameras import DATASET_IMAGE_SIZE, PHYSICAL_CAMERAS
from twin.masks import MaskSet

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = REPO_ROOT / "scripts" / "sam3_runner.py"
PROMPT_CONFIG_PATH = REPO_ROOT / "configs" / "sam3_prompts.json"
FIRST_FRAMES = REPO_ROOT / "laptop_data" / "other" / "g1_first_frames"
SAM3_PYTHON = Path("/data/moro/envs/sam3/bin/python")
HF_HOME = Path("/data/moro/cache/huggingface")
DATA_ROOT = Path("/data/moro")

EXIT_NO_CUDA = 3  # scripts/sam3_runner.py's exit codes
EXIT_MISSING_IMAGE = 4
SCHEMA_VERSION = 1
DATASET_CAMERAS = {"d405_rgb": "d405_0_rgb"}  # other tasks' key -> physical name (check)
MODES = ("instances", "union")
_IMAGE_ID = re.compile(r"^(?P<task>[a-z_]+)/ep(?P<ep>\d{3,})/(?P<cam>[a-z0-9_]+)/f(?P<frame>\d+)$")
_FRAME_FILE = re.compile(r"^ep(?P<ep>\d{3,})_(?P<cam>[a-z0-9_]+)\.png$")


class Sam3Error(RuntimeError):
    """Base class of the adapter's errors about the runner."""


class Sam3RunnerNotFound(Sam3Error):
    """The SAM 3 environment's Python or the runner script does not exist."""


class Sam3CudaUnavailable(Sam3Error):
    """The runner found no CUDA GPU (exit code 3)."""


class Sam3RunnerFailed(Sam3Error):
    """The runner exited with a non-zero code other than 3."""


class Sam3OutputError(Sam3Error):
    """The runner's output files are missing or malformed."""


@dataclass(frozen=True)
class Instance:
    """One SAM 3 instance: the prompt, its score, ``bool[H, W]`` mask and box (x0, y0, x1, y1)."""

    prompt: str
    score: float
    mask: np.ndarray
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Sam3Output:
    """``instances[image_id][prompt]``: every instance above the floor; ``run``: the run info."""

    instances: dict[str, dict[str, list[Instance]]]
    run: dict


# --- image ids and the first frames ---------------------------------------------------------------


def make_image_id(task: str, episode: int, camera_key: str, frame: int = 0) -> str:
    return f"{task}/ep{episode:03d}/{camera_key}/f{frame}"


def parse_image_id(image_id: str) -> tuple[str, int, str, int]:
    """``"laptop/ep004/d405_0_rgb/f0"`` -> ``("laptop", 4, "d405_0_rgb", 0)``."""
    m = _IMAGE_ID.match(image_id)
    if m is None:
        raise ValueError(f"image id {image_id!r} is not <task>/ep<NNN>/<camera>/f<frame>")
    return m["task"], int(m["ep"]), m["cam"], int(m["frame"])


def physical_camera(camera_key: str) -> str:
    """The physical camera name (``twin.cameras.PHYSICAL_CAMERAS``) of a dataset camera key."""
    name = DATASET_CAMERAS.get(camera_key, camera_key)
    if name not in PHYSICAL_CAMERAS:
        raise ValueError(f"unknown camera key {camera_key!r}")
    return name


def load_prompt_config(path: Path = PROMPT_CONFIG_PATH) -> dict:
    """Read the frozen prompt config and check its structure; raises ``ValueError``."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    floor = cfg.get("model", {}).get("processor_floor")
    if not isinstance(floor, (int, float)) or not 0 <= floor < 1:
        raise ValueError(f"model.processor_floor must be in [0, 1), got {floor!r}")
    dev = cfg.get("dev_set", {}).get("episodes")
    if not isinstance(dev, dict) or set(dev) != set(cfg.get("tasks", {})):
        raise ValueError("dev_set.episodes must name the same tasks as tasks")
    for task, cameras in cfg["tasks"].items():
        for camera, parts in cameras.items():
            physical_camera(camera)
            prompts = [p["prompt"] for p in parts.values()]
            if len(set(prompts)) != len(prompts):
                raise ValueError(f"{task}/{camera}: two parts share a prompt")
            for part, rule in parts.items():
                where = f"{task}/{camera}/{part}"
                if rule.get("mode") not in MODES:
                    raise ValueError(f"{where}: mode must be one of {MODES}")
                expected = rule.get("expected")
                if not isinstance(expected, int) or isinstance(expected, bool) or expected < 0:
                    raise ValueError(f"{where}: expected must be an integer >= 0")
                if rule["mode"] == "union" and expected != 1:
                    raise ValueError(f"{where}: a union part has expected 1")
                score = rule.get("min_score")
                if not isinstance(score, (int, float)) or not floor <= score <= 1:
                    raise ValueError(f"{where}: min_score must be in [processor_floor, 1]")
                if not isinstance(rule.get("prompt"), str) or not rule["prompt"]:
                    raise ValueError(f"{where}: prompt must be a non-empty string")
    return cfg


def is_dev_frame(image_id: str, config: Mapping) -> bool:
    task, episode, _, _ = parse_image_id(image_id)
    return episode in config["dev_set"]["episodes"][task]


def first_frame_images(
    frames_root: Path = FIRST_FRAMES,
    config: Mapping | None = None,
    *,
    tasks: Sequence[str] | None = None,
    include_dev: bool = False,
) -> dict[str, Path]:
    """Image id -> path of every first frame ``<root>/<task>/ep<NNN>_<camera>.png``.

    Only the config's tasks and cameras; ordered by the config's task order, then episode, then
    camera. The dev set is left out unless ``include_dev`` (it is excluded from every number).
    """
    config = load_prompt_config() if config is None else config
    out: dict[str, Path] = {}
    for task in tasks or list(config["tasks"]):
        folder = Path(frames_root) / task
        if not folder.is_dir():
            raise FileNotFoundError(f"no first frames for {task!r} in {folder}")
        cameras = config["tasks"][task]
        found = []
        for path in folder.iterdir():
            m = _FRAME_FILE.match(path.name)
            if m and m["cam"] in cameras:
                found.append((int(m["ep"]), m["cam"], path))
        for episode, camera, path in sorted(found, key=lambda f: (f[0], f[1])):
            image_id = make_image_id(task, episode, camera)
            if include_dev or not is_dev_frame(image_id, config):
                out[image_id] = path
    return out


def prompts_for(image_id: str, config: Mapping) -> list[str]:
    """The prompts of an image's task and camera, in the config's part order."""
    task, _, camera, _ = parse_image_id(image_id)
    return [rule["prompt"] for rule in config["tasks"][task][camera].values()]


# --- the subprocess -------------------------------------------------------------------------------


def _check_executables(env_python: Path, runner: Path) -> None:
    if not Path(env_python).is_file():
        raise Sam3RunnerNotFound(f"SAM 3 environment's python not found: {env_python}")
    if not Path(runner).is_file():
        raise Sam3RunnerNotFound(f"SAM 3 runner not found: {runner}")


def _subprocess_env(hf_home: Path, offline: bool) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # the runner imports nothing from the repo
    env["HF_HOME"] = str(hf_home)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    return env


def _raise_for_exit(proc: subprocess.CompletedProcess) -> None:
    if proc.returncode == 0:
        return
    tail = (proc.stderr or "").strip()[-2000:]
    if proc.returncode == EXIT_NO_CUDA:
        raise Sam3CudaUnavailable(f"the SAM 3 runner found no CUDA GPU: {tail}")
    raise Sam3RunnerFailed(f"the SAM 3 runner failed with exit code {proc.returncode}: {tail}")


def call_sam3_runner(
    images: Mapping[str, Path],
    prompts: Mapping[str, Sequence[str]],
    *,
    env_python: Path = SAM3_PYTHON,
    out_dir: Path,
    runner: Path = RUNNER_PATH,
    hf_home: Path = HF_HOME,
    score_floor: float = 0.05,
    checkpoint_sha256: str | None = None,
    offline: bool = True,
    timeout: float | None = None,
) -> dict[str, list[str]]:
    """Write ``out_dir/job.json`` and run ``env_python runner --job out_dir/job.json --out
    out_dir``; return the job's prompts per image (``expected`` for the readers below).

    Nothing is read back, so a large job does not have to fit in memory: read it with
    ``iter_sam3_output``. Raises the errors listed in the module docstring.
    """
    if set(prompts) != set(images):
        raise ValueError("prompts must name exactly the images given")
    _check_executables(env_python, runner)
    missing = [str(p) for p in images.values() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) not found, e.g. {missing[:3]}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job = {
        "schema_version": SCHEMA_VERSION,
        "score_floor": float(score_floor),
        "checkpoint_sha256": checkpoint_sha256,
        "images": [
            {"id": i, "path": str(Path(p).resolve()), "prompts": list(prompts[i])}
            for i, p in images.items()
        ],
    }
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=1), encoding="utf-8")
    proc = subprocess.run(
        [str(env_python), str(runner), "--job", str(job_path), "--out", str(out_dir)],
        env=_subprocess_env(hf_home, offline),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    _raise_for_exit(proc)
    return {i: list(prompts[i]) for i in images}


def run_sam3(
    images: Mapping[str, Path],
    prompts: Mapping[str, Sequence[str]],
    *,
    out_dir: Path,
    **kwargs,
) -> Sam3Output:
    """Run SAM 3 on ``images`` (id -> path) with ``prompts`` (id -> prompts) and read every
    instance above the floor back into memory (``Sam3Output``). Keyword arguments as
    ``call_sam3_runner``. Each instance mask is ``bool[480, 640]`` (0.3 MB) and SAM 3 returns
    tens per image above the 0.05 floor, so for many images use ``call_sam3_runner`` and
    ``iter_sam3_output`` instead.
    """
    expected = call_sam3_runner(images, prompts, out_dir=out_dir, **kwargs)
    return read_sam3_output(out_dir, expected)


def read_sam3_run(
    out_dir: Path, expected: Mapping[str, Sequence[str]] | None = None
) -> tuple[list, dict]:
    """The image entries and the run info of a runner's ``result.json``, checked against
    ``expected`` (id -> prompts) when given; raises ``Sam3OutputError``."""
    out_dir = Path(out_dir)
    try:
        result = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
        entries = result["images"]
        run = result["run"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise Sam3OutputError(f"cannot read {out_dir / 'result.json'}: {exc}") from exc
    if result.get("schema_version") != SCHEMA_VERSION:
        raise Sam3OutputError(
            f"result.json: unknown schema_version {result.get('schema_version')!r}"
        )
    ids = [e.get("id") for e in entries]
    if expected is not None and ids != list(expected):
        missing = sorted(set(expected) - set(ids))
        extra = sorted(set(ids) - set(expected))
        raise Sam3OutputError(
            f"result.json images differ from the job: missing {missing}, extra {extra}"
        )
    return entries, run


def iter_sam3_output(
    out_dir: Path, expected: Mapping[str, Sequence[str]] | None = None
) -> Iterator[tuple[str, dict[str, list[Instance]]]]:
    """``(image_id, {prompt: [Instance, ...]})`` for each image of a runner's output, one at a
    time (only one image's masks in memory). Checks as ``read_sam3_output``."""
    entries, _ = read_sam3_run(out_dir, expected)
    for e in entries:
        prompts = None if expected is None else expected[e["id"]]
        yield e["id"], _read_image(Path(out_dir), e, prompts)


def read_sam3_output(
    out_dir: Path, expected: Mapping[str, Sequence[str]] | None = None
) -> Sam3Output:
    """Read a runner's ``result.json`` and ``.npz`` files into memory; check them against
    ``expected`` (id -> prompts) when given. Raises ``Sam3OutputError`` on anything missing or
    malformed."""
    _, run = read_sam3_run(out_dir, expected)
    return Sam3Output(instances=dict(iter_sam3_output(out_dir, expected)), run=run)


def _read_image(
    out_dir: Path, e: Mapping, prompts: Sequence[str] | None
) -> dict[str, list[Instance]]:
    where = f"{e.get('id')} ({e.get('file')})"
    if prompts is not None and list(e.get("prompts", [])) != list(prompts):
        raise Sam3OutputError(
            f"{where}: prompts {e.get('prompts')} differ from the job {list(prompts)}"
        )
    path = out_dir / str(e.get("file"))
    try:
        with np.load(path) as z:
            masks, scores = z["masks"], z["scores"]
            boxes, index = z["boxes"], z["prompt_index"]
    except (OSError, KeyError, ValueError) as exc:
        raise Sam3OutputError(f"{where}: cannot read the npz: {exc}") from exc
    h, w = e.get("height"), e.get("width")
    n = len(scores)
    if masks.dtype != np.bool_ or masks.shape != (n, h, w):
        raise Sam3OutputError(
            f"{where}: masks have shape {masks.shape} and dtype {masks.dtype}, "
            f"expected bool {(n, h, w)}"
        )
    if boxes.shape != (n, 4) or index.shape != (n,):
        raise Sam3OutputError(
            f"{where}: boxes {boxes.shape} or prompt_index {index.shape} do not match {n}"
        )
    names = list(e["prompts"])
    counts = np.bincount(index, minlength=len(names)) if n else np.zeros(len(names), int)
    if len(counts) != len(names) or list(counts) != list(e.get("n_instances", [])):
        raise Sam3OutputError(
            f"{where}: instances per prompt {list(counts)} vs {e.get('n_instances')}"
        )
    if n and not np.all((scores >= 0) & (scores <= 1)):
        raise Sam3OutputError(f"{where}: scores outside [0, 1]")
    out: dict[str, list[Instance]] = {p: [] for p in names}
    for k in range(n):
        prompt = names[int(index[k])]
        box = tuple(float(v) for v in boxes[k])
        out[prompt].append(Instance(prompt=prompt, score=float(scores[k]), mask=masks[k], box=box))
    return out


# --- selection ------------------------------------------------------------------------------------


def _centroid(inst: Instance) -> tuple[float, float]:
    rows, cols = np.nonzero(inst.mask)
    if cols.size:
        return float(cols.mean()), float(rows.mean())
    x0, y0, x1, y1 = inst.box  # an empty mask: the box centre
    return (x0 + x1) / 2, (y0 + y1) / 2


def select_instances(
    instances: Sequence[Instance], expected_count: int, min_score: float, *, part: str = "object"
) -> tuple[list[Instance], list[str]]:
    """Keep the top ``expected_count`` instances with score >= ``min_score``, left to right.

    Returns ``(kept, flags)``: ``kept`` ordered by mask centroid x (then y, then score), so the
    names ``<part>_0, <part>_1, ...`` are deterministic; ``flags`` is ``["count_mismatch:<part>"]``
    when the number passing differs from ``expected_count``, else ``[]``. With
    ``expected_count = 0`` nothing is kept.
    """
    passing = [i for i in instances if i.score >= min_score]
    ranked = sorted(passing, key=lambda i: -i.score)  # stable: equal scores keep the input order
    kept = sorted(ranked[:expected_count], key=lambda i: (*_centroid(i), -i.score))
    flags = [] if len(passing) == expected_count else [f"count_mismatch:{part}"]
    return kept, flags


def merge_instances(
    instances: Sequence[Instance], min_score: float, *, part: str
) -> tuple[np.ndarray | None, float, list[str]]:
    """Union of every instance with score >= ``min_score`` (the robot comes in 1-5 pieces).

    Returns ``(mask, score, flags)``: the union, the highest piece score, ``[]``; or ``(None, 0.0,
    ["empty:<part>"])`` when no piece passes.
    """
    passing = [i for i in instances if i.score >= min_score]
    if not passing:
        return None, 0.0, [f"empty:{part}"]
    mask = np.logical_or.reduce([i.mask for i in passing])
    return mask, max(i.score for i in passing), []


def to_maskset(
    image_id: str,
    instances_by_prompt: Mapping[str, Sequence[Instance]],
    parts: Mapping[str, Mapping],
) -> MaskSet:
    """The ``MaskSet`` of one image from its instances and its task and camera's ``parts`` rules.

    Instance parts are named ``<part>`` when ``expected`` is 1, else ``<part>_0, <part>_1, ...``;
    union parts are named ``<part>``. Flags are collected from every part.
    """
    _, _, camera_key, _ = parse_image_id(image_id)
    masks: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    flags: list[str] = []
    for part, rule in parts.items():
        found = list(instances_by_prompt.get(rule["prompt"], []))
        if rule["mode"] == "union":
            mask, score, f = merge_instances(found, rule["min_score"], part=part)
            if mask is not None:
                masks[part], scores[part] = mask, score
        else:
            kept, f = select_instances(found, rule["expected"], rule["min_score"], part=part)
            for k, inst in enumerate(kept):
                name = part if rule["expected"] == 1 else f"{part}_{k}"
                masks[name], scores[name] = inst.mask, inst.score
        flags.extend(f)
    h, w = DATASET_IMAGE_SIZE
    return MaskSet(image_id, physical_camera(camera_key), h, w, masks, scores, "sam3", tuple(flags))


# --- coverage (R1, S5) ----------------------------------------------------------------------------


def part_is_right(maskset: MaskSet, part: str) -> bool:
    """No ``count_mismatch:<part>`` or ``empty:<part>`` flag: the part matched its rule."""
    return f"count_mismatch:{part}" not in maskset.flags and f"empty:{part}" not in maskset.flags


def coverage_table(masksets: Sequence[MaskSet], config: Mapping) -> list[dict]:
    """Rows ``{task, camera, part, mode, expected, min_score, n_frames, n_right}``, one per task,
    camera and part of the config that has frames in ``masksets``. Refuses dev frames
    (``ValueError``): they are excluded from every reported number."""
    dev = [s.image_id for s in masksets if is_dev_frame(s.image_id, config)]
    if dev:
        raise ValueError(f"dev frames are excluded from every reported number: {dev[:3]}")
    groups: dict[tuple[str, str], list[MaskSet]] = {}
    for s in masksets:
        task, _, camera, _ = parse_image_id(s.image_id)
        groups.setdefault((task, camera), []).append(s)
    rows = []
    for task, cameras in config["tasks"].items():
        for camera, parts in cameras.items():
            sets = groups.get((task, camera), [])
            if not sets:
                continue
            for part, rule in parts.items():
                rows.append(
                    {
                        "task": task,
                        "camera": camera,
                        "part": part,
                        "mode": rule["mode"],
                        "expected": rule["expected"],
                        "min_score": rule["min_score"],
                        "n_frames": len(sets),
                        "n_right": sum(part_is_right(s, part) for s in sets),
                    }
                )
    return rows


# --- S1: the environment --------------------------------------------------------------------------


def sam3_environment(
    *,
    env_python: Path = SAM3_PYTHON,
    runner: Path = RUNNER_PATH,
    hf_home: Path = HF_HOME,
    offline: bool = True,
) -> dict:
    """The runner's ``--check-env`` report (versions, CUDA, the SAM 3 commit, the weights' path)."""
    _check_executables(env_python, runner)
    proc = subprocess.run(
        [str(env_python), str(runner), "--check-env"],
        env=_subprocess_env(hf_home, offline),
        capture_output=True,
        text=True,
        check=False,
    )
    _raise_for_exit(proc)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise Sam3OutputError(f"the environment report is not JSON: {exc}") from exc


def check_environment_report(
    report: Mapping,
    *,
    checkpoint_sha256: str,
    home: Path | None = None,
    data_root: Path = DATA_ROOT,
) -> list[str]:
    """S1's failures in a ``sam3_environment`` report (empty: pass).

    ``import sam3`` and CUDA work; the SAM 3 commit is known; ``HF_HOME`` and the checkpoint's
    real path lie under ``data_root`` and not under ``home`` (the 2 GB home quota); the
    checkpoint's blob name equals ``checkpoint_sha256``.
    """
    home = Path.home() if home is None else Path(home)
    failures = []
    if not report.get("sam3_import"):
        failures.append(f"import sam3 failed: {report.get('sam3_error')}")
    if not report.get("cuda_available"):
        failures.append("CUDA is not available")
    if not report.get("sam3_commit"):
        failures.append("the SAM 3 commit is unknown")
    for key in ("hf_home", "checkpoint_path"):
        value = report.get(key)
        if not value:
            failures.append(f"{key} is not set (checkpoint: {report.get('checkpoint_error')})")
            continue
        path = Path(value)
        if path.is_relative_to(home):
            failures.append(f"{key} {path} is under the home folder {home}")
        elif not path.is_relative_to(data_root):
            failures.append(f"{key} {path} is not under {data_root}")
    ckpt = report.get("checkpoint_path")
    if ckpt and Path(ckpt).name != checkpoint_sha256:
        failures.append(
            f"checkpoint blob {Path(ckpt).name} is not the frozen sha256 {checkpoint_sha256}"
        )
    return failures
