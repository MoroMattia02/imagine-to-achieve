"""SAM 3 runner: text-prompted masks of images (WP 4.3, ``docs/thesis/wp43_sam3_spec.md`` §2).

Runs only in the SAM 3 environment ``/data/moro/envs/sam3`` (Python 3.12, torch 2.10.0+cu128, SAM 3
from the clone in ``external/sam3``), never in the repo's main environment (Python 3.11). It imports
nothing from the repo, so the two environments stay independent; torch and SAM 3 are imported only
inside the functions that need them, so the tests' stand-in runner can reuse the reader and writer
below with numpy alone. The main environment calls it through ``twin.sam3_masks.run_sam3``.

Job (JSON)::

    {"schema_version": 1, "score_floor": 0.05, "checkpoint_sha256": "<64 hex>" or null,
     "images": [{"id": "laptop/ep004/d405_0_rgb/f0", "path": "/abs/frame.png",
                 "prompts": ["robot arm", "laptop"]}, ...]}

Output, in ``--out``:

- per image, ``<id with "/" -> "__">.npz``: ``masks`` bool[N, H, W], ``scores`` float32[N],
  ``boxes`` float32[N, 4] (x0, y0, x1, y1 in pixels), ``prompt_index`` int32[N]. N counts every
  instance of every prompt whose score is above ``score_floor`` (SAM 3's processor keeps
  ``score > floor``); selecting among them is the adapter's job.
- ``result.json``: ``{"schema_version", "run", "images"}``; ``run`` holds the environment, the
  precision, the model load time, the total time and the peak GPU memory; each image entry holds
  ``id, file, height, width, prompts, n_instances`` (per prompt) and ``time_s`` (from opening the
  image to the last prompt's masks on the CPU).

Precision: TF32 matmuls and bf16 autocast for everything, as in SAM 3's official example (float32
alone fails with a dtype mismatch, WP 4.3 Step 0a). Batch size 1. The checkpoint is resolved from
the Hugging Face cache under ``HF_HOME``; with ``HF_HUB_OFFLINE=1`` (the adapter's default) nothing
is downloaded. When the job names a sha256, the cached blob's name (Hugging Face names LFS blobs by
their sha256) must equal it.

Usage (SAM 3 environment)::

    python scripts/sam3_runner.py --job job.json --out DIR
    python scripts/sam3_runner.py --check-env [--out DIR]   # S1: versions, CUDA, commit, weights

Exit codes: 0 done; 1 any other error; 2 bad arguments or job; 3 CUDA not available; 4 an image
is missing.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
EXIT_OK, EXIT_ERROR, EXIT_BAD_JOB, EXIT_NO_CUDA, EXIT_MISSING_IMAGE = 0, 1, 2, 3, 4
HF_REPO, HF_CHECKPOINT = "facebook/sam3", "sam3.pt"
PRECISION = "bf16 autocast, TF32 matmuls (SAM 3's official example)"


class JobError(ValueError):
    """The job file is malformed."""


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--job", type=Path, help="job JSON (see the module docstring)")
    p.add_argument("--out", type=Path, help="output folder")
    p.add_argument("--check-env", action="store_true", help="print the environment report (S1)")
    args = p.parse_args(argv)
    if not args.check_env and (args.job is None or args.out is None):
        p.error("--job and --out are required unless --check-env")
    return args


def read_job(path: Path) -> dict:
    """Read and validate a job file; raises ``JobError``."""
    try:
        job = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise JobError(f"cannot read job {path}: {exc}") from exc
    if job.get("schema_version") != SCHEMA_VERSION:
        raise JobError(f"job schema_version must be {SCHEMA_VERSION}")
    floor = job.get("score_floor")
    if not isinstance(floor, (int, float)) or not 0 <= floor < 1:
        raise JobError(f"score_floor must be in [0, 1), got {floor!r}")
    sha = job.get("checkpoint_sha256")
    if sha is not None and (not isinstance(sha, str) or len(sha) != 64):
        raise JobError("checkpoint_sha256 must be null or 64 hex characters")
    images = job.get("images")
    if not isinstance(images, list) or not images:
        raise JobError("images must be a non-empty list")
    ids = set()
    for image in images:
        if not isinstance(image, dict) or set(image) != {"id", "path", "prompts"}:
            raise JobError(f"each image needs exactly id, path, prompts: {image!r}")
        if image["id"] in ids:
            raise JobError(f"duplicate image id {image['id']!r}")
        ids.add(image["id"])
        prompts = image["prompts"]
        if (
            not isinstance(prompts, list)
            or not prompts
            or not all(isinstance(q, str) and q for q in prompts)
        ):
            raise JobError(f"{image['id']}: prompts must be a non-empty list of strings")
        if len(set(prompts)) != len(prompts):
            raise JobError(f"{image['id']}: duplicate prompt")
    return job


def image_key(image_id: str) -> str:
    """File stem of an image's output: the id with ``/`` replaced by ``__``."""
    return image_id.replace("/", "__")


def write_image_result(
    out: Path,
    image_id: str,
    prompts: list[str],
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    height: int,
    width: int,
    time_s: float,
) -> dict:
    """Write one image's instances (``results[k] = (masks [n,H,W], scores [n], boxes [n,4])`` for
    ``prompts[k]``) to ``<key>.npz``; return its entry for ``result.json``."""
    if len(results) != len(prompts):
        raise ValueError("one result per prompt")
    masks, scores, boxes, index = [], [], [], []
    for k, (m, s, b) in enumerate(results):
        m = np.asarray(m, dtype=bool).reshape(-1, height, width)
        masks.append(m)
        scores.append(np.asarray(s, dtype=np.float32).reshape(-1))
        boxes.append(np.asarray(b, dtype=np.float32).reshape(-1, 4))
        index.append(np.full(m.shape[0], k, dtype=np.int32))
        if not (len(masks[-1]) == len(scores[-1]) == len(boxes[-1])):
            raise ValueError(f"{image_id}, {prompts[k]!r}: masks, scores and boxes differ in count")
    name = f"{image_key(image_id)}.npz"
    np.savez_compressed(
        Path(out) / name,
        masks=np.concatenate(masks),
        scores=np.concatenate(scores),
        boxes=np.concatenate(boxes),
        prompt_index=np.concatenate(index),
    )
    return {
        "id": image_id,
        "file": name,
        "height": int(height),
        "width": int(width),
        "prompts": list(prompts),
        "n_instances": [int(len(m)) for m in masks],
        "time_s": float(time_s),
    }


def write_result(out: Path, entries: list[dict], run: dict) -> Path:
    """Write ``result.json`` (atomically: a temporary file, then a rename)."""
    path = Path(out) / "result.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "run": run, "images": entries}, indent=1)
    )
    os.replace(tmp, path)
    return path


def _git_commit(folder: Path) -> tuple[str | None, bool | None]:
    try:
        head = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def resolve_checkpoint() -> str:
    """The cached checkpoint's real path (the blob), via ``huggingface_hub`` and ``HF_HOME``."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=HF_REPO, filename="config.json")
    return os.path.realpath(hf_hub_download(repo_id=HF_REPO, filename=HF_CHECKPOINT))


def environment_report() -> dict:
    """S1: Python, torch, torchvision and SAM 3 versions, CUDA, the clone's commit, the weights."""
    report: dict = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
    }
    try:
        import torch
        import torchvision

        report.update(
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            cuda_available=bool(torch.cuda.is_available()),
            cuda_version=torch.version.cuda,
            device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )
    except ImportError as exc:
        report.update(torch=None, cuda_available=False, torch_error=str(exc))
    try:
        import sam3

        package = Path(sam3.__file__).resolve().parent
        commit, dirty = _git_commit(package.parent)
        report.update(
            sam3_import=True, sam3_path=str(package), sam3_commit=commit, sam3_dirty=dirty
        )
    except ImportError as exc:
        report.update(sam3_import=False, sam3_commit=None, sam3_error=str(exc))
    try:
        report["checkpoint_path"] = resolve_checkpoint()
    except Exception as exc:  # noqa: BLE001 - reported, judged by the adapter
        report.update(checkpoint_path=None, checkpoint_error=f"{type(exc).__name__}: {exc}")
    return report


def run_job(job: dict, out: Path) -> int:
    """Masks of every image and prompt of ``job`` into ``out``; returns an exit code."""
    missing = [i["path"] for i in job["images"] if not Path(i["path"]).is_file()]
    if missing:
        print(f"missing image(s): {missing[:5]} ({len(missing)} in all)", file=sys.stderr)
        return EXIT_MISSING_IMAGE
    import torch

    if not torch.cuda.is_available():
        print("CUDA is not available: SAM 3 needs a CUDA GPU", file=sys.stderr)
        return EXIT_NO_CUDA
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    t_start = time.perf_counter()
    env = environment_report()
    ckpt = env.get("checkpoint_path")
    if ckpt is None:
        print(f"checkpoint not found: {env.get('checkpoint_error')}", file=sys.stderr)
        return EXIT_ERROR
    want = job.get("checkpoint_sha256")
    if want is not None and Path(ckpt).name != want:
        print(
            f"checkpoint blob {Path(ckpt).name} is not the expected sha256 {want}", file=sys.stderr
        )
        return EXIT_ERROR
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    entries = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t0 = time.perf_counter()
        model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
        processor = Sam3Processor(model, confidence_threshold=float(job["score_floor"]))
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        for n, image in enumerate(job["images"]):
            t0 = time.perf_counter()
            pil = Image.open(image["path"]).convert("RGB")
            width, height = pil.size
            state = processor.set_image(pil)
            results = []
            for prompt in image["prompts"]:
                processor.reset_all_prompts(state)
                state = processor.set_text_prompt(prompt=prompt, state=state)
                results.append(
                    (
                        state["masks"].squeeze(1).cpu().numpy().astype(bool),
                        state["scores"].float().cpu().numpy(),
                        state["boxes"].float().cpu().numpy(),
                    )
                )
            dt = time.perf_counter() - t0
            entries.append(
                write_image_result(out, image["id"], image["prompts"], results, height, width, dt)
            )
            if (n + 1) % 50 == 0 or n + 1 == len(job["images"]):
                print(f"{n + 1}/{len(job['images'])} images", file=sys.stderr, flush=True)
    run = {
        "environment": env,
        "precision": PRECISION,
        "batch_size": 1,
        "score_floor": job["score_floor"],
        "load_time_s": load_s,
        "total_time_s": time.perf_counter() - t_start,
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    write_result(out, entries, run)
    return EXIT_OK


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.check_env:
        report = environment_report()
        text = json.dumps(report, indent=1)
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "env.json").write_text(text)
        print(text)
        return EXIT_OK
    try:
        job = read_job(args.job)
    except JobError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_BAD_JOB
    return run_job(job, args.out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
