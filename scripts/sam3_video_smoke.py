"""WP 4.3 video smoke test (report only, R4): SAM 3's video predictor on one episode's frames.

Runs only in the SAM 3 environment (``/data/moro/envs/sam3``), like ``scripts/sam3_runner.py``; it
imports nothing from the repo. Spec §4 and the 8 Dec decision: the frozen side-camera lid prompt
"laptop lid" on episode 4's ``d405_1``, the whole episode, text prompt on frame 0, propagated
forward. It previews WP 3.3 (the lid's mask in every frame for the lid angle). Settings are SAM 3's
video example as is (one GPU, frames kept on the GPU); an out-of-memory error is reported, not
tuned away.

Input: a folder of ``<k>.png`` frames (``scripts/sam3_masks_run.py video-frames`` writes it).
Output, in ``--out`` (gitignored; the side camera shows a person in episode 4, so nothing of it
leaves the local folder): ``masks.npz`` (``masks`` bool[T, H, W], the union of the objects of each
frame; ``n_objects`` [T]; ``best_prob`` [T]), ``report.json`` (times, peak GPU memory, per-frame
mask area) and ``strip.png`` (an overlay every ``--every`` frames, quarter size, ten per row).

Usage (SAM 3 environment)::

    python scripts/sam3_video_smoke.py --frames DIR --prompt "laptop lid" --out DIR [--every 10]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def _np(x) -> np.ndarray:
    return np.asarray(x.cpu()) if hasattr(x, "cpu") else np.asarray(x)


def _strip(frames_dir: Path, masks: np.ndarray, every: int) -> np.ndarray:
    from PIL import Image

    tiles = []
    for k in range(0, len(masks), every):
        img = np.asarray(Image.open(frames_dir / f"{k}.png").convert("RGB"), dtype=float) / 255
        m = masks[k]
        img[m] = 0.55 * img[m] + 0.45 * np.array([1.0, 0.85, 0.1])
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        img[edge] = (1.0, 0.85, 0.1)
        tiles.append(img[::4, ::4])
    h, w = tiles[0].shape[:2]
    cols = 10
    rows = -(-len(tiles) // cols)
    sheet = np.ones((rows * h, cols * w, 3))
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = t
    return (np.clip(sheet, 0, 1) * 255).astype(np.uint8)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--every", type=int, default=10)
    args = p.parse_args(argv)
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from sam3.model_builder import build_sam3_video_predictor

    if not torch.cuda.is_available():
        print("CUDA is not available", file=sys.stderr)
        return 3
    n_frames = len(list(args.frames.glob("*.png")))
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"prompt": args.prompt, "frames": n_frames, "hf_home": os.environ.get("HF_HOME")}
    t0 = time.perf_counter()
    hf_hub_download(repo_id="facebook/sam3", filename="config.json")
    ckpt = os.path.realpath(hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt"))
    report["checkpoint"] = ckpt
    try:
        predictor = build_sam3_video_predictor(checkpoint_path=ckpt, gpus_to_use=[0])
        report["load_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        session = predictor.handle_request({"type": "start_session", "resource_path": str(args.frames)})
        sid = session["session_id"]
        report["start_session_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        predictor.handle_request(
            {"type": "add_prompt", "session_id": sid, "frame_index": 0, "text": args.prompt}
        )
        report["add_prompt_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        outputs = {}
        for response in predictor.handle_stream_request(
            {"type": "propagate_in_video", "session_id": sid, "propagation_direction": "forward"}
        ):
            outputs[response["frame_index"]] = response["outputs"]
        report["propagate_s"] = time.perf_counter() - t1
    except torch.cuda.OutOfMemoryError as exc:
        report.update(error=f"out of memory: {exc}")
        report["peak_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        (args.out / "report.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return 1
    report["peak_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    report["peak_memory_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    report["total_s"] = time.perf_counter() - t0
    h, w = np.asarray(Image.open(args.frames / "0.png")).shape[:2]
    masks = np.zeros((n_frames, h, w), dtype=bool)
    n_objects = np.zeros(n_frames, dtype=np.int32)
    best_prob = np.zeros(n_frames, dtype=np.float32)
    for k, out in outputs.items():
        m = _np(out["out_binary_masks"]).astype(bool)
        if m.size:
            masks[k] = m.any(axis=0)
        n_objects[k] = len(_np(out["out_obj_ids"]))
        probs = _np(out["out_probs"])
        best_prob[k] = probs.max() if probs.size else 0.0
    np.savez_compressed(args.out / "masks.npz", masks=masks, n_objects=n_objects, best_prob=best_prob)
    area = masks.reshape(n_frames, -1).sum(axis=1)
    report.update(
        frames_with_output=len(outputs),
        frames_with_mask=int((area > 0).sum()),
        objects_per_frame={str(k): int(v) for k, v in zip(*np.unique(n_objects, return_counts=True), strict=True)},
        area_every=[int(a) for a in area[:: args.every]],
        best_prob_every=[round(float(b), 3) for b in best_prob[:: args.every]],
    )
    Image.fromarray(_strip(args.frames, masks, args.every)).save(args.out / "strip.png")
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    predictor.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
