"""Stand-in for ``scripts/sam3_runner.py`` in the main test suite (WP 4.3, S3): no torch, no SAM 3.

It reads the same job file and writes the same output files through the real runner's own reader
and writer functions (imported by file path), so the adapter is tested against the real format.
Instances come from the JSON file named by ``FAKE_SAM3_INSTANCES``:
``{prompt: [[score, r0, c0, r1, c1], ...]}``, one filled rectangle per instance in every image.
Images are only checked for existence (480x640 is assumed; no image library is needed).

``FAKE_SAM3_MODE`` selects a behaviour: ``ok`` (default); ``nocuda`` (the runner's no-CUDA exit);
``exit1_after_output`` (valid output, then exit code 1); ``missing_npz``; ``bad_shape`` (a
transposed mask array); ``bad_json`` (an unreadable ``result.json``); ``wrong_ids`` (one image
missing from the result). Every call records its arguments and environment in ``call.json``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("sam3_runner", ROOT / "scripts" / "sam3_runner.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

H, W = 480, 640


def _instances(spec: dict, prompt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = spec.get(prompt, [])
    masks = np.zeros((len(rows), H, W), dtype=bool)
    scores = np.zeros(len(rows), dtype=np.float32)
    boxes = np.zeros((len(rows), 4), dtype=np.float32)
    for i, (score, r0, c0, r1, c1) in enumerate(rows):
        masks[i, r0:r1, c0:c1] = True
        scores[i] = score
        boxes[i] = (c0, r0, c1, r1)
    return masks, scores, boxes


def main(argv: list[str]) -> int:
    args = runner.parse_args(argv)
    mode = os.environ.get("FAKE_SAM3_MODE", "ok")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    call = {
        "argv": [sys.argv[0], *argv],
        "HF_HOME": os.environ.get("HF_HOME"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
    }
    (out / "call.json").write_text(json.dumps(call))
    if mode == "nocuda":
        print("CUDA is not available", file=sys.stderr)
        return runner.EXIT_NO_CUDA
    job = runner.read_job(args.job)
    spec = json.loads(Path(os.environ["FAKE_SAM3_INSTANCES"]).read_text())
    entries = []
    for image in job["images"]:
        if not Path(image["path"]).is_file():
            print(f"missing image {image['path']}", file=sys.stderr)
            return runner.EXIT_MISSING_IMAGE
        results = [_instances(spec, p) for p in image["prompts"]]
        entries.append(
            runner.write_image_result(out, image["id"], image["prompts"], results, H, W, 0.01)
        )
    if mode == "wrong_ids":
        entries = entries[1:]
    runner.write_result(out, entries, {"fake": True, "peak_memory_reserved_bytes": 0})
    first = out / entries[0]["file"] if entries else None
    if mode == "missing_npz" and first is not None:
        first.unlink()
    if mode == "bad_shape" and first is not None:
        with np.load(first) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["masks"] = np.ascontiguousarray(arrays["masks"].transpose(0, 2, 1))
        np.savez_compressed(first, **arrays)
    if mode == "bad_json":
        (out / "result.json").write_text("{not json")
    if mode == "exit1_after_output":
        print("something failed after writing", file=sys.stderr)
        return 1
    return runner.EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
