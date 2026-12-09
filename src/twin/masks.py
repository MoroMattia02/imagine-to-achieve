"""The shared mask format of SAM 3 and the twin's renderer (WP 4.3, ``wp43_sam3_spec.md`` §1).

Proposal Step 2: the initialiser fits the scene to masks of the first frame in three views. SAM 3
gives masks of the real frames (``twin.sam3_masks``); the renderer will give masks of the twin
(``TwinRenderer.render_masks``, WP 3.1). Both return a ``MaskSet``, so WP 3.2 compares them part
by part (``part_ious``) without any conversion.

- One ``MaskSet`` per image and camera: named parts (``robot``, ``laptop``, ``lid``, ``duck_0``,
  ...), each a boolean mask at the camera's native resolution, 480x640 (``DATASET_IMAGE_SIZE``).
  Down-sampling belongs to the fit (WP 3.2), not to the format.
- ``scores``: SAM 3's score per part; 1.0 for rendered masks.
- ``flags``: what went wrong in the selection, e.g. ``count_mismatch:cup`` or ``empty:robot``.
  A part that was not found is absent from ``masks``; the flags say why.
- On disk: one compressed ``.npz`` per image (one boolean array per part) plus ``index.json``
  holding everything else. The round trip is bit-exact; ``load_masksets`` refuses an ``.npz``
  whose parts differ from the index.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from twin.cameras import DATASET_IMAGE_SIZE, PHYSICAL_CAMERAS

MASK_SOURCES = ("sam3", "render")
INDEX_FILE = "index.json"
SCHEMA_VERSION = 1
_PART_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")  # usable as an .npz key and a file-name part


class MaskFormatError(ValueError):
    """A mask, a ``MaskSet`` or a mask folder does not follow the format."""


@dataclass(frozen=True)
class MaskSet:
    """Masks of the named parts in one image of one camera (spec §1).

    ``image_id``: e.g. ``"laptop/ep004/d405_0_rgb/f0"`` (task, episode, dataset camera key,
    frame); ``camera``: the physical camera name (``twin.cameras.PHYSICAL_CAMERAS``);
    ``height, width``: native, 480 and 640; ``masks``: part name -> ``bool[height, width]``;
    ``scores``: part name -> score in [0, 1] (1.0 for ``source="render"``); ``source``:
    ``"sam3"`` or ``"render"``; ``flags``: strings such as ``"count_mismatch:cup"``.
    The constructor validates everything and raises ``MaskFormatError`` (a transposed mask, for
    example, has the wrong shape).
    """

    image_id: str
    camera: str
    height: int
    width: int
    masks: dict[str, np.ndarray]
    scores: dict[str, float]
    source: str
    flags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.image_id, str) or not self.image_id:
            raise MaskFormatError("image_id must be a non-empty string")
        if self.camera not in PHYSICAL_CAMERAS:
            raise MaskFormatError(f"camera {self.camera!r} is not one of {PHYSICAL_CAMERAS}")
        if (self.height, self.width) != DATASET_IMAGE_SIZE:
            raise MaskFormatError(
                f"masks are stored at the native resolution {DATASET_IMAGE_SIZE}, "
                f"got ({self.height}, {self.width})"
            )
        if self.source not in MASK_SOURCES:
            raise MaskFormatError(f"source {self.source!r} is not one of {MASK_SOURCES}")
        flags = tuple(self.flags)
        if not all(isinstance(f, str) and f for f in flags):
            raise MaskFormatError(f"flags must be non-empty strings, got {flags!r}")
        object.__setattr__(self, "flags", flags)
        for part, mask in self.masks.items():
            if not isinstance(part, str) or not _PART_NAME.match(part):
                raise MaskFormatError(f"part name {part!r} must match {_PART_NAME.pattern}")
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
                raise MaskFormatError(f"mask {part!r} must be a bool array")
            if mask.shape != (self.height, self.width):
                raise MaskFormatError(
                    f"mask {part!r} has shape {mask.shape}, expected {(self.height, self.width)}"
                )
        if set(self.scores) != set(self.masks):
            raise MaskFormatError(
                f"scores {sorted(self.scores)} must name the same parts as masks "
                f"{sorted(self.masks)}"
            )
        scores = {}
        for part, score in self.scores.items():
            ok = isinstance(score, (int, float, np.floating)) and not isinstance(score, bool)
            if not ok or not math.isfinite(score) or not 0 <= score <= 1:
                raise MaskFormatError(f"score of {part!r} must be in [0, 1], got {score!r}")
            if self.source == "render" and score != 1.0:
                raise MaskFormatError(f"rendered masks have score 1.0, {part!r} has {score}")
            scores[part] = float(score)
        object.__setattr__(self, "scores", scores)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks of equal shape; 1.0 when both are empty."""
    if a.shape != b.shape:
        raise MaskFormatError(f"masks differ in shape: {a.shape} vs {b.shape}")
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


def part_ious(a: MaskSet, b: MaskSet) -> dict[str, float]:
    """IoU per part present in both sets (same camera and size), e.g. SAM 3 against rendered."""
    if a.camera != b.camera or (a.height, a.width) != (b.height, b.width):
        raise MaskFormatError(
            f"cannot compare camera {a.camera} {a.height}x{a.width} "
            f"with {b.camera} {b.height}x{b.width}"
        )
    return {p: mask_iou(a.masks[p], b.masks[p]) for p in a.masks if p in b.masks}


def _file_name(image_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", image_id.replace("/", "__"))
    return f"{name}.npz"


def save_masksets(masksets: Iterable[MaskSet], folder: Path, *, overwrite: bool = False) -> Path:
    """Write one compressed ``.npz`` per set and ``index.json``; returns the index's path.

    Refuses duplicate ``image_id``s, and an existing index unless ``overwrite`` (the index then
    lists only these sets).
    """
    sets = list(masksets)
    ids = [s.image_id for s in sets]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise MaskFormatError(f"duplicate image_id {dup}")
    files = [_file_name(i) for i in ids]
    if len(set(files)) != len(files):
        raise MaskFormatError("two image_ids map to the same file name")
    folder = Path(folder)
    index_path = folder / INDEX_FILE
    if index_path.exists() and not overwrite:
        raise FileExistsError(f"{index_path} exists (pass overwrite=True)")
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for s, name in zip(sets, files, strict=True):
        np.savez_compressed(folder / name, **s.masks)
        entries.append(
            {
                "image_id": s.image_id,
                "file": name,
                "camera": s.camera,
                "height": s.height,
                "width": s.width,
                "source": s.source,
                "parts": list(s.masks),
                "scores": {p: float(s.scores[p]) for p in s.masks},
                "flags": list(s.flags),
            }
        )
    index = {"schema_version": SCHEMA_VERSION, "images": entries}
    index_path.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index_path


def load_masksets(folder: Path) -> dict[str, MaskSet]:
    """Read a folder written by ``save_masksets``: ``image_id`` -> ``MaskSet``, in index order."""
    folder = Path(folder)
    try:
        index = json.loads((folder / INDEX_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaskFormatError(f"cannot read {folder / INDEX_FILE}: {exc}") from exc
    if index.get("schema_version") != SCHEMA_VERSION:
        raise MaskFormatError(f"unknown schema_version {index.get('schema_version')!r}")
    out: dict[str, MaskSet] = {}
    for e in index["images"]:
        with np.load(folder / e["file"]) as z:
            stored = list(z.files)
            if sorted(stored) != sorted(e["parts"]):
                raise MaskFormatError(
                    f"{e['file']}: parts {sorted(stored)} differ from the index "
                    f"{sorted(e['parts'])}"
                )
            masks = {p: z[p] for p in e["parts"]}
        out[e["image_id"]] = MaskSet(
            image_id=e["image_id"],
            camera=e["camera"],
            height=e["height"],
            width=e["width"],
            masks=masks,
            scores={p: e["scores"][p] for p in e["parts"]},
            source=e["source"],
            flags=tuple(e["flags"]),
        )
    return out
