"""WP 4.3, S2: the shared mask format ``twin.masks.MaskSet`` (wp43_sam3_spec.md §1).

Acceptance S2 (spec §5): save -> load is bit-exact; masks are ``bool[480, 640]``; a transposed mask
is rejected; a rendered and a SAM 3 ``MaskSet`` of the same part compare without conversion.
Deliberate breaks this file must catch: a transposed mask accepted; a round trip that drops a part.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from twin.cameras import DATASET_IMAGE_SIZE
from twin.masks import (
    MaskFormatError,
    MaskSet,
    load_masksets,
    mask_iou,
    part_ious,
    save_masksets,
)

H, W = DATASET_IMAGE_SIZE


def _rect(r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def _random_mask(rng: np.random.Generator, p: float = 0.3) -> np.ndarray:
    return rng.random((H, W)) < p


def _sam3_set(image_id: str = "laptop/ep000/d405_1_rgb/f0", seed: int = 0) -> MaskSet:
    rng = np.random.default_rng(seed)
    return MaskSet(
        image_id=image_id,
        camera="d405_1_rgb",
        height=H,
        width=W,
        masks={"robot": _random_mask(rng), "laptop": _random_mask(rng), "lid": _random_mask(rng)},
        scores={"robot": 0.707, "laptop": 0.977, "lid": 0.95703125},
        source="sam3",
        flags=("count_mismatch:cup",),
    )


# --- validation -----------------------------------------------------------------------------------


def test_masks_are_bool_at_native_resolution():
    ms = _sam3_set()
    assert (ms.height, ms.width) == (480, 640)
    for m in ms.masks.values():
        assert m.dtype == np.bool_ and m.shape == (480, 640)


def test_transposed_mask_is_rejected():
    with pytest.raises(MaskFormatError, match="shape"):
        MaskSet(
            image_id="laptop/ep000/d405_0_rgb/f0",
            camera="d405_0_rgb",
            height=H,
            width=W,
            masks={"lid": _rect(10, 10, 50, 50).T},
            scores={"lid": 0.9},
            source="sam3",
        )


@pytest.mark.parametrize(
    "change, match",
    [
        ({"masks": {"lid": _rect(0, 0, 5, 5).astype(np.uint8)}}, "bool"),
        ({"height": 240, "width": 320, "masks": {"lid": np.zeros((240, 320), bool)}}, "native"),
        ({"scores": {"other": 0.9}}, "scores"),
        ({"scores": {"lid": 1.5}}, "score"),
        ({"scores": {"lid": float("nan")}}, "score"),
        ({"source": "sam2"}, "source"),
        ({"camera": "main"}, "camera"),
        ({"masks": {"": _rect(0, 0, 5, 5)}, "scores": {"": 0.9}}, "part name"),
        ({"masks": {"a/b": _rect(0, 0, 5, 5)}, "scores": {"a/b": 0.9}}, "part name"),
        ({"flags": ("ok", 3)}, "flags"),
    ],
)
def test_malformed_masksets_are_rejected(change, match):
    kwargs = dict(
        image_id="laptop/ep000/d405_0_rgb/f0",
        camera="d405_0_rgb",
        height=H,
        width=W,
        masks={"lid": _rect(10, 10, 50, 50)},
        scores={"lid": 0.9},
        source="sam3",
    )
    kwargs.update(change)
    with pytest.raises(MaskFormatError, match=match):
        MaskSet(**kwargs)


def test_rendered_masks_have_score_one():
    MaskSet("render/x", "d405_0_rgb", H, W, {"lid": _rect(0, 0, 5, 5)}, {"lid": 1.0}, "render")
    with pytest.raises(MaskFormatError, match="render"):
        MaskSet("render/x", "d405_0_rgb", H, W, {"lid": _rect(0, 0, 5, 5)}, {"lid": 0.9}, "render")


# --- round trip -----------------------------------------------------------------------------------


def _assert_same(a: MaskSet, b: MaskSet) -> None:
    assert (a.image_id, a.camera, a.height, a.width, a.source) == (
        b.image_id,
        b.camera,
        b.height,
        b.width,
        b.source,
    )
    assert tuple(a.flags) == tuple(b.flags)
    assert list(a.masks) == list(b.masks), "parts (and their order) must survive the round trip"
    for part in a.masks:
        assert b.masks[part].dtype == np.bool_
        assert np.array_equal(a.masks[part], b.masks[part]), part
        assert a.scores[part] == b.scores[part], part  # exact, not approximate


def test_round_trip_is_bit_exact(tmp_path):
    sets = [
        _sam3_set("laptop/ep000/d405_1_rgb/f0", seed=0),
        _sam3_set("laptop/ep001/d405_1_rgb/f0", seed=1),
        MaskSet("duck/ep007/d405_rgb/f0", "d405_0_rgb", H, W, {}, {}, "sam3", ("empty:robot",)),
    ]
    save_masksets(sets, tmp_path)
    loaded = load_masksets(tmp_path)
    assert list(loaded) == [s.image_id for s in sets]
    for s in sets:
        _assert_same(s, loaded[s.image_id])
    # one compressed .npz per image plus a JSON index
    assert len(list(tmp_path.glob("*.npz"))) == len(sets)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["image_id"] for e in index["images"]] == [s.image_id for s in sets]


def test_round_trip_keeps_every_part_of_a_many_part_set(tmp_path):
    rng = np.random.default_rng(3)
    parts = ["robot"] + [f"cup_{i}" for i in range(5)]
    ms = MaskSet(
        "cups/ep010/d405_1_rgb/f0",
        "d405_1_rgb",
        H,
        W,
        {p: _random_mask(rng, 0.05) for p in parts},
        {p: float(np.float32(rng.random())) for p in parts},
        "sam3",
    )
    save_masksets([ms], tmp_path)
    _assert_same(ms, load_masksets(tmp_path)[ms.image_id])


def test_load_rejects_an_npz_that_lost_a_part(tmp_path):
    ms = _sam3_set()
    save_masksets([ms], tmp_path)
    npz = next(tmp_path.glob("*.npz"))
    with np.load(npz) as z:
        kept = {k: z[k] for k in z.files if k != "lid"}
    np.savez_compressed(npz, **kept)
    with pytest.raises(MaskFormatError, match="lid"):
        load_masksets(tmp_path)


def test_save_refuses_duplicate_ids_and_an_existing_index(tmp_path):
    ms = _sam3_set()
    with pytest.raises(MaskFormatError, match="duplicate"):
        save_masksets([ms, ms], tmp_path)
    save_masksets([ms], tmp_path)
    with pytest.raises(FileExistsError):
        save_masksets([ms], tmp_path)
    save_masksets([ms], tmp_path, overwrite=True)


# --- comparison without conversion ----------------------------------------------------------------


def test_iou_values():
    a, b = _rect(0, 0, 10, 10), _rect(0, 5, 10, 15)
    assert mask_iou(a, a) == 1.0
    assert mask_iou(a, b) == pytest.approx(50 / 150)
    assert mask_iou(a, np.zeros_like(a)) == 0.0
    assert mask_iou(np.zeros_like(a), np.zeros_like(a)) == 1.0  # both empty: no difference
    with pytest.raises(MaskFormatError, match="shape"):
        mask_iou(a, a.T)


def test_rendered_and_sam3_sets_compare_part_by_part_without_conversion():
    lid_seen, lid_rendered = _rect(100, 200, 300, 500), _rect(110, 200, 300, 500)
    sam3 = MaskSet(
        "laptop/ep004/d405_1_rgb/f0",
        "d405_1_rgb",
        H,
        W,
        {"lid": lid_seen, "laptop": _rect(100, 200, 330, 500), "robot": _rect(0, 0, 40, 40)},
        {"lid": 0.957, "laptop": 0.98, "robot": 0.7},
        "sam3",
    )
    render = MaskSet(
        "render/ep004/d405_1_rgb",
        "d405_1_rgb",
        H,
        W,
        {"lid": lid_rendered, "base": _rect(300, 200, 330, 500)},
        {"lid": 1.0, "base": 1.0},
        "render",
    )
    ious = part_ious(sam3, render)
    assert set(ious) == {"lid"}  # only the parts present in both
    assert ious["lid"] == pytest.approx(mask_iou(lid_seen, lid_rendered))
    other_camera = MaskSet("r", "d405_0_rgb", H, W, {"lid": lid_rendered}, {"lid": 1.0}, "render")
    with pytest.raises(MaskFormatError, match="camera"):
        part_ious(sam3, other_camera)
