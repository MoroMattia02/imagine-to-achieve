"""WP 4.3, S3 and the dev-set rule: the SAM 3 adapter ``twin.sam3_masks`` (wp43_sam3_spec.md §2).

No GPU and no SAM 3: the adapter calls ``tests/fixtures/fake_sam3_runner.py``, a stand-in that
reads the same job and writes the same files through the real runner's reader and writer.

S3 (spec §5): the right subprocess call; instance selection by score and count; ``count_mismatch``
flagged; deterministic naming; each error case (runner missing, CUDA missing, exit code, missing
image, malformed output) raises a clear error. Also: the frozen prompt config is well formed; dev
frames never enter the job or a coverage number (the spec's dedicated test); the S1 path check on
an environment report (weights under the home folder fail).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from twin.masks import MaskSet
from twin.sam3_masks import (
    PROMPT_CONFIG_PATH,
    Instance,
    Sam3CudaUnavailable,
    Sam3OutputError,
    Sam3RunnerFailed,
    Sam3RunnerNotFound,
    call_sam3_runner,
    check_environment_report,
    coverage_table,
    first_frame_images,
    iter_sam3_output,
    load_prompt_config,
    merge_instances,
    parse_image_id,
    physical_camera,
    read_sam3_output,
    run_sam3,
    select_instances,
    to_maskset,
)

ROOT = Path(__file__).resolve().parents[1]
FAKE_RUNNER = ROOT / "tests" / "fixtures" / "fake_sam3_runner.py"
H, W = 480, 640


def _inst(score: float, c0: int, c1: int, r0: int = 100, r1: int = 200, prompt: str = "cup"):
    m = np.zeros((H, W), dtype=bool)
    m[r0:r1, c0:c1] = True
    return Instance(prompt=prompt, score=score, mask=m, box=(c0, r0, c1, r1))


def _centroid_x(inst: Instance) -> float:
    return float(np.nonzero(inst.mask)[1].mean())


# --- selection ------------------------------------------------------------------------------------


def test_selection_keeps_the_top_scores_above_the_threshold():
    insts = [
        _inst(0.55, 0, 10),
        _inst(0.95, 100, 110),
        _inst(0.40, 200, 210),
        _inst(0.80, 300, 310),
    ]
    kept, flags = select_instances(insts, expected_count=2, min_score=0.5, part="cup")
    assert sorted(i.score for i in kept) == [0.80, 0.95]  # not the lowest passing ones
    assert flags == ["count_mismatch:cup"]  # three passed, two expected


def test_selection_flags_too_few_and_accepts_the_exact_count():
    insts = [_inst(0.9, 0, 10), _inst(0.3, 100, 110)]
    kept, flags = select_instances(insts, expected_count=2, min_score=0.5, part="cup")
    assert [i.score for i in kept] == [0.9] and flags == ["count_mismatch:cup"]
    kept, flags = select_instances(insts, expected_count=2, min_score=0.3, part="cup")
    assert len(kept) == 2 and flags == []  # a score equal to the threshold passes


def test_expected_zero_keeps_nothing_and_flags_any_passing_instance():
    assert select_instances([_inst(0.2, 0, 10)], 0, 0.5, part="laptop") == ([], [])
    kept, flags = select_instances([_inst(0.91, 0, 10)], 0, 0.5, part="cup")
    assert kept == [] and flags == ["count_mismatch:cup"]


def test_kept_instances_are_ordered_left_to_right_whatever_the_input_order():
    # the score order (0.99, 0.95, 0.93, 0.91) is not the left-to-right order
    insts = [
        _inst(0.99, 400, 420),
        _inst(0.91, 10, 30),
        _inst(0.95, 200, 230),
        _inst(0.93, 300, 310),
    ]
    reference = None
    rng = np.random.default_rng(0)
    for _ in range(6):
        order = rng.permutation(len(insts))
        kept, flags = select_instances([insts[k] for k in order], 4, 0.5, part="cup")
        xs = [_centroid_x(i) for i in kept]
        assert xs == sorted(xs) and flags == []
        if reference is None:
            reference = [i.score for i in kept]
        assert [i.score for i in kept] == reference


def test_merge_is_the_union_of_the_pieces_above_the_threshold():
    pieces = [_inst(0.78, 0, 50, prompt="robot arm"), _inst(0.4, 300, 320, prompt="robot arm")]
    pieces.append(_inst(0.27, 500, 600, prompt="robot arm"))
    mask, score, flags = merge_instances(pieces, 0.3, part="robot")
    assert np.array_equal(mask, pieces[0].mask | pieces[1].mask)
    assert score == 0.78 and flags == []
    mask, score, flags = merge_instances(pieces[2:], 0.3, part="robot")
    assert mask is None and flags == ["empty:robot"]


# --- to_maskset with a small config ---------------------------------------------------------------

PARTS = {
    "robot": {"prompt": "robot arm", "mode": "union", "expected": 1, "min_score": 0.3},
    "laptop": {"prompt": "laptop", "mode": "instances", "expected": 1, "min_score": 0.6},
    "cup": {"prompt": "cup", "mode": "instances", "expected": 3, "min_score": 0.5},
    "duck": {"prompt": "toy duck", "mode": "instances", "expected": 0, "min_score": 0.65},
}


def test_to_maskset_names_parts_and_collects_flags():
    by_prompt = {
        "robot arm": [
            _inst(0.7, 0, 40, prompt="robot arm"),
            _inst(0.35, 600, 640, prompt="robot arm"),
        ],
        "laptop": [_inst(0.98, 100, 400, prompt="laptop"), _inst(0.21, 0, 50, prompt="laptop")],
        "cup": [_inst(0.93, 500, 520), _inst(0.92, 50, 70), _inst(0.12, 300, 320)],
        "toy duck": [_inst(0.8, 10, 20, prompt="toy duck")],
    }
    ms = to_maskset("cups/ep010/d405_rgb/f0", by_prompt, PARTS)
    assert isinstance(ms, MaskSet) and ms.source == "sam3"
    assert ms.camera == "d405_0_rgb"  # the other tasks' "d405_rgb" is the first D405
    assert set(ms.masks) == {"robot", "laptop", "cup_0", "cup_1"}
    assert _centroid_x(Instance("cup", 0.0, ms.masks["cup_0"], (0, 0, 0, 0))) < 100
    assert ms.scores["robot"] == 0.7 and ms.scores["laptop"] == 0.98
    assert sorted(ms.flags) == ["count_mismatch:cup", "count_mismatch:duck"]
    by_prompt["robot arm"] = []
    assert "empty:robot" in to_maskset("cups/ep010/d405_rgb/f0", by_prompt, PARTS).flags


def test_image_ids_and_camera_names():
    assert parse_image_id("laptop/ep004/d405_0_rgb/f0") == ("laptop", 4, "d405_0_rgb", 0)
    assert physical_camera("d405_rgb") == "d405_0_rgb"
    assert physical_camera("d405_1_rgb") == "d405_1_rgb"
    with pytest.raises(ValueError):
        parse_image_id("laptop/4/d405_0_rgb")
    with pytest.raises(ValueError):
        physical_camera("main")


# --- the frozen config and the dev set ------------------------------------------------------------


def test_frozen_config_is_well_formed():
    cfg = load_prompt_config(PROMPT_CONFIG_PATH)
    assert set(cfg["tasks"]) == {"laptop", "duck", "push_t", "cups"}
    for task, cameras in cfg["tasks"].items():
        assert len(cameras) == 3, task
        for camera, parts in cameras.items():
            physical_camera(camera)
            assert parts["robot"]["mode"] == "union" and parts["robot"]["min_score"] == 0.3
    assert cfg["dev_set"]["episodes"]["laptop"] == [4, 14, 24]
    assert cfg["tasks"]["laptop"]["d405_0_rgb"]["laptop"]["min_score"] == 0.05


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("tasks", "laptop", "d405_0_rgb", "robot", "mode"), "pieces", "mode"),
        (("tasks", "laptop", "d405_0_rgb", "laptop", "expected"), -1, "expected"),
        (("tasks", "laptop", "d405_0_rgb", "laptop", "min_score"), 0.01, "min_score"),
        (("model", "processor_floor"), None, "processor_floor"),
    ],
)
def test_config_loader_rejects_malformed_entries(tmp_path, path, value, match):
    cfg = json.loads(PROMPT_CONFIG_PATH.read_text())
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=match):
        load_prompt_config(bad)


def _fake_frames(root: Path, cfg: dict, n_episodes: int = 6) -> None:
    for task, cameras in cfg["tasks"].items():
        (root / task).mkdir(parents=True)
        for e in range(n_episodes):
            for camera in cameras:
                (root / task / f"ep{e:03d}_{camera}.png").write_bytes(b"")


def test_dev_frames_never_enter_the_job(tmp_path):
    cfg = load_prompt_config(PROMPT_CONFIG_PATH)
    _fake_frames(tmp_path, cfg, n_episodes=30)
    images = first_frame_images(tmp_path, cfg)
    dev = cfg["dev_set"]["episodes"]
    for image_id in images:
        task, episode, _, _ = parse_image_id(image_id)
        assert episode not in dev[task], image_id
    n_dev = sum(len(v) for v in dev.values()) * 3
    assert len(images) == 4 * 30 * 3 - n_dev
    assert len(first_frame_images(tmp_path, cfg, include_dev=True)) == 4 * 30 * 3
    keys = [parse_image_id(i) for i in images]  # config task order, then episode, then camera
    tasks = list(cfg["tasks"])
    assert keys == sorted(keys, key=lambda k: (tasks.index(k[0]), k[1], k[2]))
    assert images["laptop/ep000/d405_0_rgb/f0"] == tmp_path / "laptop" / "ep000_d405_0_rgb.png"


def _maskset(image_id: str, parts: dict[str, float], flags=()) -> MaskSet:
    m = np.zeros((H, W), dtype=bool)
    m[:5, :5] = True
    camera = physical_camera(parse_image_id(image_id)[2])
    return MaskSet(image_id, camera, H, W, {p: m for p in parts}, dict(parts), "sam3", tuple(flags))


def test_coverage_counts_right_frames_and_refuses_dev_frames():
    cfg = load_prompt_config(PROMPT_CONFIG_PATH)
    sets = [
        _maskset("laptop/ep000/d405_0_rgb/f0", {"robot": 0.7, "laptop": 0.3}),
        _maskset("laptop/ep001/d405_0_rgb/f0", {"laptop": 0.3}, ["empty:robot"]),
        _maskset(
            "laptop/ep002/d405_0_rgb/f0", {"robot": 0.7, "laptop": 0.3}, ["count_mismatch:laptop"]
        ),
    ]
    rows = {(r["task"], r["camera"], r["part"]): r for r in coverage_table(sets, cfg)}
    assert rows[("laptop", "d405_0_rgb", "robot")]["n_right"] == 2
    assert rows[("laptop", "d405_0_rgb", "laptop")]["n_right"] == 2
    assert rows[("laptop", "d405_0_rgb", "robot")]["n_frames"] == 3
    with pytest.raises(ValueError, match="dev"):
        coverage_table(sets + [_maskset("laptop/ep004/d405_0_rgb/f0", {"robot": 0.7})], cfg)
    with pytest.raises(ValueError, match="dev"):
        coverage_table([_maskset("cups/ep001/d405_1_rgb/f0", {"robot": 0.7})], cfg)


# --- the subprocess call and its errors -----------------------------------------------------------


@pytest.fixture
def job(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    images = {}
    for k in range(2):
        path = frames / f"ep00{k}_d405_1_rgb.png"
        path.write_bytes(b"")
        images[f"laptop/ep00{k}/d405_1_rgb/f0"] = path
    prompts = {i: ["robot arm", "laptop lid"] for i in images}
    spec = tmp_path / "instances.json"
    spec.write_text(
        json.dumps(
            {
                "robot arm": [[0.7, 0, 0, 40, 60], [0.35, 0, 600, 30, 640]],
                "laptop lid": [[0.95, 100, 200, 300, 500]],
            }
        )
    )
    monkeypatch.setenv("FAKE_SAM3_INSTANCES", str(spec))
    monkeypatch.delenv("FAKE_SAM3_MODE", raising=False)
    return images, prompts, tmp_path / "out"


def _run(images, prompts, out, **kw):
    kw.setdefault("env_python", sys.executable)
    kw.setdefault("runner", FAKE_RUNNER)
    kw.setdefault("hf_home", Path("/data/moro/cache/huggingface"))
    return run_sam3(images, prompts, out_dir=out, **kw)


def test_run_makes_the_right_call_and_reads_every_instance(job):
    images, prompts, out = job
    result = _run(images, prompts, out, checkpoint_sha256="ab" * 32)
    call = json.loads((out / "call.json").read_text())
    assert call["argv"] == [str(FAKE_RUNNER), "--job", str(out / "job.json"), "--out", str(out)]
    assert call["HF_HOME"] == "/data/moro/cache/huggingface"
    assert call["HF_HUB_OFFLINE"] == "1"  # never download into a wrong cache
    assert not call["PYTHONPATH"]  # the runner gets no repo import path
    sent = json.loads((out / "job.json").read_text())
    assert [i["id"] for i in sent["images"]] == list(images)
    assert all(Path(i["path"]).is_absolute() for i in sent["images"])
    assert sent["images"][0]["prompts"] == ["robot arm", "laptop lid"]
    assert sent["score_floor"] == 0.05 and sent["checkpoint_sha256"] == "ab" * 32
    assert list(result.instances) == list(images)
    first = result.instances["laptop/ep000/d405_1_rgb/f0"]
    assert [i.score for i in first["robot arm"]] == pytest.approx([0.7, 0.35])
    assert len(first["laptop lid"]) == 1 and first["laptop lid"][0].mask.sum() == 200 * 300
    assert first["laptop lid"][0].mask.dtype == np.bool_
    assert first["laptop lid"][0].box == pytest.approx((200, 100, 500, 300))


def test_streaming_reader_gives_the_same_instances_one_image_at_a_time(job):
    images, prompts, out = job
    expected = call_sam3_runner(
        images, prompts, out_dir=out, env_python=sys.executable, runner=FAKE_RUNNER
    )
    assert expected == {i: list(prompts[i]) for i in images}
    whole = read_sam3_output(out, expected).instances
    streamed = list(iter_sam3_output(out, expected))
    assert [i for i, _ in streamed] == list(whole)
    for image_id, by_prompt in streamed:
        for prompt, insts in by_prompt.items():
            ref = whole[image_id][prompt]
            assert [x.score for x in insts] == [x.score for x in ref]
            assert all(np.array_equal(x.mask, y.mask) for x, y in zip(insts, ref, strict=True))


def test_missing_python_or_runner_is_a_clear_error(job, tmp_path):
    images, prompts, out = job
    with pytest.raises(Sam3RunnerNotFound, match="python"):
        _run(images, prompts, out, env_python=tmp_path / "no_env" / "bin" / "python")
    with pytest.raises(Sam3RunnerNotFound, match="runner"):
        _run(images, prompts, out, runner=tmp_path / "no_runner.py")


def test_missing_image_is_caught_before_the_call(job):
    images, prompts, out = job
    images = dict(images)
    images["laptop/ep009/d405_1_rgb/f0"] = Path("/nonexistent/ep009.png")
    prompts = {i: ["laptop"] for i in images}
    with pytest.raises(FileNotFoundError, match="ep009"):
        _run(images, prompts, out)
    assert not (out / "call.json").exists()


def test_prompts_must_cover_the_same_images(job):
    images, prompts, out = job
    with pytest.raises(ValueError, match="prompts"):
        _run(images, {next(iter(images)): ["laptop"]}, out)


@pytest.mark.parametrize(
    "mode, error, match",
    [
        ("nocuda", Sam3CudaUnavailable, "CUDA"),
        ("exit1_after_output", Sam3RunnerFailed, "exit code 1.*something failed"),
        ("missing_npz", Sam3OutputError, "npz"),
        ("bad_shape", Sam3OutputError, "shape"),
        ("bad_json", Sam3OutputError, "result.json"),
        ("wrong_ids", Sam3OutputError, "ep000"),
    ],
)
def test_runner_failures_raise_clear_errors(job, monkeypatch, mode, error, match):
    images, prompts, out = job
    monkeypatch.setenv("FAKE_SAM3_MODE", mode)
    with pytest.raises(error, match=match):
        _run(images, prompts, out)


# --- S1's environment check -----------------------------------------------------------------------


def _report(**change):
    report = {
        "sam3_import": True,
        "cuda_available": True,
        "python": "3.12.16",
        "torch": "2.10.0+cu128",
        "torchvision": "0.25.0+cu128",
        "sam3_commit": "31cb7e624e4fe95301b1be1d4e809111593d2e45",
        "hf_home": "/data/moro/cache/huggingface",
        "checkpoint_path": "/data/moro/cache/huggingface/hub/models--facebook--sam3/blobs/"
        + "9" * 64,
    }
    report.update(change)
    return report


def test_environment_check_passes_a_good_report():
    assert (
        check_environment_report(_report(), checkpoint_sha256="9" * 64, home=Path("/home/moro"))
        == []
    )


@pytest.mark.parametrize(
    "change, match",
    [
        ({"hf_home": "/home/moro/.cache/huggingface"}, "under the home folder"),
        ({"checkpoint_path": "/home/moro/.cache/hf/hub/blobs/" + "9" * 64}, "under the home folder"),
        ({"checkpoint_path": "/tmp/blobs/" + "9" * 64}, "/data/moro"),
        ({"checkpoint_path": None}, "checkpoint"),
        ({"checkpoint_path": "/data/moro/cache/huggingface/blobs/" + "8" * 64}, "sha256"),
        ({"cuda_available": False}, "CUDA"),
        ({"sam3_import": False}, "import sam3"),
        ({"sam3_commit": None}, "commit"),
    ],
)
def test_environment_check_names_each_failure(change, match):
    failures = check_environment_report(
        _report(**change), checkpoint_sha256="9" * 64, home=Path("/home/moro")
    )
    assert failures and any(re.search(match, f) for f in failures), failures
