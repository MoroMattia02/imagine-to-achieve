# WP 4.3 — SAM 3 masks of the real first frames, 4 Dec 2026

## Decisions after Step 0 (8 Dec)

Your answers to the four points raised after Step 0b, and three clarifications fixed before any run. `configs/sam3_prompts.json` (frozen 4 Dec, commit `7cdba7d`) does not change.

- **Robot as one mask: agreed.** Every "robot arm" piece with score ≥ 0.3 is merged into one mask `robot`. On the side camera (`d405_1`) SAM 3 never finds the robot base cylinder, so **WP 3.3 must render only the robot links that SAM 3 sees on that camera** (new open item O42).
- **No laptop-base prompt: agreed.** `laptop` is stored on both cameras, `lid` on the side camera only; no derived base mask (laptop minus lid). WP 3.2 compares `laptop` with the rendered union of lid and base, and `lid` with the rendered lid (new open item O43).
- **Five cups on the side camera: agreed.** The fifth is a background cup on the desk behind the table. The cups task's TaskConfig (proposal G1, four tasks) must exclude it. Report only; nothing changes now (V33).
- **Main-camera laptop threshold 0.05: agreed, kept.** If S5 fails on `d405_0`, it is reported with the numbers; no retuning.

**Clarifications of the spec (fixed 8 Dec, before any run):**
- **S5** (≥ 90 % of the non-dev laptop frames, on `d405_0` and `d405_1`) checks **robot** (at least one piece ≥ 0.3 after merging) and **laptop** (exactly one instance at the frozen threshold). The lid on the side camera is report only (R5).
- **Video smoke test:** the frozen side-camera lid prompt, "laptop lid", on episode 4's `d405_1`. That camera shows a person in episode 4, so the overlay strip stays local only (gitignored), never in git, the book or a figure.
- **`/data/moro/env.sh`** sets `HF_HOME=/data/moro/cache/huggingface` too (where the weights and the token are), the same as the shell profile.

Replaces WP 4.3 in `data_free_roadmap.md` §5 ("SAM 3 smoke test"). Reference plan: the proposal of 27 Oct 2026, Step 2 (initialiser: SAM 3 masks of the first frame, three views; G1 on four tasks), Step 4 remark (silhouette fallback), Step 9 (arm masks). Anything not verified by running it is marked **(check)**. GPU: the lab PC's RTX 4070, 12 GB, about 11 GB free (your desktop session holds the rest).

**Goal.** Masks of the real first frames of all four tasks (laptop, duck, Push-T, cups), in one mask format that WP 3.1's rendered masks will share. Then WP 3.2 can fit the scene the day the calibration arrives, without new code.

**Facts that shape the WP (from SAM 3's README, 4 Dec):**
- SAM 3 needs Python 3.12 or higher, PyTorch 2.7 or higher and CUDA 12.6 or higher. The repo's environment is pinned to Python 3.11 (`pyproject.toml`), so SAM 3 runs **in its own environment** (`/data/moro/envs/sam3`, decided 1 Dec), as a separate process that writes masks to files.
- SAM 3's code assumes CUDA (`.cuda()` calls, CUDA-only kernels), so nothing of SAM 3 runs in CI or on CPU. The main test suite tests the adapter against a stand-in runner.
- The weights are gated on Hugging Face; your access is granted (O12).

**Out of scope:**
- the initialiser fit (WP 3.2);
- rendered masks and cameras (WP 3.1). This WP only defines the shared mask format;
- SAM 3 on Ctrl-World's generated frames: no checkpoint yet, so it moves to WP 4.1;
- object meshes (SAM 3D, later, for G1).

---

## Step 0 (before any test): environment, then prompts on a dev set

### 0a. Environment (stop and ask if any step needs root or a tool not yet on the machine)
1. Find a Python 3.12 without root: an existing `conda`/`mamba`, `uv`, or a `python3.12` on the PATH. If none exists, **stop and ask** before downloading any tool.
2. Create `/data/moro/envs/sam3` with Python 3.12, then install:
   - `torch==2.10.0` and `torchvision` from the cu128 index, the same torch version as the main environment (check that SAM 3 runs with it);
   - SAM 3 from a clone in `external/sam3` (gitignored). Record its commit hash.
3. Put everything under `/data/moro`: `HF_HOME=/data/moro/cache/huggingface` (check: `echo $HF_HOME` was empty on 1 Dec), `PIP_CACHE_DIR`, `TMPDIR`. The weights (several GB) must not land in the 2 GB home quota.
4. Smoke test: load the image model and run one prompt on one laptop frame. Record versions, peak GPU memory and time.

### 0b. Look at the frames and choose the prompts (the 1 Dec rule)

**Dev set:**
- **laptop:** fitting-half episodes 4, 14, 24;
- **duck, Push-T, cups:** episodes 0, 1, 2. These tasks have no split.

All three cameras each. The dev frames are **excluded from every reported number**.

**For each task and camera, look first, then answer in `progress.md`:**
1. Which objects are visible (laptop lid and base, robot arm, gripper, ducks, T-block, cups), and where are they partly hidden (the gripper over the lid, the wrist camera's view)?
2. Which text prompts give the right instances on the dev frames? Try a few per part, e.g.:
   - **laptop:** "laptop", "laptop screen", "laptop lid", "laptop keyboard", "robot arm", "robot gripper";
   - **duck:** "rubber duck";
   - **Push-T:** "T-shaped block";
   - **cups:** "cup".
   - The laptop's base top is a bright cover, not a keyboard (WP 2.3 Step 0b), so "laptop keyboard" may fail.
3. How many instances should each prompt return? (WP 2.3 suggests one laptop and one arm; data inventory: two ducks of different colours; four cups.)
4. Which score threshold separates right from wrong instances on the dev frames?

**Freeze** the prompts, the expected counts and the score threshold per task and camera in `configs/sam3_prompts.json` (with the dev-set evidence) **before** the full run. After that, nothing in it changes because of the full run's results; failures are reported.

**Laptop parts for the initialiser:**
- it needs **lid** and **base** separately, plus the **robot** (`render_masks` groups: robot, base, lid);
- if no prompt separates lid and base on a camera, report it. Don't build a geometric split: that would be an estimate without calibration.

---

## 1. Shared mask format: `src/twin/masks.py` (main environment, no SAM 3 import)

```text
MaskSet
  image_id   : str           # "laptop/ep004/d405_0_rgb/f0"
  camera     : str           # physical camera name, as in WP 1.3
  height, width : int        # native: 480, 640
  masks      : dict[str, bool[H, W]]   # one per named part: "lid", "base", "robot", "duck_0", ...
  scores     : dict[str, float]        # the SAM 3 score per part (1.0 for rendered masks)
  source     : "sam3" | "render"
  flags      : list[str]               # e.g. "count_mismatch:cup", "empty:lid", "overlap:lid/base"
```

- Masks are stored at native resolution. Down-sampling belongs to the fit (WP 3.2).
- Disk format: one compressed `.npz` per image plus a JSON index. Bit-exact round trip.
- WP 3.1's `render_masks` will return the same `MaskSet` with `source="render"`, so WP 3.2 can compare them part by part.

## 2. The runner (SAM 3 environment) and the adapter (main environment)

- **`scripts/sam3_runner.py`** runs only in `/data/moro/envs/sam3`:
  - input: a job JSON (image paths, prompts per image);
  - output: per image and prompt, every instance with its mask, score and box, written as `.npz` + JSON;
  - batch size 1; inference in bf16/fp16 if needed for memory (record which);
  - no repo import beyond what it needs, so the two environments stay independent.
- **`src/twin/sam3_masks.py`** (main environment):
  - `run_sam3(images, prompts, *, env_python, out_dir)` calls the runner as a subprocess and reads the files;
  - `select_instances(instances, expected_count, min_score)` keeps the top `expected_count` instances above `min_score`, flagging `count_mismatch` when fewer or more pass. Names are ordered left to right by mask centroid, so `cup_0`… is deterministic;
  - `to_maskset(...)` returns a `MaskSet`.
  - Errors are explicit: runner missing, CUDA missing, the runner's exit code, a missing image, a malformed output.

## 3. The silhouette fallback distance (roadmap, Step 4 remark): `compare.py`, CPU

`silhouette_change_distance(masks_x[T], masks_y[T])` has the same "change since frame 0" structure as D̃. Per frame t:

$$c_t = 1 - \mathrm{IoU}(m_t, m_0),$$

the change of a part's mask since frame 0. The distance is

$$d = \operatorname{mean}_t \lvert c^x_t - c^y_t\rvert .$$

It is computed per part and averaged over the parts present in both sequences.

## 4. Full run and video smoke test

- **Full run:** every first frame of the four tasks, minus the dev set, with the frozen prompts (1,470 images in all; per-task and per-camera counts in `data_inventory.md` §2.6). Outputs go to `laptop_data/other/sam3_masks/` (gitignored).
- **Video smoke test** (report only, timeboxed to 2 hours): SAM 3's video predictor on episode 4's **side** camera (`d405_1`), the whole episode, prompt "laptop" (or the frozen lid prompt). It previews WP 3.3, which needs the lid's mask in every frame for the lid angle. Report time, peak memory, and an overlay strip every 10 frames, and say by eye whether the lid mask follows the lid as it closes. If it runs out of memory, report it; don't tune.

---

## 5. Acceptance criteria (fixed now)

| # | Test | Criterion |
|---|---|---|
| S1 | Environment | `import sam3` and `torch.cuda.is_available()` in the SAM 3 environment; versions and the SAM 3 commit recorded; the weights' path is under `/data/moro`, not the home folder |
| S2 | Mask format | `MaskSet` save → load is bit-exact; masks are `bool[480, 640]`; a transposed mask is rejected; a rendered and a SAM 3 `MaskSet` of the same part compare without conversion |
| S3 | Adapter vs a stand-in runner (main suite, no GPU) | the right subprocess call; instance selection by score and count; `count_mismatch` flagged; deterministic naming; each error case raises a clear error |
| S4 | GPU determinism, 20 non-dev laptop frames run twice | masks bitwise equal, or else IoU ≥ 0.999 per mask (report which) |
| S5 | Coverage, the full run without the dev set | for the cameras the initialiser uses, `d405_0` and `d405_1`, laptop task: the expected count of **robot** and **laptop** (or lid + base) at the frozen threshold in **≥ 90 %** of the frames. Everything else (other tasks, the wrist camera, lid vs base): report only |
| S6 | Memory and time | image model peak GPU memory ≤ 10 GB; time per image reported |
| S7 | Silhouette distance (CPU) | 0 for identical sequences; symmetric; in [0, 1]; on synthetic masks of a growing rectangle, increases with the growth difference |

A failed criterion is reported with the numbers, then stop. Nothing frozen in `configs/sam3_prompts.json` changes after the full run.

**Report only:**
- R1: coverage table per task × camera × part (found / expected; the score distribution).
- R2: overlay contact sheets per task and camera, local only (see Privacy); a gallery of the failures.
- R3: time and memory per image; the total run time.
- R4: the video smoke test (time, memory, overlay strip, whether the lid mask follows the closing).
- R5: lid vs base on the laptop: can SAM 3 separate them on each camera?

**Validation still to come, not here.** SAM 3 masks have no ground truth in this WP. Once the cameras are calibrated, the **robot** mask can be checked automatically: the robot's joints are known in every frame, so the twin can render the robot from the calibrated camera and compare (WP 3.3). The laptop's masks are checked through the initialiser's fit quality (WP 3.2).

**Privacy:**
- some duck frames show a lab member in the background (data inventory §2.6);
- frames, masks and overlays stay in gitignored folders;
- nothing derived from the duck, Push-T or cups frames goes into the repo, the book or the slides;
- laptop frames only after checking by eye that no person is visible.

**Deliberate-break checks** (at least 8, each caught, then reverted):
- mask transposed → S2;
- selection keeps the lowest scores → S3;
- dev frames counted in coverage → a dedicated test;
- naming not sorted → S3;
- runner exit code ignored → S3;
- `HF_HOME` under the home folder → S1's path check;
- silhouette distance not using frame 0 → S7;
- a round trip that drops a part → S2;
- a control (a change with the same behaviour) is **not** caught.

## 6. Definition of done (CLAUDE.md), plus
- `progress.md`: the Step 0 answers with the dev frames and the frozen prompts; S1-S7; R1-R5.
- `open_items_and_deviations.md`:
  - close O12;
  - record the SAM 3 environment (Python 3.12, torch, commit) as a deviation from the single environment;
  - a new item if lid and base cannot be separated;
  - the privacy rule for the non-laptop frames.
- Book chapter 04 (masks, with a laptop overlay only); `docs/code/`; `make_code_deps.py`; `mkdocs build --strict`; `tests/test_docs.py`.
- A short "how to run SAM 3" section in `docs/code/` (the environment path, the runner, the adapter).

---

## Prompt for Claude Code

> Read `CLAUDE.md`, `docs/thesis/progress.md` (WP 2.3 and WP 3.4 + 6.2 entries), `docs/thesis/data_inventory.md` §2.6 and the new spec `docs/thesis/wp43_sam3_spec.md` (I copied it in; it replaces WP 4.3 in `data_free_roadmap.md` §5: replace that with a one-line pointer). Implement only WP 4.3. Also fix the stale line in `progress.md` that says WP 3.4 + 6.2 is "staged, not committed" (it is `c40a55b`, pushed).
>
> 1. **Step 0a, the environment.** Approved: a SAM 3 clone in `external/sam3` (gitignored, record the commit), a new environment `/data/moro/envs/sam3` with Python 3.12, torch 2.10.0 + torchvision (cu128) and SAM 3 with its own dependencies, and the gated weights from Hugging Face into `HF_HOME=/data/moro/cache/huggingface`. Nothing in the main environment changes. If Python 3.12 is not available without root or a new tool, stop and ask before downloading anything else.
> 2. **Step 0b.** Look at the dev frames as the spec says, answer the four questions in `progress.md` with overlays, freeze `configs/sam3_prompts.json`, and **stop and show me the frozen prompts and two or three overlays per task before the full run.**
> 3. After my "go": tests for S2, S3 and S7 first, shown failing; then the mask format, the runner, the adapter and the silhouette distance; then S1, S4-S6 on the GPU and the full run. Criteria and the frozen prompts are fixed: a failure is reported with numbers, then stop. Then the video smoke test (timebox 2 h), R1-R5, the deliberate-break checks, the twin test subset and the docs checks (paste the outputs), the docs per the definition of done, and one commit. Do not push.
>
> Privacy: no frame, mask or overlay of the duck, Push-T or cups tasks goes into git, the book or any figure; laptop figures only after checking that no person is visible. Mark anything unverified "(check)". If the spec is wrong or ambiguous, stop and ask.
