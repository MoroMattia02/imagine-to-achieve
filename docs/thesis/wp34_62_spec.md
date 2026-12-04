# WP 3.4 + 6.2 — Identifiability of ψ and the controller model, 2 Dec 2026

Replaces WP 3.4 in `data_free_roadmap.md` §4 and item 5 of §7a (WP 6.2). Reference plan: the proposal of 27 Oct 2026, Step 1 (ψ), Step 3 (controller: delay and gains, assumption M3) and Step 5.1 (fitting p(ψ) on demos). Anything not verified by running it is marked **(check)**. CPU only.

**Three questions this WP answers:**
1. Which parameters of ψ change what the cameras could see (lid angle, base pose) during a demo-like close, and which matter only off the demos (e.g. a policy that stops mid-push)?
2. Can the code recover a known controller (delay and gains) from commanded vs measured joints?
3. Which controller model reproduces the real arm on the 40 demos, and how much does the real arm deviate while the fingers push the lid (O36, V29)?

**Out of scope:**
- fitting p(ψ) on real data (Step 5.1; needs the calibrated side camera, WP 3.3);
- cameras (WP 3.1);
- any change to the WP 2.3 scene beyond the snap torque in §0.

---

## 0. Decisions carried in (Mattia, 2 Dec) and Step 0

**O36, servo yield:** kp and kv unchanged. Part B measures the real arm's deviation during contact; you decide afterwards.

**O35, gripper bake:** keep 229/255. Revisit only if WP 3.3's silhouettes show the 6.4 mm gap. Whether the tape stays on in E4 is a question for the lab.

**O33, falling shut near closed: a new parameter θ_snap in ψ.**
- Below θ_snap, a closing torque acts on the lid, so it falls shut. θ_snap = 0 means no such effect.
- Assist torque magnitude: frictionloss + m g l_c, which is enough to close at any angle (placeholder).
- Prior: θ_snap ~ U[0°, 20°] (placeholder). Default ψ: θ_snap = 0, so WP 2.3's defaults and tests are unchanged.
- The hold condition of a draw applies on [θ_snap, θ₀] for that draw.
- **Why not draw θ_hold,min, as suggested before:** a smaller θ_hold,min only makes the hinge friction larger, so the lid still never falls. A falling lid needs a torque below some angle, as from a magnet, a spring or a detent. Whether the T430 has one is a lab question.
- Implementation: a passive torque on the lid joint, deterministic, applied inside the substeps. **All WP 2.3 tests must still pass unchanged; if one has to change, stop and ask.**

**Step 0, look at real data before writing Part B's tests (the 1 Dec rule).**
- Plot commanded and measured joints (and FK TCP position) for fitting-half episodes **5, 17 and 33**. These are different from WP 2.3's episodes, to avoid reusing the same three.
- Plot the whole episode and a zoom on two chunk boundaries and on the descent.
- Answer in `progress.md`:
  1. Does the measured joint approach the delayed command smoothly, like a first-order lag, or does it overshoot or ring (second order), move at a capped speed (rate limit) or move in steps?
  2. Is the delay constant within an episode, and between joints?
  3. What happens at chunk boundaries, where the command can step?
  4. Does anything change visibly during the descent and contact?
- **If the traces show behaviour outside the models of §2.2 (overshoot, rate limits, a varying delay), stop and ask.** Otherwise continue without stopping.

---

## 1. Part A: sensitivity of the twin to ψ (synthetic, the WP 2.3 scene)

**Scenarios** (all from `scripted_close` / `LaptopScene`; geometry at its defaults unless varied):

| Id | Scenario | Kind |
|---|---|---|
| S1 | scripted close, θ₀ = 45° | demo-like |
| S2 | scripted close, θ₀ = 35° (path re-derived from θ₀ as in WP 2.3) | demo-like |
| S3 | scripted close, θ₀ = 55° | demo-like |
| S4 | partial push: the S1 path stopped where the lid reaches 10°, then the TCP lifts 5 cm in 0.5 s and holds 2 s | **off-demo** (what an RL policy could do) |

**Columns** (each varied around the default):
- **ψ, main (proposal Step 1):** hinge frictionloss, hinge damping, μ finger-lid, μ base-table.
- **ψ, extra:** lid mass, lid COM fraction, base mass, θ_snap.
- **Geometry, for comparison only (not ψ; it comes from the initialiser and WP 3.3):** θ₀, hinge setback, hinge height, laptop yaw.

**Outputs per frame:** lid angle θ(t) and base pose (x, y, yaw). These are what a calibrated camera could see. Report only: finger-lid force and TCP yield, which no camera sees.

**Measures:**
1. **Global, one at a time:** sweep each column over its prior range (5 points, log-spaced for log-uniform priors; geometry ±1 cm / ±5° / ±10°), the others at default. Report max_t |θ(t) − θ_default(t)| and the max base displacement, per scenario.
2. **Local:** central differences in log-parameter (±10 %) at the default ψ and at 10 prior draws (fixed seed). This gives the sensitivity matrix

$$S_{tj} = \frac{\partial\,\theta(t)}{\partial \ln p_j}\quad[\text{deg per unit } \ln p_j].$$

   New notation: S_tj is how much the lid angle at frame t moves for a relative change of parameter p_j (one unit of ln p_j ≈ a factor of e). Report each column's norm, the cosine between every pair of columns, and the matrix's condition number (new term: the ratio of its largest to its smallest singular value; large means some combination of parameters has almost no visible effect).
3. **The local measure misses threshold effects** (e.g. the base starts sliding only below some μ), so the classification below uses the global sweep.

**Classification rule (fixed now, before any run):**
- *Visible in demos:* the global sweep moves θ(t) by ≥ 1° at some frame, or the base by ≥ 2 mm, in S1, S2 or S3.
- *Off-demo only:* not visible in demos, but ≥ 1° or ≥ 2 mm in S4.
- *Invisible:* neither.
- *Confounded pair:* |cosine| ≥ 0.95 between two columns, at the default and in at least 8 of the 10 draws.
- The 1° and 2 mm are **provisional**: about 4 mm at the lid's top edge, well above the scene's numerical precision (A5: 0.22°). They are revisited when the side camera's real precision is known (WP 3.3).

**Synthetic recovery, only for columns classified visible in demos:**
- Generate θ(t) for S1-S3 at 5 random ψ from the prior. Fit ψ back by random search (500 draws) plus a local refine.
- Success means the fitted trajectory reproduces the "observed" one to ≤ 0.5° at every frame. Parameter error is reported, not required, since non-identifiable directions make parameter error meaningless.
- If no column is visible in demos, skip this and say so. That is itself the result.

---

## 2. Part B: the controller model

### 2.1 Model family (new module `src/twin/controller.py`)

A delay of d frames, then a first-order lag with gain K, per 30 Hz frame:

$$\hat q(t) = \hat q(t-1) + K \odot \bigl(q^{\text{cmd}}(t-d) - \hat q(t-1)\bigr),\qquad \hat q(t) = q_0\ \text{for}\ t \le d.$$

- q^cmd is the commanded joint vector and q̂ the predicted actual one.
- d ∈ {0, …, 10} is an integer number of frames. K ∈ (0, 1] per joint, where ⊙ means joint-wise multiplication.

| Model | Parameters |
|---|---|
| M0 | delay only (K = 1), as in WP 6.1 |
| M1 | delay + one shared K |
| M2 | delay + K per joint |

`ControllerModel` carries its state across chunks: the last d commands and q̂. `reset(q0)` starts an episode.

### 2.2 Synthetic recovery (WP 3.4)
- Input: the **real commanded** joint trajectories of the fitting half, so the test signal has the real chunk steps and speeds.
- Output: synthetic "measured" joints for d ∈ {0, 3, 6, 10} × K ∈ {0.3, 0.6, 1.0}, shared and per joint, plus Gaussian noise of 1e-4 rad per joint.
- Fit by grid over d, then K by least squares on the joints, or by a grid, whichever is simpler.

### 2.3 Fit on the real demos (WP 6.2)
- **Fit** on the fitting half; **evaluate** on the calibration half (`configs/close_twin_split.json`).
- Exclude the home rows and the last two frames (as in WP 6.1).
- Error measure: TCP position error between FK(q̂) and FK(q^meas). That is WP 6.1's measure, so the numbers are comparable.
- **Model selection (fixed now):** the model with the lowest calibration-half median error. A simpler model wins if it is within 0.05 mm of the best.

---

## 3. Part C: wiring

- `TwinSession` gains an optional `controller: ControllerModel`. The chain becomes actions → `ActionsToJoints` (q^cmd) → `ControllerModel` (q̂) → `LaptopScene.step_chunk(q̂, …)`.
- `controller=None`, or M0 with d = 0, must give a bitwise-equal rollout to the current path.
- Remove `PhysicsParams.controller_lag_frames` (unused since WP 2.3).
- Fitted parameters go to `configs/twin_controller.json`, with source, episodes, split and date. Nothing is hard-coded.

---

## 4. Acceptance criteria (fixed now)

| # | Test | Criterion |
|---|---|---|
| C1 | θ_snap | default ψ (θ_snap = 0) gives WP 2.3's rollouts bitwise; with θ_snap = 15°, a lid released at 10° closes (≤ 1°) within 2 s, and one released at 20° holds (A2's 1e-6 m) |
| C2 | WP 2.3 regression | all WP 2.3 tests pass unchanged |
| C3 | Sensitivity reproducibility | two runs give bitwise-equal matrices and sweeps |
| C4 | Synthetic controller recovery | d exact in every case; K within ±0.05 (shared and per joint) |
| C5 | Controller state across chunks | stepping one 192-frame trajectory in three 64-frame chunks (a policy chunk is 32 actions at 15 Hz = 64 frames at 30 Hz) equals stepping it at once (bitwise) |
| C6 | Session wiring | `controller=None`, or M0 with d = 0, bitwise equal to the current session; with d = 6 the scene's arm lags the commands by exactly 6 frames in free space |
| C7 | Real fit, calibration half | the chosen model's median TCP error ≤ **1.61 mm** (no worse than WP 6.1's plain 6-frame shift on the same half) **and** p95 ≤ **5 mm** (half the 1 cm probe scale, O22, so arm error cannot pass for a probe effect) |

A failed criterion is reported with the numbers, then stop. Criteria and thresholds are not changed after a run.

**Report only:**
- R1: the identifiability table (visible in demos / off-demo only / invisible / confounded) with the sweep values; this goes into the method chapter.
- R2: synthetic ψ recovery, if run.
- R3: the real fit: d, K per model; calibration-half median, p95 and max; split by frame type (first frame of a chunk vs others, as in WP 6.1) and per joint.
- R4, end to end: recorded actions → 10-D (as in WP 6.1) → `ActionsToJoints` → controller → compared with the measured joints, calibration half. This is M3 as the twin will meet it in deployment.
- R5, V29 and O36: the fitted model's TCP residual per frame during the WP 6.3 descent segment vs free frames, per episode, against the side-camera onset. For episodes 4, 14 and 24, set the real arm's deviation during contact beside the twin's yield (O36 numbers). Indicative only: the residual mixes contact with model error.
- R6: wall time of Part A (it should be seconds).

**Deliberate-break checks** (≥ 8, each caught, then reverted; run without bytecode):
- delay off by one → C4/C6;
- K applied to the command instead of the gap → C4;
- controller state reset at every chunk → C5;
- calibration half used for fitting → a dedicated split test;
- snap torque sign flipped → C1;
- snap active at θ_snap = 0 → C1/C2;
- sensitivity on the wrong output (TCP instead of lid) → a test with a known analytic column (lid mass changes the hold requirement as m g l_c);
- the global sweep replaced by the local one → a threshold test (a parameter that matters only below a value);
- a control (a change with the same behaviour) is **not** caught.

---

## 5. Definition of done (CLAUDE.md), plus

- `progress.md`: Step 0 answers with the plots; R1-R6; the chosen controller.
- `open_items_and_deviations.md`:
  - O33 (θ_snap, with the lab question), O35, O36 with the R5 numbers, V29;
  - a new item if a main ψ parameter is invisible in demos (the twin will rely on the prior and abstention there);
  - the controller as a deviation if M2 is chosen, since the proposal names "delay and gains" without a form.
- Book chapter 04 (the controller stage, the identifiability table) and chapter 06 (decisions); `docs/code/`; `make_code_deps.py`; `mkdocs build --strict`; `tests/test_docs.py`.

---

## Prompt for Claude Code

> Read `CLAUDE.md`, `docs/thesis/progress.md` (the WP 2.3 entry and open items O31-O36), `docs/thesis/twin_detailed_guide.md` §4 and §8, and the new spec `docs/thesis/wp34_62_spec.md` (I copied it in; it replaces WP 3.4 in `data_free_roadmap.md` §4 and item 5 of §7a: replace those with one-line pointers). Implement only WP 3.4 + 6.2.
>
> 1. Record my decisions of §0 (O33 as θ_snap, O35 keep 229, O36 unchanged until R5) in `progress.md` and `open_items_and_deviations.md`.
> 2. Step 0: look at fitting-half episodes 5, 17 and 33 as §0 says and answer the four questions in `progress.md` with the plots. Stop and ask only if the traces fall outside the models of §2.1.
> 3. Tests for C1-C7 first, shown failing; then implement Parts A, B, C. Criteria and the classification rule of §1 are fixed: a failure is reported with numbers, then stop; nothing is tuned after a run. Keep every WP 2.3 test passing unchanged; if one must change, stop and ask.
> 4. Deliberate-break checks, the twin test subset (`python -m pytest tests/test_twin_*.py -q`) and the docs checks; paste the outputs. Then R1-R6, the docs per the definition of done, and one commit. Do not push. No new dependencies.
>
> All fitted and default numbers in config files with their source; mark anything unverified "(check)". If the spec is wrong or ambiguous, stop and ask.
