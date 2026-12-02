"""Chunk-0 probes and the null action (proposal Step 6.2, Proposition 7, Assumption M6). WP 2.2.

A probe keeps the plan and changes only the action, ``a~ = a + eps B c``. Here the change is
defined as a displacement of the end-effector path in frame W (the frame of the recorded EEF
states) at the 15 Hz policy states ``t = 1..H``. ``t = 0`` is the current state, which a probe
cannot move. With ``C = c.reshape(n_basis, 3)``:

    delta_t = eps * (B C)_t / max_s ||(B C)_s||,

so ``eps`` is exactly the largest displacement, whatever the unit direction ``c``. The proposal
states eps in centimetres; the code uses metres.

The repo chains each action in the current EEF frame
(``analytic_ur5_rot6d_delta_actions_to_eef_states``): ``p_{i+1} = p_i + g s M_i dp_i`` and
``R_{i+1} = R_i R(rot6d_i)``, with ``M_i = R_i`` for ``translation_frame="body"``
(production), ``I`` for ``"world"`` and ``R_0`` for ``"initial_body"``; ``g`` and ``s`` are
the translation gain and sign. The probe therefore uses

    dp~_i = dp_i + M_i^{-1} (delta_{i+1} - delta_i) / (g s),

with the *unchanged* rotation path ``R_i``. That path is computed with the repo's own
``_axis_angle_to_matrix`` and ``_rot6d_to_matrix`` (file loaded by path); rot6d is never decoded
by hand. The rotation and gripper channels of a probe equal those of ``a``.

Admissibility (Step 6.2): ``a~`` must lie in ``A_feas(q)`` (reachable and within the limits;
the twin also requires the joint speed limit and no branch flip; with a ``scene``, no gripper or
wrist geom in the table, WP 2.3), and in ``A_demo`` (``in_demo_range``, a per-channel box, a
placeholder until the statistics exist). If ``a`` itself is not admissible, or no probe of size
eps is, no probe is generated and a reason code is returned (Step 6.2: "this is itself logged").

Read in the code for this WP (not run against data):
- ``CtrlWorldEnv.chunk_step`` receives raw actions. The Cosmos policy samples in normalised
  space, clamps to [-1, 1] and de-normalises with the q01/q99 of ``action_stats_path``
  (``action_normalization: qnorm``), so every raw action channel lies in [q01, q99].
- Ctrl-World is conditioned on the converted EEF states, normalised with ``state_01`` /
  ``state_99`` of ``data_stat_path`` and clipped to [-1, 1]. ``in_demo_range`` can check both
  boxes.

Not here: running probes in Ctrl-World (WP 4.1) or in the twin (WP 2.3), and the verdicts
(``twin.verdict``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from twin.actions import (
    ACTION_DIM,
    PRODUCTION_ADAPTER,
    ActionsToJoints,
    AdapterConfig,
    JointChunk,
    check_actions,
    identity_actions,
)
from twin.repo_import import load_eef_pose_adapter

DEFAULT_HORIZON = 32  # policy steps per chunk (15 Hz)
DEFAULT_N_BASIS = 3
UNIT_TOL = 1e-9  # |‖c‖ - 1| above this: not a unit direction
EEF_STATE_DIM = 7

ROLE_EFFECT = "effect"
ROLE_NONE = "none"

# Reasons a single probe is not admissible (probe_feasible, propose_probes).
INVALID_ACTION = "invalid_action"
UNREACHABLE = "unreachable"
JOINT_LIMIT = "joint_limit"
JOINT_SPEED = "joint_speed"
BRANCH_SWITCH = "branch_switch"
OUTSIDE_DEMO_RANGE = "outside_demo_range"
TABLE_COLLISION = "table_collision"  # a gripper or wrist geom penetrates the table (WP 2.3)

_PROBE_TRANSLATION_FRAMES = ("body", "world", "initial_body")


class NoProbeReason(str, Enum):
    """Why a candidate gets no probe at chunk 0 (logged, Step 6.2)."""

    ACTION_INVALID = "action_invalid"  # a fails the hard action checks
    ACTION_INFEASIBLE = "action_infeasible"  # a itself is not in A_feas
    ACTION_OUTSIDE_DEMO_RANGE = "action_outside_demo_range"  # a itself is not in A_demo
    NO_ADMISSIBLE_PROBE = "no_admissible_probe"  # a is, but no probe of size eps is


@dataclass(frozen=True, eq=False)
class Probe:
    """One admissible probe of a candidate."""

    c: np.ndarray  # (3 n_basis,) unit direction
    actions: np.ndarray  # (H, 10) the probe action a~
    role: str  # ROLE_EFFECT or ROLE_NONE (the twin's choice, Step 6.2)
    twin_effect: np.ndarray  # (K,) tau_S over the twin samples, as returned by the twin


@dataclass(frozen=True, eq=False)
class ProbePlan:
    """The probes of one candidate, or the reason it has none.

    ``rejected`` lists ``(candidate index, reasons)`` for every candidate direction whose probe
    was not admissible. ``demo_range_checked`` is False when no statistics were given, so
    ``A_demo`` was not checked.
    """

    probes: tuple[Probe, ...]
    reason: NoProbeReason | None
    rejected: tuple[tuple[int, tuple[str, ...]], ...]
    n_candidates: int
    demo_range_checked: bool

    @property
    def probed(self) -> bool:
        return bool(self.probes)


# --- input checks -----------------------------------------------------------------------------


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _check_chunk(actions: np.ndarray) -> np.ndarray:
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] != ACTION_DIM:
        raise ValueError(f"actions must be (H, {ACTION_DIM}), got {np.shape(actions)}")
    return a


def _check_state(eef_state0: np.ndarray) -> np.ndarray:
    s = np.asarray(eef_state0, dtype=np.float64)
    if s.ndim != 1 or s.shape[0] not in (EEF_STATE_DIM, EEF_STATE_DIM + 1):
        raise ValueError(f"eef_state0 must be (7,) or (8,), got {np.shape(eef_state0)}")
    if not np.isfinite(s).all():
        raise ValueError("eef_state0 must be finite")
    return s


def _check_basis(B: np.ndarray, H: int | None = None) -> np.ndarray:
    B = np.asarray(B, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] == 0 or B.shape[1] == 0:
        raise ValueError(f"B must be (H, n_basis), got {np.shape(B)}")
    if H is not None and B.shape[0] != H:
        raise ValueError(f"B has {B.shape[0]} rows, the chunk has {H} steps")
    if not np.isfinite(B).all():
        raise ValueError("B must be finite")
    return B


def _check_direction(c: np.ndarray, size: int) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    if c.shape != (size,):
        raise ValueError(f"c must have shape ({size},) (3 per pattern), got {np.shape(c)}")
    if not np.isfinite(c).all() or abs(np.linalg.norm(c) - 1.0) > UNIT_TOL:
        raise ValueError(f"c must be a unit direction, got norm {np.linalg.norm(c)}")
    return c


def _check_candidates(candidates: np.ndarray, size: int, min_count: int) -> np.ndarray:
    cands = np.asarray(candidates, dtype=np.float64)
    if cands.ndim != 2 or cands.shape[0] < min_count:
        shape = np.shape(candidates)
        raise ValueError(f"candidates must be (M >= {min_count}, {size}), got {shape}")
    for c in cands:
        _check_direction(c, size)
    return cands


def _check_eps(eps_m: float) -> float:
    eps = float(eps_m)
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"eps_m must be finite and >= 0, got {eps_m!r}")
    return eps


def _effect_array(value: float | np.ndarray) -> np.ndarray:
    tau = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if tau.ndim != 1 or tau.size == 0 or not np.isfinite(tau).all():
        raise ValueError(f"the twin effect must be a finite scalar or (K,) array, got {value!r}")
    return tau


# --- displacement patterns --------------------------------------------------------------------


def smooth_basis(H: int = DEFAULT_HORIZON, n_basis: int = DEFAULT_N_BASIS) -> np.ndarray:
    """Displacement patterns ``B (H, n_basis)`` at the policy states ``t = 1..H``.

    Column ``j`` (1-based) is ``b_j(t / H)`` with ``b_j(s) = (1 - cos(j pi s)) / 2``, scaled so
    its largest value on the grid is 1. Each pattern starts at zero displacement and zero
    velocity at ``t = 0``. ``j = 1`` is a ramp that ends displaced, ``j = 2`` a bump that returns
    to zero, ``j = 3`` a bump followed by a ramp.
    """
    H = _check_int("H", H, 2)
    n_basis = _check_int("n_basis", n_basis, 1)
    s = np.arange(1, H + 1, dtype=np.float64) / H
    j = np.arange(1, n_basis + 1, dtype=np.float64)
    B = (1.0 - np.cos(np.pi * s[:, None] * j[None, :])) / 2.0
    peak = B.max(axis=0)
    if not np.all(peak > 0.0):
        raise ValueError(f"n_basis = {n_basis} is too high for H = {H}: a pattern vanishes")
    return B / peak


def axis_directions(n_basis: int = DEFAULT_N_BASIS) -> np.ndarray:
    """The ``6 n_basis`` signed unit directions ``(6 n_basis, 3 n_basis)``: one pattern, one axis.

    Row order: for each pattern ``j``, the axes x, y, z of W, each with sign + then -.
    """
    n_basis = _check_int("n_basis", n_basis, 1)
    rows = []
    for j in range(n_basis):
        for axis in range(3):
            for sign in (1.0, -1.0):
                c = np.zeros(3 * n_basis)
                c[3 * j + axis] = sign
                rows.append(c)
    return np.array(rows)


def probe_displacement(B: np.ndarray, c: np.ndarray, eps_m: float) -> np.ndarray:
    """``delta (H, 3)`` in frame W for direction ``c``: ``eps_m`` times ``B C`` over its peak."""
    B = _check_basis(B)
    c = _check_direction(c, 3 * B.shape[1])
    eps = _check_eps(eps_m)
    D = B @ c.reshape(B.shape[1], 3)
    peak = np.linalg.norm(D, axis=1).max()
    if not peak > 0.0:
        raise ValueError("B c is zero: the columns of B are not linearly independent")
    return eps * (D / peak)


def _translation_frames(
    eef_state0: np.ndarray, actions: np.ndarray, adapter: AdapterConfig
) -> np.ndarray:
    """``M_i (H, 3, 3)``: the matrix the repo applies to step ``i``'s position delta.

    Same operations as ``analytic_ur5_rot6d_delta_actions_to_eef_states`` (rotation mode
    ``body``), in float64: ``R_0`` from the state with the repo's ``_axis_angle_to_matrix``, then
    ``R_{i+1} = R_i @ _rot6d_to_matrix(rot6d_i)`` (with the repo's rotation gain step), one step
    at a time as the repo does.
    """
    import torch

    repo = load_eef_pose_adapter()
    H = actions.shape[0]
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        state = repo.state_to_ctrl_world_eef_state(
            torch.as_tensor(eef_state0[None], dtype=torch.float64)
        )
        R = repo._axis_angle_to_matrix(state[:, 3:6])  # (1, 3, 3)
        frame = str(adapter.translation_frame).lower()
        if frame == "world":
            return np.broadcast_to(np.eye(3), (H, 3, 3)).copy()
        if frame == "initial_body":
            return np.broadcast_to(R[0].numpy(), (H, 3, 3)).copy()
        rot6d = torch.as_tensor(actions[:, 3:9], dtype=torch.float64)
        gain = float(adapter.rotation_gain)
        frames = []
        for i in range(H):
            frames.append(R[0].numpy().copy())
            delta = repo._rot6d_to_matrix(rot6d[i : i + 1])
            if abs(gain - 1.0) > 1e-6:
                delta = repo._axis_angle_to_matrix(
                    repo._rotation_matrix_to_axis_angle(delta) * gain
                )
            R = R @ delta
    return np.stack(frames)


def make_probe(
    actions: np.ndarray,
    eef_state0: np.ndarray,
    B: np.ndarray,
    c: np.ndarray,
    eps_m: float,
    adapter: AdapterConfig = PRODUCTION_ADAPTER,
) -> np.ndarray:
    """The probe ``a~ (H, 10)`` of ``actions (H, 10)`` from the tracked EEF state ``eef_state0``.

    Converting ``a~`` with the repo function gives the EEF path of ``actions`` plus
    ``probe_displacement(B, c, eps_m)`` in W, with the same rotation path and gripper (see the
    module docstring). Only the position channels change; ``eps_m = 0`` returns ``actions``.

    Args:
        actions: the policy's chunk, raw (not normalised), ``(H, 10)``.
        eef_state0: tracked EEF state ``(7,)`` or ``(8,)`` in W, as the env holds it.
        B: displacement patterns ``(H, n_basis)``, e.g. ``smooth_basis(H)``.
        c: unit direction ``(3 n_basis,)``.
        eps_m: largest displacement in metres, ``>= 0``.
        adapter: conversion settings; ``rotation_mode`` must be ``"body"`` and
            ``translation_frame`` one of ``"body"``, ``"world"``, ``"initial_body"``.
    """
    a = _check_chunk(actions)
    if not np.isfinite(a).all():
        raise ValueError("actions must be finite")
    s0 = _check_state(eef_state0)
    B = _check_basis(B, a.shape[0])
    delta = probe_displacement(B, c, eps_m)
    if str(adapter.rotation_mode).lower() != "body":
        raise ValueError(f"probes support rotation_mode='body' only, got {adapter.rotation_mode!r}")
    if str(adapter.translation_frame).lower() not in _PROBE_TRANSLATION_FRAMES:
        raise ValueError(
            f"probes need a translation_frame in {_PROBE_TRANSLATION_FRAMES}, "
            f"got {adapter.translation_frame!r} (with 'none' positions never change)"
        )
    scale = float(adapter.translation_gain) * float(adapter.translation_sign)
    if scale == 0.0 or not math.isfinite(scale):
        raise ValueError("translation_gain * translation_sign must be finite and non-zero")
    out = a.copy()
    if float(eps_m) == 0.0:
        return out
    M = _translation_frames(s0, a, adapter)
    step = np.diff(np.vstack([np.zeros(3), delta]), axis=0)  # delta_{i+1} - delta_i, i = 0..H-1
    out[:, 0:3] = a[:, 0:3] + np.linalg.solve(M, step[..., None])[..., 0] / scale
    return out


# --- the null action --------------------------------------------------------------------------


def null_action(
    eef_state0: np.ndarray,
    gripper_now: float | None = None,
    *,
    horizon: int = DEFAULT_HORIZON,
    adapter: AdapterConfig = PRODUCTION_ADAPTER,
) -> np.ndarray:
    """The null action ``a_0 (horizon, 10)``: no EEF motion, gripper unchanged (Step 6.2).

    Zero position deltas and identity rot6d deltas. The gripper channel repeats the *current*
    absolute gripper value, not 0: ``gripper_now`` if given, else the gripper of
    ``eef_state0`` read as Ctrl-World reads it (the repo's ``state_to_ctrl_world_eef_state``:
    channel 6, or the mean of ``|channel 6|`` and ``|channel 7|`` for an 8-D state), in float32
    as in production.

    If the current gripper lies outside the production clip range, production clips every
    commanded gripper value, so no action keeps the gripper still there (check how often once
    the statistics exist). ``rotation_mode="absolute"`` is rejected: there the identity would
    command a rotation.
    """
    s0 = _check_state(eef_state0)
    horizon = _check_int("horizon", horizon, 1)
    if str(adapter.rotation_mode).lower() == "absolute":
        raise ValueError("rotation_mode='absolute': an identity rot6d would command a rotation")
    if gripper_now is None:
        import torch

        repo = load_eef_pose_adapter()
        with torch.no_grad():
            state = repo.state_to_ctrl_world_eef_state(
                torch.as_tensor(s0[None], dtype=torch.float32)
            )
        gripper = float(state[0, 6].item())
    else:
        gripper = float(gripper_now)
        if not math.isfinite(gripper):
            raise ValueError(f"gripper_now must be finite, got {gripper_now!r}")
    return identity_actions(horizon, gripper=gripper)


# --- admissibility ----------------------------------------------------------------------------


def _feasibility(
    actions: np.ndarray,
    eef_state0: np.ndarray,
    a2j: ActionsToJoints,
    q0: np.ndarray,
    scene: object | None = None,
) -> tuple[bool, list[str], JointChunk | None]:
    report = check_actions(actions, a2j.check_config)
    if not report.ok:
        return False, [f"{INVALID_ACTION}: " + "; ".join(report.errors)], None
    chunk = a2j.step_chunk(eef_state0, actions, q0)
    ik = chunk.ik
    reasons = []
    if not ik.converged.all():
        reasons.append(UNREACHABLE)
    if ik.at_limit.any():
        reasons.append(JOINT_LIMIT)
    if ik.speed_violation.any():
        reasons.append(JOINT_SPEED)
    if ik.branch_switch.any():
        reasons.append(BRANCH_SWITCH)
    if scene is not None and scene.table_collision(chunk.q).any():
        reasons.append(TABLE_COLLISION)
    return not reasons, reasons, chunk


def probe_feasible(
    actions_tilde: np.ndarray,
    eef_state0: np.ndarray,
    a2j: ActionsToJoints,
    q0: np.ndarray,
    scene: object | None = None,
) -> tuple[bool, list[str]]:
    """Is ``actions_tilde`` in ``A_feas(q0)``? Returns ``(feasible, reasons)``.

    Runs ``a2j.step_chunk(eef_state0, actions_tilde, q0)``. Reasons: ``INVALID_ACTION`` (a hard
    action-check error, with its message), ``UNREACHABLE`` (IK did not converge),
    ``JOINT_LIMIT``, ``JOINT_SPEED``, ``BRANCH_SWITCH``. Without a scene, ``feasible`` equals
    ``JointChunk.feasible``. With ``scene`` (a ``twin.scene.LaptopScene``), the third condition
    of Step 6.2: ``TABLE_COLLISION`` if a gripper or wrist geom penetrates the table anywhere on
    the joint path (``LaptopScene.table_collision``: kinematics and collision distance only).
    Touching the lid or the base is not a reason: it is the task.
    """
    ok, reasons, _ = _feasibility(actions_tilde, eef_state0, a2j, q0, scene)
    return ok, reasons


def _bounds(lo: Sequence[float], hi: Sequence[float], dim: int, names: str) -> tuple:
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    if lo.shape != (dim,) or hi.shape != (dim,):
        raise ValueError(f"{names} must have {dim} values each, got {lo.shape} and {hi.shape}")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
        raise ValueError(f"{names} must be finite with lower <= upper")
    return lo, hi


def in_demo_range(
    actions_tilde: np.ndarray,
    stats: Mapping[str, Sequence[float]],
    *,
    ctrl_states: np.ndarray | None = None,
) -> bool:
    """Is the probe inside the demonstrations' range ``A_demo``? A placeholder box (check).

    ``stats`` holds one or both of:
    - ``"q01"``, ``"q99"`` (10 values each, the policy's ``action_stats_path``): every action
      channel of every step must lie in ``[q01, q99]``;
    - ``"state_01"``, ``"state_99"`` (7 values each, Ctrl-World's ``data_stat_path``): every
      channel of ``ctrl_states (..., 7)``, the converted EEF states Ctrl-World is conditioned on,
      must lie in ``[state_01, state_99]``; outside it Ctrl-World clips its input.
    The boxes are closed: a value on the boundary is inside.
    """
    a = _check_chunk(actions_tilde)
    checked = False
    inside = True
    for lo_key, hi_key, dim in (("q01", "q99", ACTION_DIM), ("state_01", "state_99", 7)):
        if (lo_key in stats) != (hi_key in stats):
            raise ValueError(f"stats must hold both {lo_key!r} and {hi_key!r}, or neither")
        if lo_key not in stats:
            continue
        lo, hi = _bounds(stats[lo_key], stats[hi_key], dim, f"{lo_key}/{hi_key}")
        if lo_key == "q01":
            values = a
        else:
            if ctrl_states is None:
                raise ValueError("state_01/state_99 need ctrl_states, the converted EEF states")
            values = np.asarray(ctrl_states, dtype=np.float64)
            if values.ndim < 1 or values.shape[-1] != EEF_STATE_DIM:
                raise ValueError(f"ctrl_states must be (..., 7), got {values.shape}")
        checked = True
        inside = inside and bool(np.all((values >= lo) & (values <= hi)))
    if not checked:
        raise ValueError("stats must hold q01/q99 (actions) or state_01/state_99 (EEF states)")
    return inside


# --- direction selection and the whole of Step 6.2 --------------------------------------------


def _decisive_effect(tau: np.ndarray) -> float:
    """``min |tau|`` when every twin sample has the same sign, else 0 (Definition 1)."""
    return max(float(tau.min()), -float(tau.max()), 0.0)


def _select(effects: Sequence[np.ndarray]) -> tuple[int, int]:
    effect_score = np.array([_decisive_effect(tau) for tau in effects])
    i_effect = int(np.argmax(effect_score))
    none_score = np.array([float(np.abs(tau).max()) for tau in effects])
    none_score[i_effect] = np.inf
    return i_effect, int(np.argmin(none_score))


def select_directions(
    a: np.ndarray,
    twin_effect_fn: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The twin's two probe directions among ``candidates (M, 3 n_basis)``, ``M >= 2`` (Step 6.2).

    ``twin_effect_fn(a, c)`` returns the twin's effect ``tau_S`` of the probe in direction ``c``,
    a scalar or one value per twin sample. Following Definition 1:
    - ``c_effect`` maximises the sign-consistent effect size, ``min |tau_S|`` if all samples
      share a sign, else 0;
    - ``c_none`` minimises ``max |tau_S|``, among the other candidates.
    With one twin sample these are the largest and the smallest ``|tau_S|``. Ties go to the
    earlier candidate.
    """
    cands = np.asarray(candidates, dtype=np.float64)
    cands = _check_candidates(cands, cands.shape[-1] if cands.ndim == 2 else 0, 2)
    effects = [_effect_array(twin_effect_fn(a, c)) for c in cands]
    i_effect, i_none = _select(effects)
    return cands[i_effect].copy(), cands[i_none].copy()


def propose_probes(
    actions: np.ndarray,
    eef_state0: np.ndarray,
    q0: np.ndarray,
    a2j: ActionsToJoints,
    *,
    eps_m: float,
    twin_probe_effect: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    basis: np.ndarray | None = None,
    candidates: np.ndarray | None = None,
    stats: Mapping[str, Sequence[float]] | None = None,
    scene: object | None = None,
) -> ProbePlan:
    """All of Step 6.2 for one candidate: admissibility of ``a``, probes, the twin's two directions.

    1. ``a`` must be admissible: valid, in ``A_feas(q0)`` (with ``scene``, also no table
       collision, ``TABLE_COLLISION``) and (if ``stats`` is given) in ``A_demo``; otherwise no
       probe, with ``ACTION_INVALID``, ``ACTION_INFEASIBLE`` or ``ACTION_OUTSIDE_DEMO_RANGE``.
    2. For each candidate direction (default ``axis_directions``), the probe of size ``eps_m``;
       probes outside ``A_feas(q0) ∩ A_demo`` are dropped and listed in ``rejected``. If none is
       left, ``a`` is within ``eps_m`` of the boundary: no probe, ``NO_ADMISSIBLE_PROBE``.
    3. ``twin_probe_effect(a, a_tilde)`` (the twin's ``tau_S``) is evaluated on the admissible
       probes only, and ``select_directions`` picks the effect and the no-effect direction. With
       a single admissible probe, it is returned alone, with role ``ROLE_EFFECT``.
    """
    a = _check_chunk(actions)
    s0 = _check_state(eef_state0)
    B = smooth_basis(a.shape[0]) if basis is None else _check_basis(basis, a.shape[0])
    size = 3 * B.shape[1]
    cands = axis_directions(B.shape[1]) if candidates is None else candidates
    cands = _check_candidates(cands, size, 1)
    eps = _check_eps(eps_m)
    checked = stats is not None

    def plan(probes=(), reason=None, rejected=()):
        return ProbePlan(tuple(probes), reason, tuple(rejected), len(cands), checked)

    def admissibility(actions_x: np.ndarray) -> list[str]:
        _, reasons, chunk = _feasibility(actions_x, s0, a2j, q0, scene)
        if checked and chunk is not None:
            if not in_demo_range(actions_x, stats, ctrl_states=chunk.eef.ctrl_states):
                reasons.append(OUTSIDE_DEMO_RANGE)
        return reasons

    reasons = admissibility(a)
    if reasons and reasons[0].startswith(INVALID_ACTION):
        return plan(reason=NoProbeReason.ACTION_INVALID)
    if set(reasons) - {OUTSIDE_DEMO_RANGE}:
        return plan(reason=NoProbeReason.ACTION_INFEASIBLE)
    if reasons:
        return plan(reason=NoProbeReason.ACTION_OUTSIDE_DEMO_RANGE)

    admissible: list[tuple[int, np.ndarray]] = []
    rejected: list[tuple[int, tuple[str, ...]]] = []
    for k, c in enumerate(cands):
        a_tilde = make_probe(a, s0, B, c, eps, a2j.adapter)
        why = admissibility(a_tilde)
        if why:
            rejected.append((k, tuple(why)))
        else:
            admissible.append((k, a_tilde))
    if not admissible:
        return plan(reason=NoProbeReason.NO_ADMISSIBLE_PROBE, rejected=rejected)

    effects = [_effect_array(twin_probe_effect(a, a_tilde)) for _, a_tilde in admissible]
    if len(admissible) == 1:
        picks = [(0, ROLE_EFFECT)]
    else:
        i_effect, i_none = _select(effects)
        picks = [(i_effect, ROLE_EFFECT), (i_none, ROLE_NONE)]
    probes = [
        Probe(cands[admissible[i][0]].copy(), admissible[i][1], role, effects[i])
        for i, role in picks
    ]
    return plan(probes=probes, rejected=rejected)


def candidate_s_w(s_w: Sequence[float], roles: Sequence[str] | None = None) -> float:
    """One ``s_W`` per candidate from its ``J`` probes, for ``verdict.probe_weight`` (O8).

    The default rule of 26 Nov: the ``s_W`` of the probe in the twin's large-effect direction
    (role ``ROLE_EFFECT``); when no probe has that role, or ``roles`` is not given, the max over
    the probes.
    """
    values = [float(v) for v in s_w]
    if not values or any(math.isnan(v) or v < 0.0 for v in values):
        raise ValueError(f"s_w must be a non-empty list of values >= 0, got {s_w!r}")
    if roles is None:
        return max(values)
    roles = list(roles)
    if len(roles) != len(values):
        raise ValueError(f"{len(values)} s_W values but {len(roles)} roles")
    unknown = set(roles) - {ROLE_EFFECT, ROLE_NONE}
    if unknown or roles.count(ROLE_EFFECT) > 1:
        raise ValueError(f"roles must be {ROLE_EFFECT!r} (at most once) or {ROLE_NONE!r}: {roles}")
    if ROLE_EFFECT in roles:
        return values[roles.index(ROLE_EFFECT)]
    return max(values)
