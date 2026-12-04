"""Per-env twin session (milestone T7), driven chunk by chunk with Ctrl-World's actions.

The chain per chunk: actions -> checks -> EEF targets -> IK (``ActionsToJoints``: the commanded
joints q_cmd) -> the controller model (``twin.controller.ControllerModel``: the predicted actual
joints q_hat; WP 3.4 + 6.2) -> the scene (``twin.scene.LaptopScene.step_chunk(q_hat, ...)``).
``controller=None`` skips the controller stage (q_hat = q_cmd), which is bit for bit the same as
M0 with d = 0. Kinematics-only mode (``scene=None``) already gives the reachability statistic of
guide section 3 (share of chunks where IK fails, hits a limit, exceeds joint speed or flips
branch). Rendering and comparison come with T4 and the comparison step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from twin.actions import ActionsToJoints, JointChunk
from twin.controller import ControllerModel
from twin.scene import ChunkRollout, LaptopScene, SceneState


@dataclass
class ChunkResult:
    joints: JointChunk  # q_cmd: the commanded joints of the chunk (IK)
    rollout: ChunkRollout | None = None  # None in kinematics-only mode
    renders: dict[str, np.ndarray] = field(default_factory=dict)  # per physical camera (T4)
    q_hat: np.ndarray | None = None  # (H, 6) the controller's output; q_cmd without a controller


class TwinSession:
    """One env's twin: ``reset`` at the episode start, then ``step_chunk`` per action chunk.

    ``controller`` (optional) is the stage between the commanded joints and the scene; it is
    reset with the episode's ``q0`` and carries its state across chunks. Its fitted parameters
    come from ``configs/twin_controller.json``:
    ``ControllerModel.from_params(load_controller_params())``.
    """

    def __init__(
        self,
        actions_to_joints: ActionsToJoints,
        scene: LaptopScene | None = None,
        controller: ControllerModel | None = None,
    ):
        self.a2j = actions_to_joints
        self.scene = scene
        self.controller = controller
        self.eef_state: np.ndarray | None = None
        self.q: np.ndarray | None = None
        self.history: list[ChunkResult] = []

    def reset(
        self, eef_state: np.ndarray, q0: np.ndarray, scene_state: SceneState | None = None
    ) -> None:
        """Start an episode: tracked EEF state (frame W, as in the env) and initial joints.

        ``q0`` comes from the dataset joints or twin.ik.initial_configuration; ``scene_state``
        from the cached initialiser fit (T5). The controller (if any) starts at ``q0``.
        """
        self.eef_state = np.asarray(eef_state, dtype=np.float64).copy()
        self.q = np.asarray(q0, dtype=np.float64).copy()
        self.history = []
        if self.controller is not None:
            self.controller.reset(self.q)
        if self.scene is not None:
            state = scene_state if scene_state is not None else SceneState(q=self.q.copy())
            self.scene.reset(state)

    def step_chunk(self, actions: np.ndarray) -> ChunkResult:
        """actions -> q_cmd (IK) -> q_hat (controller) -> the scene; the IK seed stays on q_cmd."""
        if self.eef_state is None or self.q is None:
            raise RuntimeError("call reset() first")
        joints = self.a2j.step_chunk(self.eef_state, actions, self.q)
        q_hat = joints.q if self.controller is None else self.controller.step(joints.q)
        rollout = None
        if self.scene is not None:
            rollout = self.scene.step_chunk(q_hat, joints.gripper)
        result = ChunkResult(joints=joints, rollout=rollout, q_hat=q_hat)
        self.history.append(result)
        self.eef_state = joints.next_state
        self.q = joints.q[-1].copy()
        return result

    def reachability_summary(self) -> dict[str, float]:
        """Fractions of chunks so far with each IK feasibility problem."""
        n = max(len(self.history), 1)
        ik = [r.joints.ik for r in self.history]
        return {
            "chunks": float(len(self.history)),
            "ik_failed": sum(not k.converged.all() for k in ik) / n,
            "at_limit": sum(bool(k.at_limit.any()) for k in ik) / n,
            "speed_violation": sum(bool(k.speed_violation.any()) for k in ik) / n,
            "branch_switch": sum(bool(k.branch_switch.any()) for k in ik) / n,
            "action_warnings": sum(bool(r.joints.action_check.warnings) for r in self.history) / n,
        }
