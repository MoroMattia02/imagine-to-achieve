"""WP 3.4 + 6.2, Part C: the controller stage in the session (``wp34_62_spec.md`` section 3, C6).

The chain is actions -> ``ActionsToJoints`` (q_cmd) -> ``ControllerModel`` (q_hat) ->
``LaptopScene.step_chunk(q_hat, ...)``. C6 (fixed before the first run): ``controller=None``, or
M0 with d = 0, is bitwise equal to the current session (the direct path ``ActionsToJoints`` ->
``LaptopScene``); with d = 6 the scene's arm lags the commands by exactly 6 frames in free space.

Free space: two policy chunks that move the TCP 6.4 cm each along the tool x axis (horizontal: the
tool points down), from the scripted close's start, 239 mm above the table and above the lid's
top edge (187 mm); the test checks that nothing touches the lid or the table.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("torch")

from twin import controller as tc  # noqa: E402
from twin import scene as ts  # noqa: E402
from twin.actions import ActionsToJoints, identity_actions  # noqa: E402
from twin.robot import fk  # noqa: E402
from twin.session import TwinSession  # noqa: E402
from twin.transforms import so3_log  # noqa: E402

N_CHUNKS = 2


@pytest.fixture(scope="module")
def cfg():
    return ts.load_scene_config()


@pytest.fixture(scope="module")
def close(cfg):
    return ts.scripted_close(cfg)


def _actions():
    a = identity_actions(32, gripper=1.0)
    a[:, 0] = 0.002  # m per policy step along the tool x axis
    return a


def _start(close):
    q0 = close.reset_state.q.copy()
    T = fk(q0)
    return np.r_[T[:3, 3], so3_log(T[:3, :3]), 1.0], q0


def _run_session(cfg, close, controller):
    session = TwinSession(ActionsToJoints(), ts.LaptopScene(cfg), controller=controller)
    eef, q0 = _start(close)
    session.reset(eef, q0, close.reset_state)
    return [session.step_chunk(_actions()) for _ in range(N_CHUNKS)]


def _run_direct(cfg, close):
    """The path without a controller stage, written out: the current session's chain."""
    a2j, scene = ActionsToJoints(), ts.LaptopScene(cfg)
    eef, q = _start(close)
    scene.reset(close.reset_state)
    out = []
    for _ in range(N_CHUNKS):
        joints = a2j.step_chunk(eef, _actions(), q)
        out.append((joints, scene.step_chunk(joints.q, joints.gripper)))
        eef, q = joints.next_state, joints.q[-1].copy()
    return out


def _free_space(results):
    for r in results:
        assert not r.rollout.contact_finger_lid.any() and not r.rollout.finger_table_contact.any()


def test_c6_no_controller_and_m0_d0_equal_the_current_path(cfg, close):
    direct = _run_direct(cfg, close)
    none = _run_session(cfg, close, None)
    m0 = _run_session(cfg, close, tc.ControllerModel(0, 1.0))
    _free_space(none)
    for (joints, rollout), a, b in zip(direct, none, m0, strict=True):
        for r in (a, b):
            assert np.array_equal(r.joints.q, joints.q)
            assert np.array_equal(r.q_hat, joints.q)
            assert np.array_equal(r.rollout.qpos, rollout.qpos)
            assert np.array_equal(r.rollout.qvel, rollout.qvel)


def test_c6_delay_6_lags_the_scene_arm_by_exactly_6_frames(cfg, close):
    res = _run_session(cfg, close, tc.ControllerModel(6, 1.0))
    _free_space(res)
    q_cmd = np.vstack([r.joints.q for r in res])  # frames 1..128
    q_hat = np.vstack([r.q_hat for r in res])
    q0 = close.reset_state.q
    # the targets the scene receives: q0 for frames 1..6, then the command of frame t - 6
    assert np.array_equal(q_hat[:6], np.tile(q0, (6, 1)))
    assert np.array_equal(q_hat[6:], q_cmd[:-6])
    # the scene's arm follows them: the integer shift that best matches the commands is 6
    scene = ts.LaptopScene(cfg)
    arm = np.vstack([r.rollout.qpos[:, scene._arm_q] for r in res])
    t = np.arange(11, len(q_cmd))  # frames 12..128 (index t is frame t + 1)
    err = np.array([np.abs(arm[t] - q_cmd[t - k]).max() for k in range(11)])
    print("\nC6: max joint error per shift 0..10 (rad):", np.array2string(err, precision=6))
    assert int(np.argmin(err)) == 6
    assert err[6] < 0.5 * min(err[5], err[7])
