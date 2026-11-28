import math
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101.expert import ROLL_GRASP_LIMIT_RAD, Expert
from robotics.envs.so101.expert_policy import ExpertPolicy, layout_from_scene
from robotics.envs.so101.policy_runner import run_sim
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import load_eval_layouts, scene_vector
from robotics.envs.so101.task_scene import TaskLayout

NEAR_AXIS_CUBE = (0.251, 0.005)
X_XY = (0.24, 0.12)
MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml"
needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)


def _layout(name):
    return dict(load_eval_layouts())[name]


def _expert(layout):
    env = TaskEnv()
    env.reset(layout)
    return env, Expert(env)


def test_layout_from_scene_roundtrip():
    layout = _layout("L1_blocked_far_cube")
    rebuilt = layout_from_scene(scene_vector(layout))
    assert np.allclose(scene_vector(rebuilt), scene_vector(layout))


@needs_model
def test_expert_policy_succeeds_in_run_sim():
    outcome = run_sim(ExpertPolicy(), _layout("L1_blocked_far_cube"))
    assert outcome["success"], outcome["reason"]
    assert outcome["returned_home"]


@needs_model
@pytest.mark.parametrize("yaw", [-0.065, 0.0, 0.4, 0.8, -math.pi / 4])
def test_grasp_face_keeps_wrist_roll_near_home(yaw):
    layout = TaskLayout(cube_xy=NEAR_AXIS_CUBE, cube_yaw=yaw, x_xy=X_XY, cylinder_present=False)
    env, expert = _expert(layout)
    assert expert.status == "active"
    assert abs(expert.q_grasp[4] - env.home_ctrl[4]) <= ROLL_GRASP_LIMIT_RAD


@needs_model
def test_travel_stays_high_until_over_target():
    # Lab 2026-11-27: yaw -0.065 flipped the wrist 180 deg on the real arm, and a joint-space
    # approach to a far cube went down to the table 10 cm short of it.
    layout = TaskLayout(cube_xy=NEAR_AXIS_CUBE, cube_yaw=-0.065, x_xy=X_XY, cylinder_present=False)
    env = TaskEnv()
    env.reset(layout)
    site = env.model.site("gripperframe").id
    policy = ExpertPolicy()
    scene = scene_vector(layout)
    max_roll = 0.0
    for _ in range(400):
        env.step(env.real_to_model(policy.act(env.joints_deg(), scene)))
        max_roll = max(max_roll, abs(float(env.data.qpos[4]) - float(env.home_ctrl[4])))
        phase = policy.expert.phase
        target = {"reach": layout.cube_xy, "descend": layout.cube_xy, "carry": layout.x_xy}
        if phase in target:
            pos = env.data.site_xpos[site]
            if np.linalg.norm(pos[:2] - np.asarray(target[phase])) > 0.025:
                assert pos[2] - layout.table_z >= 0.08, (phase, pos)
        if env.finished():
            break
    assert env.finished()
    assert max_roll <= math.radians(50.5)


@needs_model
def test_unreachable_x_is_refused_without_moving():
    layout = TaskLayout(cube_xy=(0.22, 0.05), x_xy=(0.40, 0.12), cylinder_present=False)
    policy = ExpertPolicy()
    outcome = run_sim(policy, layout, max_steps=60)
    assert policy.status == "refused_x_reach"
    assert outcome["max_motion_deg"] < 2.0


@needs_model
def test_empty_grasp_gives_up_and_returns_home():
    # The perceived cube is not there: the closed gripper reads empty, so the expert retries and
    # then goes home instead of carrying nothing to the X.
    perceived = TaskLayout(cube_xy=(0.22, 0.05), x_xy=(0.18, 0.18), cylinder_present=False)
    env = TaskEnv()
    env.reset(TaskLayout(x_xy=perceived.x_xy, cube_present=False, cylinder_present=False))
    policy = ExpertPolicy()
    scene = scene_vector(perceived)
    for _ in range(900):
        env.step(env.real_to_model(policy.act(env.joints_deg(), scene)))
    assert policy.status == "gave_up"
    assert policy.expert.attempts == 3
    assert env.at_home()
