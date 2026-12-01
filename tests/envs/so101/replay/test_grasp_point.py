import mujoco
import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.perception import CUBE_SIDE
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_scene import TaskLayout

from .fixtures import CAM_VS_TOUCH, dist, require

MAX_MEAN_ERROR_M = 0.006
MAX_SAMPLE_ERROR_M = 0.008
MAX_Z_ERROR_M = 0.015


def _planned_grasp_point(twin, grasp_point_m, cube, joints_real):
    env = TaskEnv(twin, grasp_point_m)
    env.reset(
        TaskLayout(
            cube_xy=cube["xy"], cube_yaw=cube["yaw"], x_xy=(0.30, 0.05), cylinder_present=False
        )
    )
    env.data.qpos[:6] = env.real_to_model(np.array([joints_real[j] for j in JOINTS]))
    mujoco.mj_kinematics(env.model, env.data)
    return env.kin.grasp_point()


@pytest.fixture(scope="module")
def errors(cfg, twin, top_detection, top_samples, table_z):
    require(CAM_VS_TOUCH / "d2" / "samples.jsonl")
    grasp_point_m = cfg["twin"].get("grasp_point_m")
    assert grasp_point_m is not None, "twin.grasp_point_m missing from the local config"
    out = {}
    for index, sample in top_samples("d2").items():
        cube = top_detection("d2", index)["cube"]
        assert cube["present"], f"d2 sample {index}: cube not detected"
        point = _planned_grasp_point(twin, grasp_point_m, cube, sample["touches"]["cube"]["joints"])
        out[index] = (dist(point[:2], cube["xy"]), float(point[2]) - (table_z + CUBE_SIDE / 2))
    return out


@pytest.mark.parametrize("index", (1, 2, 3))
def test_grasp_point_at_taught_joints_is_on_the_detected_cube(index, errors):
    xy_error, z_error = errors[index]
    assert xy_error < MAX_SAMPLE_ERROR_M, f"d2 sample {index}: {1000 * xy_error:.1f} mm in xy"
    assert abs(z_error) < MAX_Z_ERROR_M, f"d2 sample {index}: {1000 * z_error:+.1f} mm in z"


def test_grasp_point_mean_xy_error_within_6mm(errors):
    mean = float(np.mean([e[0] for e in errors.values()]))
    assert mean < MAX_MEAN_ERROR_M, (
        f"mean {1000 * mean:.1f} mm, per sample {[round(1000 * e[0], 1) for e in errors.values()]}"
    )
