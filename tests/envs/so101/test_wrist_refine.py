import math
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robotics.envs.so101.calibration import model_camera_pose
from robotics.envs.so101.config import load_config
from robotics.envs.so101.task_scene import TaskLayout, build_task_scene_xml
from robotics.envs.so101.twin import So101Twin
from robotics.envs.so101.wrist_refine import refine_cube, wrist_camera_world

W, H, FOVY = 640, 480, 61.0
HOVER = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 90.0,
    "wrist_roll": -94.0,
    "gripper": -23.0,
}


def _ray_hit(T_world_cam, K, u, v, z):
    ray = T_world_cam[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    t = (z - T_world_cam[2, 3]) / ray[2]
    return T_world_cam[:2, 3] + t * ray[:2]


def _render(twin, joints, layout):
    model_dir = Path(twin_cfg()["model_path"]).parent
    path = model_dir / f"_wrist_refine_test_{os.getpid()}.xml"
    path.write_text(build_task_scene_xml(layout))
    try:
        model = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink(missing_ok=True)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    twin.set_joints_deg(joints)
    for name in joints:
        data.qpos[model.joint(name).qposadr[0]] = twin.data.qpos[twin.model.joint(name).qposadr[0]]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=H, width=W)
    renderer.update_scene(data, camera="wrist_cam")
    rgb = renderer.render().copy()
    renderer.close()
    return rgb


def twin_cfg():
    return load_config(use_local=False)["twin"]


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml").exists(),
    reason="run scripts/so101_fetch_model.py to download the model",
)
@pytest.mark.parametrize("yaw_deg", [17.0, 62.0])
def test_refine_cube_on_wrist_render(yaw_deg):
    t = twin_cfg()
    table_z = 0.0091
    twin = So101Twin(t["model_path"], t.get("joint_map"), table_z)
    f = (H / 2) / math.tan(math.radians(FOVY) / 2)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    twin.set_joints_deg(HOVER)
    cam = {
        "K": K,
        "dist": np.zeros(5),
        "size": (W, H),
        "T_parent_camera": model_camera_pose(twin, "wrist_cam", "gripper"),
        "parent": "gripper",
    }
    xy = _ray_hit(wrist_camera_world(twin, HOVER, cam), K, W / 2, 0.4 * H, table_z + 0.015)
    layout = TaskLayout(
        table_z=table_z,
        cube_xy=(float(xy[0]), float(xy[1])),
        cube_yaw=math.radians(yaw_deg),
        cylinder_present=False,
        x_xy=(0.0, -0.4),
    )
    rgb = _render(twin, HOVER, layout)
    res = refine_cube(rgb, HOVER, {"twin": {"table_z": table_z}}, twin, cam=cam)
    assert res is not None
    err_mm = 1000 * math.dist(res["xy"], xy)
    yaw_err = (math.degrees(res["yaw"]) - yaw_deg + 45) % 90 - 45
    assert res["score"] > 0.85
    assert err_mm < 3.0, err_mm
    assert abs(yaw_err) < 3.0, yaw_err
