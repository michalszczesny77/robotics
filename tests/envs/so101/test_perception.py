import math
import os
from pathlib import Path

os.environ["SO101_PERCEPTION_FAST"] = "1"

import pytest

from robotics.envs.so101.config import load_config
from robotics.envs.so101.perception import (
    detect_scene,
    home_joints_dict,
    layout_to_objects_yaml,
    load_camera,
    pixel_to_world_xy,
    render_layout_image,
    verify_camera_projection,
    world_to_pixel,
)
from robotics.envs.so101.policy_runner import load_objects_yaml
from robotics.envs.so101.task_scene import TaskLayout

MODEL = Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml"
CALIB = Path(__file__).resolve().parents[3] / "outputs/calib/top_intrinsics.yaml"

pytestmark = [
    pytest.mark.skipif(not MODEL.exists(), reason="missing so101 model"),
    pytest.mark.skipif(not CALIB.exists(), reason="missing top intrinsics"),
]


@pytest.fixture(scope="module")
def ctx():
    cfg = load_config()
    from robotics.envs.so101.twin import So101Twin

    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    cam = load_camera(cfg)
    table_z = float(cfg["twin"]["table_z"])
    joints = home_joints_dict(twin)
    return {"cfg": cfg, "twin": twin, "cam": cam, "table_z": table_z, "joints": joints}


def test_ray_plane_roundtrip(ctx):
    cam, table_z = ctx["cam"], ctx["table_z"]
    truth = (0.22, 0.08)
    pix = world_to_pixel(truth, table_z + 0.015, cam["K"], cam["T_world_cam"])
    assert pix is not None
    back = pixel_to_world_xy(pix[0], pix[1], cam["K"], cam["T_world_cam"], table_z + 0.015)
    assert back is not None
    assert math.hypot(back[0] - truth[0], back[1] - truth[1]) < 0.002


def test_mujoco_camera_projection(ctx):
    err_px = verify_camera_projection(ctx["cam"], ctx["table_z"])
    # The calibrated lab setup projects the test cube at about 6.0 px; keep a small margin.
    assert err_px < 8.0, f"projection mismatch {err_px:.2f} px"


def test_silhouette_cube_pose(ctx):
    layout = TaskLayout(cube_yaw=math.radians(25), cylinder_present=False)
    img = render_layout_image(layout, ctx["cam"], ctx["table_z"], seed=1, noise=False)
    det = detect_scene(img, ctx["cam"], ctx["twin"], ctx["joints"], ctx["table_z"])
    assert det["cube"]["present"]
    err = math.hypot(
        det["cube"]["xy"][0] - layout.cube_xy[0], det["cube"]["xy"][1] - layout.cube_xy[1]
    )
    assert err < 0.02
    dyaw = abs((det["cube"]["yaw"] - layout.cube_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    assert math.degrees(dyaw) < 28


def test_cylinder_render(ctx):
    layout = TaskLayout(
        cube_present=False,
        cylinder_xy=(0.26, 0.13),
        cylinder_rgb=(0.12, 0.35, 0.92),
    )
    img = render_layout_image(layout, ctx["cam"], ctx["table_z"], seed=11, noise=False)
    det = detect_scene(img, ctx["cam"], ctx["twin"], ctx["joints"], ctx["table_z"])
    assert det["cylinder"]["present"]
    err = math.hypot(
        det["cylinder"]["xy"][0] - layout.cylinder_xy[0],
        det["cylinder"]["xy"][1] - layout.cylinder_xy[1],
    )
    assert err < 0.02


def test_empty_table(ctx):
    layout = TaskLayout(cube_present=False, cylinder_present=False)
    img = render_layout_image(layout, ctx["cam"], ctx["table_z"], seed=2, noise=False)
    det = detect_scene(img, ctx["cam"], ctx["twin"], ctx["joints"], ctx["table_z"])
    assert not det["cube"]["present"]
    assert not det["cylinder"]["present"]


def test_x_detection(ctx):
    layout = TaskLayout(cube_present=False, cylinder_present=False, x_xy=(0.36, 0.18))
    img = render_layout_image(layout, ctx["cam"], ctx["table_z"], seed=3, noise=False)
    det = detect_scene(img, ctx["cam"], ctx["twin"], ctx["joints"], ctx["table_z"])
    assert det["x"]["present"]
    err = math.hypot(det["x"]["xy"][0] - layout.x_xy[0], det["x"]["xy"][1] - layout.x_xy[1])
    assert err < 0.012


def test_objects_yaml_roundtrip(tmp_path, ctx):
    layout = TaskLayout()
    path = tmp_path / "objects.yaml"
    layout_to_objects_yaml(layout, path)
    back = load_objects_yaml(path)
    assert back.cube_present and back.cylinder_present
    assert (
        math.hypot(back.cube_xy[0] - layout.cube_xy[0], back.cube_xy[1] - layout.cube_xy[1]) < 1e-3
    )
    assert math.hypot(back.x_xy[0] - layout.x_xy[0], back.x_xy[1] - layout.x_xy[1]) < 1e-3


def test_drop_cube_on_x_removes_tape_hit_only():
    from robotics.envs.so101.perception import drop_cube_on_x

    on_tape = {"present": True, "xy": (0.2982, 0.0584), "yaw": 1.1, "score": 0.8}
    assert drop_cube_on_x(on_tape, (0.3037, 0.0565))
    assert not on_tape["present"]
    apart = {"present": True, "xy": (0.30, 0.185), "yaw": 0.0, "score": 0.8}
    assert not drop_cube_on_x(apart, (0.3037, 0.0565))
    assert apart["present"]


def test_detect_scene_keeps_cube_placed_on_the_x(monkeypatch):
    import numpy as np

    from robotics.envs.so101 import perception

    cube = {"present": True, "xy": (0.3037, 0.0565), "yaw": 0.0, "score": 0.9}
    x = {"present": True, "xy": (0.3037, 0.0565), "yaw": 0.0, "score": 0.9}
    none = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
    monkeypatch.setattr(perception, "ignore_mask", lambda *a: np.zeros((480, 640), bool))
    monkeypatch.setattr(perception, "arm_mask", lambda *a, **k: np.zeros((480, 640), bool))
    monkeypatch.setattr(perception, "arena_mask", lambda *a: np.ones((480, 640), bool))
    monkeypatch.setattr(perception, "detect_cube_cylinder", lambda *a: (dict(cube), dict(none)))
    monkeypatch.setattr(perception, "detect_x", lambda *a, **k: dict(x))
    cam = {"size": (640, 480)}
    det = perception.detect_scene(np.zeros((480, 640, 3), np.uint8), cam, None, {}, 0.0)
    assert det["cube"]["present"]
