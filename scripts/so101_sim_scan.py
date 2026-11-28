"""Synthetic scan for a dry run without hardware: SO-101 + boxes in MuJoCo, wrist camera renders.
Writes the same layout as so101_scan.py plus ground-truth depth and ground-truth objects. Run:
uv run python scripts/so101_sim_scan.py --name sim01 [--frames 60]
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from robotics.envs.so101.calibration import MJ_TO_CV_CAMERA, invert, make_T, resolve_path
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.twin import So101Twin

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"
SIZE = (640, 480)
BOXES = [  # name, centre xy (m), half size xyz (m), yaw (deg), rgba
    ("klocek", (0.24, -0.08), (0.02, 0.02, 0.025), 20, "0.9 0.2 0.2 1"),
    ("pudelko", (0.27, 0.09), (0.04, 0.03, 0.02), -10, "0.2 0.4 0.9 1"),
    ("przeszkoda", (0.20, 0.01), (0.015, 0.015, 0.04), 0, "0.2 0.8 0.3 1"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic wrist-camera scan in MuJoCo")
    parser.add_argument("--name", default="sim01")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    return parser.parse_args()


def scene_xml(robot_xml: Path) -> Path:
    bodies = []
    for name, (x, y), (sx, sy, sz), yaw, rgba in BOXES:
        q = (np.cos(np.radians(yaw) / 2), np.sin(np.radians(yaw) / 2))
        bodies.append(
            f'<body name="{name}" pos="{x} {y} {sz}" quat="{q[0]:.5f} 0 0 {q[1]:.5f}">'
            f'<geom type="box" size="{sx} {sy} {sz}" rgba="{rgba}"/></body>'
        )
    xml = f"""<mujoco model="sim_scan">
  <include file="{robot_xml.name}"/>
  <visual><headlight diffuse="0.7 0.7 0.7" ambient="0.3 0.3 0.3"/></visual>
  <asset>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.75 0.65 0.5" mark="random"
      random="0.3" markrgb="0.55 0.45 0.35" width="512" height="512"/>
    <material name="wood" texture="wood" texrepeat="4 4"/>
  </asset>
  <worldbody>
    <light pos="0.2 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="1 1 0.05" material="wood"/>
    {"".join(bodies)}
  </worldbody>
</mujoco>"""
    path = robot_xml.parent / "_sim_scan_scene.xml"
    path.write_text(xml)
    return path


def look_score(model, data, cam_id):
    # Camera must look down at the object area from 0.12-0.35 m height.
    pos = data.cam_xpos[cam_id]
    forward = -data.cam_xmat[cam_id].reshape(3, 3)[:, 2]
    if pos[2] < 0.12 or pos[2] > 0.35 or forward[2] > -0.4:
        return None
    t = -pos[2] / forward[2]
    hit = pos + t * forward
    if not (0.13 < hit[0] < 0.33 and -0.14 < hit[1] < 0.15):
        return None
    return float(np.arctan2(pos[1], pos[0]))


def sample_poses(twin, model, data, cam_id, n, rng):
    ranges = twin.model_ranges_deg()
    poses = []
    tries = 0
    while len(poses) < n and tries < 200000:
        tries += 1
        joints = {j: float(rng.uniform(*ranges[j])) for j in ranges}
        joints["gripper"] = 0.0
        if not twin.is_pose_safe(joints):
            continue
        data.qpos[: model.nq] = 0
        apply_joints(twin, model, data, joints)
        key = look_score(model, data, cam_id)
        if key is not None:
            poses.append((key, joints))
    return [j for _, j in sorted(poses, key=lambda p: p[0])]


def apply_joints(twin, model, data, joints):
    for name, rad in twin.to_model_rad(joints).items():
        data.joint(name).qpos[0] = rad
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)


def intrinsics_from_model(model, cam_id):
    w, h = SIZE
    fy = (h / 2) / np.tan(np.radians(model.cam_fovy[cam_id]) / 2)
    return np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    robot_xml = resolve_path(cfg["twin"]["model_path"]).parent / "so101.xml"
    model = mujoco.MjModel.from_xml_path(str(scene_xml(robot_xml)))
    data = mujoco.MjData(model)
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

    out = SCANS_DIR / args.name
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("wrist", "depth", "calib"):
        (out / sub).mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    poses = sample_poses(twin, model, data, cam_id, args.frames, rng)
    renderer = mujoco.Renderer(model, height=SIZE[1], width=SIZE[0])
    K = intrinsics_from_model(model, cam_id)
    T_gripper_cam = None
    with (out / "frames.jsonl").open("w") as log:
        for i, joints in enumerate(poses):
            apply_joints(twin, model, data, joints)
            T_world_gripper = make_T(data.xmat[gripper_id].reshape(3, 3), data.xpos[gripper_id])
            T_world_cam = make_T(data.cam_xmat[cam_id].reshape(3, 3), data.cam_xpos[cam_id])
            T_gripper_cam = invert(T_world_gripper) @ T_world_cam @ MJ_TO_CV_CAMERA
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            depth = renderer.render()
            cv2.imwrite(str(out / f"wrist/{i:05d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(out / f"depth/{i:05d}.npy", depth.astype(np.float32))
            entry = {
                "i": i,
                "t": float(i),
                "joints_deg": joints,
                "T_world_gripper": T_world_gripper.tolist(),
                "images": {"wrist": {"path": f"wrist/{i:05d}.jpg", "t": float(i)}},
            }
            log.write(json.dumps(entry) + "\n")

    calib = {"camera": "wrist", "image_size": list(SIZE), "K": K.tolist(), "dist": [0.0] * 5}
    (out / "calib/wrist_intrinsics.yaml").write_text(yaml.safe_dump(calib))
    extr = {
        "camera": "wrist",
        "mount": "gripper",
        "parent": "gripper",
        "T_parent_camera": T_gripper_cam.tolist(),
        "T_parent_board": np.eye(4).tolist(),
    }
    (out / "calib/wrist_extrinsics.yaml").write_text(yaml.safe_dump(extr))
    truth = [{"label": n, "xyz_m": [x, y, 2 * s[2]]} for n, (x, y), s, _, _ in BOXES]
    (out / "objects.yaml").write_text(yaml.safe_dump(truth, sort_keys=False))
    print(f"Saved {len(poses)} synthetic frames to {out}")


if __name__ == "__main__":
    main()
