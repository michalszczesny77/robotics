import argparse
import datetime
import json
from pathlib import Path

import cv2
import yaml

from robotics.envs.so101.calibration import open_camera_stream
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.perception import (
    detect_from_frames,
    detect_scene,
    home_joints_dict,
    layout_to_objects_yaml,
    load_camera,
    overlay,
    to_layout,
    undistort_image,
)
from robotics.envs.so101.twin import So101Twin

REPO = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="Detect cube, cylinder and X on the table (top camera)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--image", help="offline image path")
    p.add_argument("--camera", action="store_true", help="grab 5 frames from the live top camera")
    p.add_argument("--joints-json", help="joints_deg json file for the arm mask")
    p.add_argument(
        "--out",
        default=None,
        help="output directory (default outputs/perception/<timestamp>)",
    )
    return p.parse_args()


def default_out():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return REPO / "outputs" / "perception" / stamp


def load_joints(path):
    data = json.loads(Path(path).read_text())
    return {k: float(v) for k, v in data.items()}


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cam = load_camera(cfg)
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    table_z = float(cfg["twin"]["table_z"])
    joints = home_joints_dict(twin)
    if args.joints_json:
        joints = load_joints(args.joints_json)

    images = []
    if args.camera:
        stream = open_camera_stream(cfg, "top")
        try:
            for _ in range(5):
                frame = stream.read()
                if frame is not None:
                    images.append(undistort_image(frame, cam))
        finally:
            stream.close()
    elif args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise SystemExit(f"could not read image {args.image}")
        images.append(undistort_image(bgr, cam))
    else:
        raise SystemExit("pass --image or --camera")

    out_dir = Path(args.out) if args.out else default_out()
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(images) == 1:
        det = detect_scene(images[0], cam, twin, joints, table_z)
        ovl = overlay(images[0], det, cam, table_z)
    else:
        det = detect_from_frames(images, cam, twin, joints, table_z)
        ovl = overlay(images[len(images) // 2], det, cam, table_z)

    layout = to_layout(det)
    x_found = layout is not None
    if layout:
        layout_to_objects_yaml(layout, out_dir / "objects.yaml")
    cv2.imwrite(str(out_dir / "overlay.png"), ovl)
    (out_dir / "detections.yaml").write_text(yaml.safe_dump(det, sort_keys=False))
    print(yaml.safe_dump({**det, "x_found": x_found}, sort_keys=False))


if __name__ == "__main__":
    main()
