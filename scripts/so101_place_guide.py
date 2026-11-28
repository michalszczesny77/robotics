import argparse
import sys
import time

import cv2

from robotics.envs.so101 import perception as P
from robotics.envs.so101.calibration import open_camera_stream
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.place_guide import annotate
from robotics.envs.so101.task_gen import load_eval_layouts
from robotics.envs.so101.twin import So101Twin

HELP_TEXT = "keys 1-5 layout, q quit"


def parse_args():
    p = argparse.ArgumentParser(
        description="Top-camera guide for placing the objects of an eval layout (arm not used)"
    )
    p.add_argument("--layout", default="1", help="layout number 1-5 or name")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--image", help="offline image instead of the live camera")
    p.add_argument("--save", help="write the annotated image here and exit")
    return p.parse_args()


def pick_layout(layouts, key):
    if key.isdigit() and 1 <= int(key) <= len(layouts):
        return int(key) - 1
    for i, (name, _) in enumerate(layouts):
        if name == key or name.startswith(key):
            return i
    sys.exit(f"unknown layout {key!r}, options: {[n for n, _ in layouts]}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cam = P.load_camera(cfg)
    table_z = float(cfg["twin"]["table_z"])
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), table_z)
    joints = P.home_joints_dict(twin)
    layouts = load_eval_layouts()
    idx = pick_layout(layouts, args.layout)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"could not read {args.image}")
        frame = P.undistort_image(frame, cam)
        name, layout = layouts[idx]
        det = P.detect_scene(frame, cam, twin, joints, table_z)
        out, rows, _ = annotate(frame, det, layout, name, cam, table_z, help_text=HELP_TEXT)
        for obj, text, _ok in rows:
            print(f"{obj}: {text}")
        if args.save:
            cv2.imwrite(args.save, out)
        else:
            cv2.imshow("so101 place guide", out)
            cv2.waitKey(0)
        return

    stream = open_camera_stream(cfg, "top").start()
    last_print = 0.0
    try:
        while True:
            frame, _ts = stream.latest()
            if frame is None:
                time.sleep(0.05)
                continue
            frame = P.live_frame_to_bgr(frame, cam)
            name, layout = layouts[idx]
            det = P.detect_scene(frame, cam, twin, joints, table_z)
            out, rows, all_ok = annotate(
                frame, det, layout, name, cam, table_z, help_text=HELP_TEXT
            )
            cv2.imshow("so101 place guide", out)
            if time.monotonic() - last_print > 2.0:
                print(
                    name,
                    " | ".join(f"{o}: {t}" for o, t, _ in rows),
                    "| ALL PLACED" if all_ok else "",
                )
                last_print = time.monotonic()
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("0") + len(layouts):
                idx = key - ord("1")
            if args.save:
                cv2.imwrite(args.save, out)
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
