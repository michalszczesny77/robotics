import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from robotics.envs.so101 import perception
from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.calibration import open_camera_stream
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.sim2real_log import ask, summarize_cam_vs_touch, touch_prompt
from robotics.envs.so101.twin import So101Twin

REPO = Path(__file__).resolve().parents[1]
FRAMES_PER_SAMPLE = 8


def parse_args():
    p = argparse.ArgumentParser(description="Compare top-camera detections with hand touches")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--port", default=None)
    p.add_argument("--session", default=None, help="session name (default: timestamp)")
    return p.parse_args()


def grab_frames(stream, count=FRAMES_PER_SAMPLE, timeout_s=10.0):
    frames = []
    last_stamp = 0.0
    deadline = time.monotonic() + timeout_s
    while len(frames) < count and time.monotonic() < deadline:
        frame, stamp = stream.latest()
        if frame is not None and stamp != last_stamp:
            frames.append(frame.copy())
            last_stamp = stamp
        time.sleep(0.02)
    return frames


def touch_record(result):
    if result is None:
        return None
    xyz, joints = result
    return {"xy": [float(xyz[0]), float(xyz[1])], "joints": joints}


def print_errors(det, touches):
    for kind, touch in touches.items():
        if touch is None:
            continue
        d = det[kind]
        if not d["present"]:
            tx, ty = touch["xy"][0] * 100, touch["xy"][1] * 100
            print(f"{kind} MISS (not detected) touch ({tx:.1f},{ty:.1f})")
            continue
        err = math.hypot(d["xy"][0] - touch["xy"][0], d["xy"][1] - touch["xy"][1]) * 100
        print(
            f"{kind} cam ({d['xy'][0] * 100:.1f},{d['xy'][1] * 100:.1f}) "
            f"touch ({touch['xy'][0] * 100:.1f},{touch['xy'][1] * 100:.1f}) err {err:.1f} cm"
        )


def print_summary(records):
    summary = summarize_cam_vs_touch(records)
    print(f"\n=== Summary ({len(records)} samples) ===")
    for kind, s in summary["per_kind"].items():
        bx, by = s["bias_cm"]
        print(
            f"{kind}: n={s['count']} mean {s['mean_cm']:.2f} cm max {s['max_cm']:.2f} cm "
            f"bias ({bx:+.2f},{by:+.2f}) cm"
        )
    print("Error vs distance from base:")
    for (lo, hi), s in summary["by_distance"].items():
        mean = "-" if s["mean_cm"] is None else f"{s['mean_cm']:.2f} cm"
        print(f"  {lo}-{hi} cm: n={s['count']} mean {mean}")
    for index, kind in summary["misses"]:
        print(f"MISS sample {index + 1}: {kind} present but not detected")


def run_sample(index, arm, stream, twin, cam, cfg, session_dir, prev_x):
    tip_offset = cfg["twin"].get("tip_offset_m")
    table_z = float(cfg["twin"]["table_z"])
    prompts = (
        "Place cube (and cylinder) anywhere, X taped somewhere, Enter (q = quit): ",
        "Move the arm to REST, hands out of camera view, Enter to grab frames: ",
    )
    for prompt in prompts:
        if ask(prompt).lower() == "q":
            sys.exit("Quit.")
    frames = grab_frames(stream)
    if not frames:
        print("No camera frames, retry.")
        return None
    image_dir = session_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, rgb in enumerate(frames):
        path = image_dir / f"s{index:03d}_f{i}.png"
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        paths.append(str(path.relative_to(session_dir)))
    bgr_frames = [perception.live_frame_to_bgr(rgb, cam) for rgb in frames]
    det = perception.detect_from_frames(
        bgr_frames, cam, twin, perception.home_joints_dict(twin), table_z
    )
    print("Touch with the closed gripper tip (s = skip).")
    touches = {
        "cube": touch_record(
            touch_prompt(
                arm, twin, tip_offset, "Cube TOP centre, Enter (s = skip): ", with_joints=True
            )
        ),
        "cylinder": touch_record(
            touch_prompt(
                arm, twin, tip_offset, "Cylinder TOP centre, Enter (s = skip): ", with_joints=True
            )
        ),
    }
    x_touch = touch_prompt(
        arm,
        twin,
        tip_offset,
        "X centre, Enter (s = X not moved, reuse previous): ",
        with_joints=True,
    )
    x_reused = x_touch is None and prev_x is not None
    touches["x"] = prev_x if x_reused else touch_record(x_touch)
    record = {
        "index": index,
        "time": datetime.now().isoformat(timespec="seconds"),
        "images": paths,
        "detections": det,
        "touches": touches,
        "x_reused": x_reused,
    }
    print_errors(det, touches)
    return record


def main():
    args = parse_args()
    cfg = load_config(args.config)
    cam = perception.load_camera(cfg)
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    session = args.session or datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = REPO / "outputs" / "cam_vs_touch" / session
    session_dir.mkdir(parents=True, exist_ok=True)
    jsonl = session_dir / "samples.jsonl"
    records = []
    if jsonl.exists():
        records = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    prev_x = next((r["touches"]["x"] for r in reversed(records) if r["touches"]["x"]), None)

    port = args.port or cfg["arm"].get("port")
    if not port or port == "auto":
        ports = find_arm_ports()
        if not ports:
            sys.exit("No arm serial port found. Plug in the arm or pass --port.")
        port = ports[0]
    arm = So101Arm(port)
    arm.connect()
    stream = open_camera_stream(cfg, "top").start()
    try:
        if any(read_torque_enabled(arm).values()):
            print("Torque is ON. Support the arm by hand: it will drop when torque is disabled.")
            if ask("Disable torque? [y/N]: ").lower() != "y":
                sys.exit("Torque left on, touches need a hand-guided arm.")
            arm.disable_torque()
        print(f"Session {session}, writing {jsonl}")
        try:
            while True:
                record = run_sample(
                    len(records) + 1, arm, stream, twin, cam, cfg, session_dir, prev_x
                )
                if record is None:
                    continue
                with jsonl.open("a") as f:
                    f.write(json.dumps(record) + "\n")
                records.append(record)
                prev_x = record["touches"]["x"] or prev_x
        except SystemExit as exc:
            print(exc)
    finally:
        stream.stop()
        arm.disconnect()
    print_summary(records)


if __name__ == "__main__":
    main()
