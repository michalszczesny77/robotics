"""Measure object positions by touching them with the gripper tip. Read only.
The arm itself is the ruler: positions come out in the robot base frame (metres).
Close the MuJoCo app first (it owns the serial port). Run:
uv run python scripts/so101_object_touch.py --name scene01 [--port PORT]
"""

import argparse
import sys
from pathlib import Path

import yaml

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.twin import So101Twin, tip_position

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"


def parse_args():
    parser = argparse.ArgumentParser(description="Object positions from gripper-tip touches")
    parser.add_argument("--name", required=True, help="scan name, same as so101_scan.py")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    parser.add_argument("--labels", default=None, help="fixed order, Enter only: r1,r2,r3,r4")
    return parser.parse_args()


def resolve_port(requested):
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found (/dev/tty.usbmodem*). Plug in the arm or pass --port.")
    return ports[0]


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def main():
    args = parse_args()
    cfg = load_config(args.config)
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    out_path = SCANS_DIR / args.name / "objects.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    touches = yaml.safe_load(out_path.read_text()) if out_path.exists() else []

    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        if any(read_torque_enabled(arm).values()):
            print("Torque is ON. Support the arm by hand: it will drop when torque is disabled.")
            if ask("Disable torque? [y/N]: ").lower() != "y":
                sys.exit("Torque left on, touches need a hand-guided arm.")
            arm.disable_torque()
        print("Touch a point with the gripper tip (e.g. top centre, then corners of an object).")
        queue = [s.strip() for s in args.labels.split(",") if s.strip()] if args.labels else []
        while True:
            if queue:
                answer = ask(f"Touch '{queue[0]}' and press Enter (q = finish): ")
                if answer.lower() == "q":
                    break
                label = queue.pop(0)
            else:
                if args.labels:
                    break
                label = ask(f"[{len(touches)} points] label (e.g. klocek_srodek), q = finish: ")
                if label.lower() == "q":
                    break
                if not label:
                    continue
            joints = arm.read_positions_deg()
            xyz = tip_position(twin, joints, cfg["twin"].get("tip_offset_m"))
            joints_deg = {k: round(float(v), 2) for k, v in joints.items()}
            touches.append({"label": label, "xyz_m": xyz, "joints_deg": joints_deg})
            print(f"  {label}: x={xyz[0]:+.3f} y={xyz[1]:+.3f} z={xyz[2]:+.3f} m")
    finally:
        arm.disconnect()

    out_path.write_text(yaml.safe_dump(touches, sort_keys=False))
    print(f"Saved {len(touches)} points to {out_path}")


if __name__ == "__main__":
    main()
