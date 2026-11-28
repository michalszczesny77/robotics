"""Measure the real table height in model z by touching it with the gripper tip. Read only.
Close the MuJoCo app first (it owns the serial port). Run:
uv run python scripts/so101_table_touch.py [--port PORT] [--config PATH]
"""

import argparse
import json
import sys
from pathlib import Path

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.table_touch import (
    MAX_SPREAD_M,
    MIN_TOUCHES,
    summarize_touches,
    write_table_z,
)
from robotics.envs.so101.twin import So101Twin

TOUCH_LOG = Path(__file__).resolve().parents[1] / "outputs/calib/table_touches.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(description="Empirical table height from gripper touches")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    return parser.parse_args()


def resolve_port(requested):
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found. Plug in the arm or pass --port.")
    return ports[0]


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def release_torque_if_confirmed(arm):
    if not any(read_torque_enabled(arm).values()):
        return
    print("Torque is ON. Support the arm by hand: it will drop when torque is disabled.")
    if ask("Disable torque so you can move the arm by hand? [y/N]: ") == "y":
        arm.disable_torque()
        print("Torque disabled.")
    else:
        print("Torque left on; you cannot move the arm by hand, so touches are not possible.")
        sys.exit(1)


def collect_touches(arm, twin):
    samples = []
    while True:
        answer = ask(
            f"[{len(samples)} touches] Touch the table with the gripper tip (lowest point) "
            "and press Enter (q = finish): "
        )
        if answer == "q":
            return samples
        joints = arm.read_positions_deg()
        lowest_z = twin.table_clearance_m(joints)
        samples.append(lowest_z)
        twin.set_joints_deg(joints)
        tip = [round(float(v), 4) for v in twin.data.site("gripperframe").xpos]
        TOUCH_LOG.parent.mkdir(parents=True, exist_ok=True)
        with TOUCH_LOG.open("a") as log:
            joints_deg = {k: round(float(v), 2) for k, v in joints.items()}
            log.write(json.dumps({"lowest_z": lowest_z, "tip": tip, "joints_deg": joints_deg}))
            log.write("\n")
        print(f"  lowest arm point: z = {lowest_z * 1000:+.1f} mm")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), table_z=0.0, table_margin_m=0.0
    )
    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        release_torque_if_confirmed(arm)
        samples = collect_touches(arm, twin)
    finally:
        arm.disconnect()

    if len(samples) < MIN_TOUCHES:
        sys.exit(f"Need >= {MIN_TOUCHES} touches spread around the workspace, got {len(samples)}.")
    result = summarize_touches(samples)
    print(
        f"\ntable_z (median) = {result['table_z']:.4f} m, "
        f"spread = {result['spread_m'] * 1000:.1f} mm"
    )
    if result["mismatch"]:
        print(
            f"WARNING: spread > {MAX_SPREAD_M * 1000:.0f} mm: model/joint_map mismatch, "
            "table_z is only approximate."
        )
    if ask(f"Write twin.table_z = {result['table_z']:.4f} to the local config? [y/N]: ") == "y":
        print(f"Written to {write_table_z(args.config, result['table_z'])}")
    else:
        print("Not written.")


if __name__ == "__main__":
    main()
