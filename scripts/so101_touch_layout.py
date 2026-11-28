import argparse
import sys
from datetime import datetime
from pathlib import Path

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.sim2real_log import (
    ask,
    cube_yaw_deg_from_edge,
    touch_prompt,
    write_objects_layout_yaml,
)
from robotics.envs.so101.twin import So101Twin

DEFAULT_POLICY = "outputs/policies/best/policy.pt"


def parse_args():
    p = argparse.ArgumentParser(description="Hand-guided layout capture when perception fails")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--port", default=None)
    p.add_argument("--cube-absent", action="store_true", help="skip cube (cube missing)")
    p.add_argument("--policy", default=DEFAULT_POLICY, help="printed in the next-run hint only")
    return p.parse_args()


def resolve_port(requested):
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found (/dev/tty.usbmodem*). Plug in the arm or pass --port.")
    return ports[0]


def main():
    args = parse_args()
    cfg = load_config(args.config)
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    tip_offset = cfg["twin"].get("tip_offset_m")
    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        if any(read_torque_enabled(arm).values()):
            print("Torque is ON. Support the arm by hand: it will drop when torque is disabled.")
            if ask("Disable torque? [y/N]: ").lower() != "y":
                sys.exit("Torque left on, touches need a hand-guided arm.")
            arm.disable_torque()
        print("Torque OFF: move the arm by hand, touch the gripper tip to each point.")
        cube_xy = None
        cube_yaw_deg = None
        cylinder_xy = None
        if args.cube_absent:
            print("Cube skipped (--cube-absent).")
        if not args.cube_absent:
            first = touch_prompt(
                arm,
                twin,
                tip_offset,
                "Touch CENTRE of TOP of CUBE, Enter (c = no cube): ",
            )
            if first is None:
                chk = ask("No cube? [c/N]: ")
                if chk.lower() == "c":
                    pass
                else:
                    first = touch_prompt(
                        arm,
                        twin,
                        tip_offset,
                        "Touch CENTRE of TOP of CUBE, Enter: ",
                    )
            if first is not None:
                cube_xy = (first[0], first[1])
                edge = touch_prompt(
                    arm,
                    twin,
                    tip_offset,
                    "Touch MIDDLE of one SIDE EDGE of cube top, Enter (s = skip, yaw 0): ",
                )
                if edge is not None:
                    cube_yaw_deg = cube_yaw_deg_from_edge(cube_xy, (edge[0], edge[1]))
                    print(f"Cube yaw from centre->edge: {cube_yaw_deg} deg (atan2 mod 90)")
        cyl = touch_prompt(
            arm,
            twin,
            tip_offset,
            "Touch centre of TOP of CYLINDER, Enter (s = no cylinder): ",
        )
        if cyl is not None:
            cylinder_xy = (cyl[0], cyl[1])
        x_touch = touch_prompt(
            arm,
            twin,
            tip_offset,
            "Touch CENTRE of the X tape, Enter: ",
        )
        if x_touch is None:
            sys.exit("X position required.")
        x_xy = (x_touch[0], x_touch[1])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path("outputs/layouts") / f"{stamp}.yaml"
        write_objects_layout_yaml(
            out_path,
            cube_xy=cube_xy,
            cube_yaw_deg=cube_yaw_deg,
            cylinder_xy=cylinder_xy,
            x_xy=x_xy,
        )
        print(f"Wrote {out_path}")
        cmd = (
            f"uv run python scripts/so101_run_policy.py --real --policy {args.policy} "
            f"--objects {out_path} --confirm"
        )
        print(f"Next: {cmd}")
    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
