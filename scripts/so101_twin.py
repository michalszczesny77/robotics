import argparse
import sys

import rerun as rr

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.cameras import CameraStream, resolve_cameras
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.keyboard import KeySource
from robotics.envs.so101.live import RERUN_MEMORY_LIMIT, run_live, viz_config
from robotics.envs.so101.twin import So101Twin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 live digital twin in Rerun")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--jog", action="store_true", help="keyboard jog with torque on")
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--light", action="store_true", help="low-load Rerun: no 3D, fewer logs")
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    return parser.parse_args()


def resolve_port(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found (/dev/tty.usbmodem*). Plug in the arm or pass --port.")
    if len(ports) > 1:
        print(f"Several ports found {ports}, using {ports[0]}")
    return ports[0]


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg["viz"] = viz_config(cfg, light=args.light)
    port = resolve_port(args.port or cfg["arm"].get("port"))

    twin_cfg = cfg["twin"]
    twin = So101Twin(
        twin_cfg["model_path"],
        twin_cfg["joint_map"],
        twin_cfg["table_z"],
        twin_cfg["table_margin_m"],
    )

    cameras = {}
    if not args.no_cameras:
        for name, cam in resolve_cameras(cfg["cameras"]).items():
            cameras[name] = CameraStream(
                name, cam["index"], width=cam["width"], height=cam["height"], fps=cam["fps"]
            )
        if not cameras:
            print("No cameras configured (run scripts/so101_cameras.py), continuing without.")

    arm = So101Arm(port)
    print(f"Connecting to arm on {port} (read-only until jog is confirmed)...")
    arm.connect()

    rr.init("so101_twin")
    rr.spawn(memory_limit=RERUN_MEMORY_LIMIT)
    run_live(cfg, arm, cameras, twin, jog=args.jog, key_source=KeySource() if args.jog else None)


if __name__ == "__main__":
    main()
