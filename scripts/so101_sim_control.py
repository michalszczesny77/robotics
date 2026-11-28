"""Drive the real SO-101 from the MuJoCo viewer. On macOS run with:
uv run mjpython scripts/so101_sim_control.py [--allow-move] [--rerun] [--debug]
"""

import argparse
import sys

import mujoco
import mujoco.viewer
import rerun as rr

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.cameras import CameraStream, resolve_cameras
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.sim_control import (
    KEY_LEGEND,
    SimControlSession,
    confirm_allow_move,
    run_sim_control,
)
from robotics.envs.so101.twin import So101Twin


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Move the real SO-101 from the MuJoCo viewer")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--allow-move", action="store_true", help="allow ENGAGE (torque on, arm follows sim)"
    )
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument(
        "--rerun", action="store_true", help="log to Rerun and open cameras (off by default)"
    )
    parser.add_argument("--no-rerun", dest="rerun", action="store_false", help="default")
    parser.add_argument("--debug", action="store_true", help="print a per-joint status line 1/s")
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
    allow_move = args.allow_move and confirm_allow_move(cfg["safety"])
    if args.allow_move and not allow_move:
        print("Not confirmed: MIRROR only, ENGAGE disabled.")
    port = resolve_port(args.port or cfg["arm"].get("port"))

    twin_cfg = cfg["twin"]
    twin = So101Twin(
        twin_cfg["model_path"],
        twin_cfg["joint_map"],
        twin_cfg["table_z"],
        twin_cfg["table_margin_m"],
    )
    sim_data = mujoco.MjData(twin.model)

    cameras = {}
    if args.rerun and not args.no_cameras:
        for name, cam in resolve_cameras(cfg["cameras"]).items():
            cameras[name] = CameraStream(
                name, cam["index"], width=cam["width"], height=cam["height"], fps=cam["fps"]
            )

    arm = So101Arm(port)
    print(f"Connecting to arm on {port}...")
    arm.connect()

    session = SimControlSession(
        cfg,
        arm,
        twin,
        twin.model,
        sim_data,
        allow_move=allow_move,
        log_rerun=args.rerun,
        debug=args.debug,
    )
    try:
        session.start()
    except BaseException:
        arm.disconnect()
        raise

    if args.rerun:
        rr.init("so101_sim_control", spawn=True)
    print(KEY_LEGEND)
    try:
        viewer = mujoco.viewer.launch_passive(
            twin.model, sim_data, key_callback=session.key_callback
        )
    except BaseException:
        session.shutdown()
        raise
    session.lock = viewer.lock
    try:
        run_sim_control(session, viewer, cameras)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
