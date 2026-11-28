"""Start-of-session check (~5 min): board taped flat on the table anywhere in reach. Move the arm by
hand (torque off): still wrist views are grabbed automatically, then move the arm away and the top
camera is checked. Prints verdicts and offers fixes. q = finish wrist views early. Close the
MuJoCo app first (it owns the serial port). Run:
uv run python scripts/so101_session_check.py [--views 6] [--config PATH] [--port PORT]
"""

import argparse
import datetime
import sys
import time

import cv2
import numpy as np
import yaml

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.calib_verify import board_pose_from_wrist, median_pose
from robotics.envs.so101.calibration import (
    DEFAULT_GRIPPER_BODY,
    GRIPPER,
    STATIC,
    BoardDetector,
    StillnessDetector,
    add_board_args,
    board_spec_from_args,
    board_spec_from_config,
    body_pose,
    calib_dir,
    draw_detection,
    estimate_board_pose,
    extrinsics_path,
    intrinsics_path,
    load_extrinsics,
    load_intrinsics,
    mean_motion_px,
    open_camera_stream,
)
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.session_check import (
    RESOLVE_TOP,
    SET_TABLE_Z,
    evaluate,
    format_result,
    save_top_extrinsics,
    solve_top_pose,
)
from robotics.envs.so101.table_touch import write_table_z
from robotics.envs.so101.twin import So101Twin

KEY_ESC = 27
MAX_PNP_RMS_PX = 2.0
MAX_CORNER_MOTION_PX = 0.5
FIRST_FRAME_TIMEOUT_S = 10.0
TOP_FRAME_GAP_S = 0.3


def parse_args(defaults):
    parser = argparse.ArgumentParser(description="Start-of-session calibration check")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    parser.add_argument("--views", type=int, default=6, help="still wrist views to collect")
    parser.add_argument("--top-frames", type=int, default=5, help="top camera frames to collect")
    parser.add_argument("--still-s", type=float, default=1.0)
    add_board_args(parser, defaults)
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
        sys.exit("Torque left on; the arm cannot be moved by hand.")


def load_calibration(cfg, camera, mount):
    ipath, epath = intrinsics_path(cfg, camera), extrinsics_path(cfg, camera)
    if not (ipath.exists() and epath.exists()):
        sys.exit(f"{camera} intrinsics/extrinsics missing; run the so101_calib_* scripts first")
    extr = load_extrinsics(epath)
    if extr["mount"] != mount:
        sys.exit(f"{epath}: mount is {extr['mount']!r}, expected {mount!r}")
    return load_intrinsics(ipath), extr


def put_text(bgr, text, row=0):
    org = (10, 25 + 25 * row)
    cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def read_board(stream, detector, intr):
    rgb, stamp = stream.latest()
    if rgb is None:
        return None, None, None, stamp
    if (rgb.shape[1], rgb.shape[0]) != tuple(intr["image_size"]):
        sys.exit(f"frame size {rgb.shape[1::-1]} != intrinsics {intr['image_size']}")
    det = detector.detect(rgb)
    pose = estimate_board_pose(det, intr["K"], intr["dist"]) if det is not None else None
    if pose is not None and pose[1] >= MAX_PNP_RMS_PX:
        pose = None
    return rgb, det, pose, stamp


def collect_wrist(arm, twin, args, wrist, detector):
    intr, extr = wrist
    stream = open_camera_stream(args.cfg, "wrist").start()
    stillness = StillnessDetector(window_s=args.still_s)
    poses, prev_det, last_stamp, started = [], None, 0.0, time.monotonic()
    print(f"Move the arm by hand so the wrist camera sees the board; {args.views} still views.")
    try:
        while len(poses) < args.views:
            rgb, det, pose, stamp = read_board(stream, detector, intr)
            if rgb is None or stamp == last_stamp:
                if rgb is None and time.monotonic() - started > FIRST_FRAME_TIMEOUT_S:
                    sys.exit("no frames from the wrist camera")
                time.sleep(0.005)
                continue
            last_stamp = stamp

            joints = arm.read_positions_deg()
            twin.set_joints_deg(joints)
            still = stillness.update(time.monotonic(), joints)
            if det is not None:
                still = still and mean_motion_px(prev_det, det) < MAX_CORNER_MOTION_PX
            prev_det = det

            if cv2.waitKey(1) & 0xFF in (ord("q"), KEY_ESC):
                break
            if pose is not None and still and stillness.armed(joints):
                T_world_gripper = body_pose(twin, extr["parent"])
                poses.append(
                    board_pose_from_wrist(T_world_gripper, extr["T_parent_camera"], pose[0])
                )
                stillness.captured(joints)
                print(f"view {len(poses)}/{args.views} (PnP {pose[1]:.2f} px)")

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if det is not None:
                draw_detection(bgr, det)
            state = "no board" if pose is None else ("still" if still else "moving")
            put_text(bgr, f"wrist {len(poses)}/{args.views} | {state}")
            put_text(bgr, "move a few cm / change angle between views, q finish", row=1)
            cv2.imshow("session check wrist", bgr)
    finally:
        stream.stop()
        cv2.destroyAllWindows()
    return poses


def collect_top(args, intr, detector):
    stream = open_camera_stream(args.cfg, "top").start()
    poses, last_stamp, last_take, started = [], 0.0, 0.0, time.monotonic()
    try:
        while len(poses) < args.top_frames:
            rgb, det, pose, stamp = read_board(stream, detector, intr)
            if rgb is None or stamp == last_stamp:
                if rgb is None and time.monotonic() - started > FIRST_FRAME_TIMEOUT_S:
                    sys.exit("no frames from the top camera")
                time.sleep(0.005)
                continue
            last_stamp = stamp
            if cv2.waitKey(1) & 0xFF in (ord("q"), KEY_ESC):
                break
            now = time.monotonic()
            if pose is not None and now - last_take > TOP_FRAME_GAP_S:
                poses.append(pose[0])
                last_take = now
                print(f"top frame {len(poses)}/{args.top_frames} (PnP {pose[1]:.2f} px)")

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if det is not None:
                draw_detection(bgr, det)
            state = "board ok" if pose is not None else "no board"
            put_text(bgr, f"top {len(poses)}/{args.top_frames} | {state}")
            cv2.imshow("session check top", bgr)
    finally:
        stream.stop()
        cv2.destroyAllWindows()
    return poses


def save_report(cfg, result, wrist_poses):
    now = datetime.datetime.now()
    path = calib_dir(cfg) / f"session_check_{now.strftime('%Y%m%d-%H%M%S')}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "date": now.isoformat(timespec="seconds"),
        "result": result,
        "T_world_board_wrist": [np.round(T, 9).tolist() for T in wrist_poses],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    return path


def offer_fixes(args, cfg, result, wrist_poses, top_boards):
    codes = {a["code"] for a in result["actions"]}
    wrist_median = median_pose(wrist_poses)
    if (
        RESOLVE_TOP in codes
        and ask("Re-solve top extrinsics now? Old file is backed up. [y/N]: ") == "y"
    ):
        T_world_top, spread = solve_top_pose(wrist_median, top_boards)
        gripper_body = (cfg.get("calibration") or {}).get("gripper_body", DEFAULT_GRIPPER_BODY)
        path = extrinsics_path(cfg, "top")
        backup = save_top_extrinsics(path, T_world_top, spread, gripper_body)
        print(f"Saved {path} (backup: {backup}); frame spread {spread['origin_std_mm']:.1f} mm")
    if SET_TABLE_Z in codes:
        z = float(wrist_median[2, 3])
        if ask(f"Set table_z = {z:.4f} m in the local config? [y/N]: ") == "y":
            print(f"Wrote {write_table_z(args.config, z)}")


def main():
    cfg_defaults = board_spec_from_config(load_config(DEFAULT_CONFIG_PATH))
    args = parse_args(cfg_defaults)
    cfg = load_config(args.config)
    args.cfg = cfg
    spec = board_spec_from_args(args, board_spec_from_config(cfg))
    detector = BoardDetector(spec)
    t = cfg["twin"]
    twin = So101Twin(t["model_path"], t["joint_map"], t["table_z"], t["table_margin_m"])
    wrist = load_calibration(cfg, "wrist", GRIPPER)
    top = load_calibration(cfg, "top", STATIC)
    print(f"Board: {spec}. It must lie flat on the table, taped, in reach of the arm.")

    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        release_torque_if_confirmed(arm)
        wrist_poses = collect_wrist(arm, twin, args, wrist, detector)
    finally:
        arm.disconnect()
    if not wrist_poses:
        sys.exit("no wrist views collected")

    ask("Move the arm away from the board (do not touch the board) and press Enter: ")
    top_boards = collect_top(args, top[0], detector)
    if not top_boards:
        print("WARNING: no top frames, top camera not checked")

    result = evaluate(wrist_poses, top_boards, top[1]["T_parent_camera"], t["table_z"])
    print("\n" + format_result(result))
    print(f"Saved {save_report(cfg, result, wrist_poses)}")
    offer_fixes(args, cfg, result, wrist_poses, top_boards)


if __name__ == "__main__":
    main()
