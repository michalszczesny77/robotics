"""Verify camera calibration: board lies flat on the table and must not move. Move the arm by hand
(torque off); views are grabbed when still, press t with the closed gripper tip on an outer board
corner. q = finish. Close the MuJoCo app first (it owns the serial port). Run:
uv run python scripts/so101_calib_verify.py [--views 10] [--config PATH] [--port PORT]
"""

import argparse
import datetime
import sys
import time

import cv2
import numpy as np
import yaml

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.calib_verify import (
    CORNER_NAMES,
    board_pose_from_top,
    board_pose_from_wrist,
    format_summary,
    outer_corners_board,
    summarize,
)
from robotics.envs.so101.calibration import (
    GRIPPER,
    STATIC,
    BoardDetector,
    StillnessDetector,
    T_to_rvec_tvec,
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
    site_pose,
)
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.twin import So101Twin

KEY_ESC = 27
MAX_PNP_RMS_PX = 2.0
MAX_CORNER_MOTION_PX = 0.5
FIRST_FRAME_TIMEOUT_S = 10.0
GRIPPER_SITE = "gripperframe"


def parse_args(defaults):
    parser = argparse.ArgumentParser(description="Verify camera calibration against the board")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    parser.add_argument("--views", type=int, default=10, help="wrist views to collect")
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
        return None
    extr = load_extrinsics(epath)
    if extr["mount"] != mount:
        sys.exit(f"{epath}: mount is {extr['mount']!r}, expected {mount!r}")
    return load_intrinsics(ipath), extr


def put_text(bgr, text, row=0, color=(0, 255, 255)):
    org = (10, 25 + 25 * row)
    cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_board_corners(bgr, T_camera_board, corners_board, intr):
    rvec, tvec = T_to_rvec_tvec(T_camera_board)
    pix, _ = cv2.projectPoints(corners_board, rvec, tvec, intr["K"], intr["dist"])
    for i, (x, y) in enumerate(pix.reshape(-1, 2)):
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 1e4 or abs(y) > 1e4:
            continue  # corner far outside the view: strong distortion model blows up
        p = (int(x), int(y))
        cv2.circle(bgr, p, 6, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(bgr, str(i), (p[0] + 8, p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)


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


def collect(arm, twin, args, wrist, top, detector, corners_board):
    w_intr, w_extr = wrist
    body = w_extr["parent"]
    wrist_stream = open_camera_stream(args.cfg, "wrist").start()
    top_stream = open_camera_stream(args.cfg, "top").start() if top else None
    stillness = StillnessDetector(window_s=args.still_s)
    wrist_poses, top_poses, touches = [], [], []
    prev_det, started, last_stamp = None, time.monotonic(), 0.0
    try:
        while len(wrist_poses) < args.views:
            rgb, det, pose, stamp = read_board(wrist_stream, detector, w_intr)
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

            top_rgb = top_pose = None
            if top_stream:
                top_rgb, _, top_pose, _ = read_board(top_stream, detector, top[0])

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), KEY_ESC):
                break
            if key == ord("t"):
                tip = site_pose(twin, GRIPPER_SITE)
                if tip is None:
                    print(f"model has no site {GRIPPER_SITE!r}")
                else:
                    touches.append(tip[:3, 3].copy())
                    print(f"touch {len(touches)}: tip {np.round(tip[:3, 3] * 1000, 1)} mm")
            if pose is not None and not (np.isfinite(pose[1]) and np.isfinite(pose[0]).all()):
                pose = None  # degenerate PnP (board at the image edge)
            if top_pose is not None and not np.isfinite(top_pose[0]).all():
                top_pose = None
            if pose is not None and still and stillness.armed(joints):
                T_world_gripper = body_pose(twin, body)
                wrist_poses.append(
                    board_pose_from_wrist(T_world_gripper, w_extr["T_parent_camera"], pose[0])
                )
                stillness.captured(joints)
                tag = ""
                if top_pose is not None:
                    top_poses.append(board_pose_from_top(top[1]["T_parent_camera"], top_pose[0]))
                    tag = " + top"
                print(f"view {len(wrist_poses)}/{args.views} (PnP {pose[1]:.2f} px){tag}")

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if det is not None:
                draw_detection(bgr, det)
            if pose is not None:
                draw_board_corners(bgr, pose[0], corners_board, w_intr)
            state = "no board" if pose is None else ("still" if still else "moving")
            put_text(
                bgr, f"wrist {len(wrist_poses)}/{args.views} | {state} | touches {len(touches)}"
            )
            put_text(bgr, "t touch corner, q finish", row=1)
            cv2.imshow("verify wrist", bgr)
            if top_rgb is not None:
                tbgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)
                if top_pose is not None:
                    draw_board_corners(tbgr, top_pose[0], corners_board, top[0])
                put_text(tbgr, f"top | {'board ok' if top_pose is not None else 'no board'}")
                cv2.imshow("verify top", tbgr)
    finally:
        wrist_stream.stop()
        if top_stream:
            top_stream.stop()
        cv2.destroyAllWindows()
    return wrist_poses, top_poses, touches


def save_report(cfg, summary, wrist_poses, top_poses, touches):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = calib_dir(cfg) / f"verify_{stamp}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "T_world_board_wrist": [np.round(T, 9).tolist() for T in wrist_poses],
        "T_world_board_top": [np.round(T, 9).tolist() for T in top_poses],
        "touches_m": [np.round(t, 6).tolist() for t in touches],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    return path


def main():
    cfg_defaults = board_spec_from_config(load_config(DEFAULT_CONFIG_PATH))
    args = parse_args(cfg_defaults)
    cfg = load_config(args.config)
    args.cfg = cfg
    spec = board_spec_from_args(args, board_spec_from_config(cfg))
    corners_board = outer_corners_board(spec)
    t = cfg["twin"]
    twin = So101Twin(t["model_path"], t["joint_map"], t["table_z"], t["table_margin_m"])

    wrist = load_calibration(cfg, "wrist", GRIPPER)
    if wrist is None:
        sys.exit("wrist intrinsics/extrinsics missing; run the so101_calib_* scripts first")
    top = load_calibration(cfg, "top", STATIC)
    if top is None:
        print("WARNING: top camera not calibrated, skipping top checks")
    print(f"Board: {spec}. Outer corners (board frame, preview labels 0-3):")
    for i, name in enumerate(CORNER_NAMES):
        print(f"  {i}: {name}, {np.round(corners_board[i] * 1000, 1)} mm")
    print("Touch the outer corners of the printed grid with the closed gripper tip, press t each.")

    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        release_torque_if_confirmed(arm)
        wrist_poses, top_poses, touches = collect(
            arm, twin, args, wrist, top, BoardDetector(spec), corners_board
        )
    finally:
        arm.disconnect()

    if not wrist_poses:
        sys.exit("no wrist views collected")
    summary = summarize(wrist_poses, top_poses, t["table_z"], touches, corners_board)
    print("\n" + format_summary(summary))
    print(f"Saved {save_report(cfg, summary, wrist_poses, top_poses, touches)}")


if __name__ == "__main__":
    main()
