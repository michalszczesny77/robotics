import argparse
import sys
import time

import cv2
import numpy as np

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.calibration import (
    DEFAULT_GRIPPER_BODY,
    GRIPPER,
    STATIC,
    WORLD_FRAME,
    BoardDetector,
    StillnessDetector,
    add_board_args,
    board_spec_from_args,
    board_spec_from_config,
    body_pose,
    default_mount,
    draw_detection,
    estimate_board_pose,
    extrinsics_path,
    gripper_pose,
    intrinsics_path,
    invert,
    kinematic_chain,
    load_extrinsics,
    load_intrinsics,
    load_samples,
    model_camera_pose,
    open_camera_stream,
    pose_error,
    project_points,
    rotation_diversity,
    samples_path,
    save_extrinsics,
    save_samples,
    site_pose,
    solve_extrinsics,
)
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.twin import So101Twin

KEY_ESC = 27
MAX_PNP_RMS_PX = 2.0
MIN_SAMPLES = 3
LOW_DIVERSITY_RAD = 0.15
FIRST_FRAME_TIMEOUT_S = 10.0
GRIPPER_SITE = "gripperframe"
AXIS_M = 0.05
TABLE_HALF_M = 0.3
MAX_DRAW_PX = 1e5  # skip overlay segments projecting this far off-image
HELP = {
    STATIC: (
        "Top camera, eye-to-hand: fix the board rigidly to the gripper. Move the arm BY HAND "
        "to >= {n} poses that differ in position AND orientation (tilt/roll the wrist, turn "
        "the base), board always visible. Hold still 1 s to auto-capture."
    ),
    GRIPPER: (
        "Wrist camera, eye-in-hand: lay the board flat on the table, do not move it. Move the arm "
        "BY HAND to >= {n} poses looking at the board from different positions and angles. Hold "
        "still 1 s to auto-capture."
    ),
}


def parse_args(defaults):
    parser = argparse.ArgumentParser(
        description="Camera extrinsics by hand-eye calibration. Never enables torque."
    )
    parser.add_argument("--camera", required=True, help="camera name from the config")
    parser.add_argument("--mount", choices=[STATIC, GRIPPER], default=None)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    parser.add_argument("--samples", type=int, default=15, help="poses to collect (>= 12)")
    parser.add_argument("--still-s", type=float, default=1.0)
    parser.add_argument("--no-auto", action="store_true", help="capture only on space")
    parser.add_argument(
        "--solve-only", action="store_true", help="re-solve saved samples (e.g. after joint_map)"
    )
    parser.add_argument("--check", action="store_true", help="overlay the twin on the live image")
    add_board_args(parser, defaults)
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


def make_twin(cfg) -> So101Twin:
    t = cfg["twin"]
    return So101Twin(t["model_path"], t["joint_map"], t["table_z"], t["table_margin_m"])


def connect_arm_read_only(cfg, port_arg) -> So101Arm:
    port = resolve_port(port_arg or cfg["arm"].get("port"))
    arm = So101Arm(port)
    print(f"Connecting to arm on {port} (read only, torque is never changed)...")
    arm.connect()
    torque_on = [joint for joint, on in read_torque_enabled(arm).items() if on]
    if torque_on:
        print(
            f"WARNING: torque is ON for {torque_on}; those joints cannot be moved by hand. This "
            "script does not change torque (use scripts/so101_twin.py to release it)."
        )
    return arm


def load_intrinsics_or_exit(cfg, camera):
    path = intrinsics_path(cfg, camera)
    if not path.exists():
        sys.exit(
            f"{path} missing; run: "
            f"uv run python scripts/so101_calib_intrinsics.py --camera {camera}"
        )
    return load_intrinsics(path)


def solve_and_save(cfg, camera, mount, samples, twin, intr_file) -> None:
    body = (cfg.get("calibration") or {}).get("gripper_body", DEFAULT_GRIPPER_BODY)
    T_world_gripper = [gripper_pose(twin, s["joints_deg"], body) for s in samples]
    T_camera_board = [s["T_camera_board"] for s in samples]
    X, Y, stats = solve_extrinsics(mount, T_world_gripper, T_camera_board)
    diversity = rotation_diversity(T_world_gripper)

    parent, other = (WORLD_FRAME, body) if mount == STATIC else (body, WORLD_FRAME)
    np.set_printoptions(precision=4, suppress=True)
    print(f"\n{len(samples)} samples, rotation diversity {diversity:.2f} rad")
    if diversity < LOW_DIVERSITY_RAD:
        print("WARNING: poses rotate about too few axes; tilt and roll the wrist more.")
    print(f"T_{parent}_camera =\n{X}")
    print(f"board in {other} frame: t = {Y[:3, 3]} m")
    print(
        f"residual (board pose consistency): {stats['trans_mm_mean']:.1f} mm mean / "
        f"{stats['trans_mm_max']:.1f} mm max, {stats['rot_deg_mean']:.2f} deg mean / "
        f"{stats['rot_deg_max']:.2f} deg max"
    )
    worst = int(np.argmax(stats["per_sample_mm"]))
    print(f"worst sample #{worst}: {stats['per_sample_mm'][worst]:.1f} mm")
    if stats["trans_mm_mean"] > 10 or stats["rot_deg_mean"] > 2:
        print("WARNING: large residual. Check joint_map (twin must match the real arm), board")
        print("rigidity, --square-mm and intrinsics; drop bad samples and use --solve-only.")
    if mount == GRIPPER:
        model = model_camera_pose(twin, f"{camera}_cam", body)
        if model is not None:
            mm, deg = pose_error(model, X)
            print(f"vs model {camera}_cam mount: {mm:.1f} mm, {deg:.1f} deg (CAD sanity check)")

    path = save_extrinsics(
        extrinsics_path(cfg, camera),
        camera,
        mount,
        parent,
        X,
        other,
        Y,
        stats,
        extra={
            "n_samples": len(samples),
            "rotation_diversity_rad": diversity,
            "intrinsics": str(intr_file),
            "joint_map": cfg["twin"]["joint_map"],
        },
    )
    print(f"Saved {path}")


def capture(cfg, args, mount, twin, intr, detector):
    samples_file = samples_path(cfg, args.camera)
    arm = connect_arm_read_only(cfg, args.port)
    stream = open_camera_stream(cfg, args.camera).start()
    stillness = StillnessDetector(window_s=args.still_s)
    samples = []
    window = f"extrinsics {args.camera} (space capture, u undo, s solve, q quit)"
    print(HELP[mount].format(n=max(12, args.samples)))
    started, last_stamp = time.monotonic(), 0.0
    try:
        while True:
            rgb, stamp = stream.latest()
            if rgb is None:
                if time.monotonic() - started > FIRST_FRAME_TIMEOUT_S:
                    sys.exit(f"no frames from camera {args.camera!r}")
                time.sleep(0.02)
                continue
            if stamp == last_stamp:
                time.sleep(0.005)
                continue
            last_stamp = stamp
            if (rgb.shape[1], rgb.shape[0]) != tuple(intr["image_size"]):
                sys.exit(f"frame size {rgb.shape[1::-1]} != intrinsics {intr['image_size']}")

            joints = arm.read_positions_deg()
            still = stillness.update(time.monotonic(), joints)
            det = detector.detect(rgb)
            pose = estimate_board_pose(det, intr["K"], intr["dist"]) if det is not None else None
            usable = pose is not None and pose[1] < MAX_PNP_RMS_PX

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), KEY_ESC):
                return samples
            if key == ord("u") and samples:
                samples.pop()
                save_samples(samples_file, args.camera, mount, samples)
                print(f"undo, {len(samples)} samples")
            if key == ord("s"):
                if len(samples) >= MIN_SAMPLES:
                    return samples
                print(f"need at least {MIN_SAMPLES} samples")
            manual = key == ord(" ")
            auto = not args.no_auto and still and stillness.armed(joints)
            if usable and (manual or auto):
                samples.append(
                    {"joints_deg": joints, "T_camera_board": pose[0], "pnp_rms_px": pose[1]}
                )
                stillness.captured(joints)
                save_samples(samples_file, args.camera, mount, samples)
                print(f"sample {len(samples)}/{args.samples} (PnP {pose[1]:.2f} px)")
                if len(samples) >= args.samples:
                    return samples

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if det is not None:
                draw_detection(bgr, det)
            if pose is not None:
                rvec, _ = cv2.Rodrigues(pose[0][:3, :3])
                cv2.drawFrameAxes(bgr, intr["K"], intr["dist"], rvec, pose[0][:3, 3], AXIS_M)
            state = "no board" if det is None else ("ok" if usable else "bad PnP")
            text = f"{len(samples)}/{args.samples} | {state} | {'still' if still else 'moving'}"
            put_text(bgr, text)
            cv2.imshow(window, bgr)
    finally:
        stream.stop()
        arm.disconnect()
        cv2.destroyAllWindows()
        if samples:
            print(f"Samples saved to {samples_file}")


def put_text(bgr, text, row=0, color=(0, 255, 255)) -> None:
    org = (10, 25 + 25 * row)
    cv2.putText(bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_polyline(bgr, points_world, T_camera_world, intr, color, closed=False) -> None:
    pix, front = project_points(points_world, T_camera_world, intr["K"], intr["dist"])
    n = len(pix)
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        if front[i] and front[j]:
            seg = pix[[i, j]]
            # points near the camera plane project to huge / non-finite pixels; cv2 needs int32
            if not np.isfinite(seg).all() or np.abs(seg).max() > MAX_DRAW_PX:
                continue
            p, q = (tuple(int(v) for v in np.round(pt)) for pt in seg)
            cv2.line(bgr, p, q, color, 2, cv2.LINE_AA)


def draw_axes(bgr, T_world_frame, T_camera_world, intr) -> None:
    origin = T_world_frame[:3, 3]
    for axis, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        tip = origin + T_world_frame[:3, axis] * AXIS_M
        draw_polyline(bgr, [origin, tip], T_camera_world, intr, color)


def check(cfg, args, twin, intr, detector) -> None:
    epath = extrinsics_path(cfg, args.camera)
    if not epath.exists():
        sys.exit(f"{epath} missing; calibrate first")
    extr = load_extrinsics(epath)
    mount, T_parent_camera, T_parent_board = (
        extr["mount"],
        extr["T_parent_camera"],
        extr["T_parent_board"],
    )
    body = extr["parent"] if mount == GRIPPER else extr["board_frame_parent"]
    chain = kinematic_chain(twin, body)
    table = [
        [x * TABLE_HALF_M, y * TABLE_HALF_M, twin.table_z]
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    arm = connect_arm_read_only(cfg, args.port)
    stream = open_camera_stream(cfg, args.camera).start()
    window = f"check {args.camera} (q quit)"
    print("Overlay: yellow = twin links, RGB = gripper / world axes, magenta = predicted board.")
    try:
        while (cv2.waitKey(1) & 0xFF) not in (ord("q"), KEY_ESC):
            rgb, _ = stream.latest()
            if rgb is None:
                time.sleep(0.02)
                continue
            twin.set_joints_deg(arm.read_positions_deg())
            T_world_gripper = body_pose(twin, body)
            if mount == STATIC:
                T_world_camera = T_parent_camera
                T_world_board = T_world_gripper @ T_parent_board
            else:
                T_world_camera = T_world_gripper @ T_parent_camera
                T_world_board = T_parent_board
            T_camera_world = invert(T_world_camera)

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            draw_polyline(bgr, table, T_camera_world, intr, (160, 160, 160), closed=True)
            links = [body_pose(twin, name)[:3, 3] for name in chain]
            tip = site_pose(twin, GRIPPER_SITE)
            if tip is not None:
                links.append(tip[:3, 3])
                draw_axes(bgr, tip, T_camera_world, intr)
            draw_polyline(bgr, links, T_camera_world, intr, (0, 220, 255))
            draw_axes(bgr, np.eye(4), T_camera_world, intr)

            det = detector.detect(rgb)
            if det is not None:
                draw_detection(bgr, det)
                obj_world = det.object_points @ T_world_board[:3, :3].T + T_world_board[:3, 3]
                pix, front = project_points(obj_world, T_camera_world, intr["K"], intr["dist"])
                drawable = front & np.isfinite(pix).all(axis=1)
                drawable &= np.abs(np.nan_to_num(pix)).max(axis=1) <= MAX_DRAW_PX
                for x, y in pix[drawable]:
                    cv2.circle(bgr, (int(x), int(y)), 4, (255, 0, 255), 1, cv2.LINE_AA)
                if front.all():
                    err = np.linalg.norm(pix - det.image_points, axis=1).mean()
                    put_text(bgr, f"board prediction error {err:.1f} px", row=1)
            put_text(bgr, f"{args.camera} ({mount})")
            cv2.imshow(window, bgr)
    finally:
        stream.stop()
        arm.disconnect()
        cv2.destroyAllWindows()


def main() -> None:
    cfg_defaults = board_spec_from_config(load_config(DEFAULT_CONFIG_PATH))
    args = parse_args(cfg_defaults)
    cfg = load_config(args.config)
    spec = board_spec_from_args(args, board_spec_from_config(cfg))
    mount = args.mount or default_mount(args.camera)
    twin = make_twin(cfg)
    intr = load_intrinsics_or_exit(cfg, args.camera)
    detector = BoardDetector(spec)

    if args.check:
        check(cfg, args, twin, intr, detector)
        return
    if args.solve_only:
        data = load_samples(samples_path(cfg, args.camera))
        mount, samples = data["mount"], data["samples"]
    else:
        print(f"Board: {spec}, mount: {mount}")
        samples = capture(cfg, args, mount, twin, intr, detector)
    if len(samples) < MIN_SAMPLES:
        sys.exit(f"only {len(samples)} samples, need >= {MIN_SAMPLES} (>= 12 recommended)")
    if len(samples) < 12:
        print(f"WARNING: only {len(samples)} samples, >= 12 recommended")
    solve_and_save(cfg, args.camera, mount, samples, twin, intrinsics_path(cfg, args.camera))


if __name__ == "__main__":
    main()
