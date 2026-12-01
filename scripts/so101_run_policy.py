import argparse
import math
import sys
import threading
from pathlib import Path

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.bc_policy import BCPolicy
from robotics.envs.so101.clear_view import clear_view_poses, move_clear
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.episode_recorder import EpisodeRecorder
from robotics.envs.so101.policy_runner import (
    add_meta_fields,
    confirm_real,
    home_real_deg,
    load_objects_yaml,
    move_to_home,
    near_home,
    pose_step_check,
    redetect_layout,
    run_real,
    run_with_retries,
    write_attempt_meta,
)
from robotics.envs.so101.sim2real_log import (
    StopSession,
    TrialLogger,
    apply_status_reason,
    ask_result,
    judge_after_run,
    summarize_records,
)
from robotics.envs.so101.task_gen import LayoutSampler, layout_to_dict, load_eval_layouts
from robotics.envs.so101.task_scene import TaskLayout, randomized_physics
from robotics.envs.so101.twin import So101Twin
from robotics.envs.so101.watch import after_layout_at_home


def parse_args():
    p = argparse.ArgumentParser(
        description="Run a trained SO-101 BC policy in sim or on the real arm"
    )
    p.add_argument("--policy", default=None, help="path to policy.pt")
    p.add_argument(
        "--expert",
        action="store_true",
        help="run the scripted expert instead of a learned policy (same perception and safety)",
    )
    p.add_argument(
        "--no-wrist-refine",
        action="store_true",
        help="real expert: skip the wrist-camera hover correction of cube xy and wrist roll",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--sim", dest="mode", action="store_const", const="sim", default="sim")
    mode.add_argument("--real", dest="mode", action="store_const", const="real")
    p.add_argument("--objects", default=None, help="layout yaml (real: single run, skips watch)")
    p.add_argument("--eval-layout", default=None, help="named layout from so101_eval_layouts.yaml")
    p.add_argument("--seed", type=int, default=None, help="random layout and physics")
    p.add_argument(
        "--viewer", action="store_true", help="passive MuJoCo viewer (macOS: use mjpython)"
    )
    p.add_argument("--replan-every", type=int, default=4)
    p.add_argument("--max-seconds", type=float, default=40.0)
    p.add_argument("--speed-limit-deg-s", type=float, default=60.0)
    p.add_argument("--home-tol-deg", type=float, default=15.0)
    p.add_argument(
        "--dry-run", action="store_true", help="real: detection only or read-only arm loop"
    )
    p.add_argument("--hz", type=float, default=25.0)
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--port", default=None)
    p.add_argument("--log", default=None, help="npz log path (real single-run mode)")
    p.add_argument("--confirm", action="store_true", help="watch: confirm each scene before motion")
    p.add_argument("--no-window", action="store_true", help="watch: no OpenCV preview window")
    p.add_argument("--camera-name", default="top", help="watch: which configured camera to use")
    p.add_argument(
        "--static-s", type=float, default=2.0, help="watch: seconds of stable detections"
    )
    p.add_argument("--layout-name", default=None, help="sim2real log label for the current layout")
    p.add_argument("--trial", type=int, default=1, help="first trial index for logging")
    p.add_argument(
        "--no-result-prompt",
        action="store_true",
        help="skip manual result prompt, use auto judgement",
    )
    p.add_argument(
        "--protocol",
        action="store_true",
        help="real watch: run all eval layouts x trials-per-layout",
    )
    p.add_argument("--trials-per-layout", type=int, default=10)
    p.add_argument(
        "--no-clear-view",
        action="store_true",
        help="real: never park the arm out of the top camera view to look for a hidden cube",
    )
    p.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="real: attempts per scene; a missed grasp backs off, re-detects and retries",
    )
    p.add_argument(
        "--sim2real-log",
        default="outputs/sim2real",
        help="directory for daily jsonl trial logs",
    )
    return p.parse_args()


def resolve_layout(args) -> TaskLayout:
    if args.objects is not None:
        return load_objects_yaml(args.objects)
    if args.eval_layout is not None:
        for name, layout in load_eval_layouts():
            if name == args.eval_layout:
                return layout
        names = [name for name, _ in load_eval_layouts()]
        sys.exit(f"Unknown eval layout {args.eval_layout!r}. Options: {names}")
    if args.seed is not None:
        return LayoutSampler(args.seed).sample()
    return TaskLayout()


def resolve_physics(args):
    if args.seed is not None:
        import numpy as np

        return randomized_physics(rng=np.random.default_rng(args.seed))
    return None


def resolve_port(cfg, cli_port):
    from robotics.envs.so101.arm import find_arm_ports

    requested = cli_port or cfg["arm"].get("port", "auto")
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found (/dev/tty.usbmodem*). Plug in the arm or pass --port.")
    if len(ports) > 1:
        print(f"Several ports found {ports}, using {ports[0]}")
    return ports[0]


POLICY_TABLE_MARGIN_M = -0.006


def build_twin(cfg) -> So101Twin:
    # The 2 cm jog margin blocks every grasp: in sim the policy's targets come down to about
    # 5 mm above the table when it closes on the cube.
    twin_cfg = cfg["twin"]
    return So101Twin(
        twin_cfg["model_path"],
        twin_cfg.get("joint_map"),
        twin_cfg.get("table_z", 0.0),
        cfg.get("safety", {}).get("policy_table_margin_m", POLICY_TABLE_MARGIN_M),
    )


def print_layout_targets(name: str, layout: TaskLayout) -> None:
    yaw_deg = round(math.degrees(layout.cube_yaw) % 90.0, 1)
    cyl = (
        f"({layout.cylinder_xy[0]:.3f}, {layout.cylinder_xy[1]:.3f})"
        if layout.cylinder_present
        else "no cylinder"
    )
    print(f"\nLayout {name}")
    print(f"  cube xy=({layout.cube_xy[0]:.3f}, {layout.cube_xy[1]:.3f}) yaw_hint={yaw_deg} deg")
    print(f"  cylinder xy={cyl}")
    print(f"  X xy=({layout.x_xy[0]:.3f}, {layout.x_xy[1]:.3f})")


def log_yaml_run(
    args,
    cfg,
    twin,
    arm,
    cam,
    stream,
    layout,
    outcome,
    trial_logger: TrialLogger,
    layout_name: str,
    trial: int,
    run_dir=None,
) -> None:
    status = outcome.get("status", "timeout")
    auto = judge_after_run(
        before=layout,
        after=after_layout_at_home(
            arm, twin, cam, stream, cfg, float(cfg["twin"].get("table_z", 0.0))
        ),
    )
    if args.no_result_prompt:
        source = "auto"
        success = auto.get("success")
        reason = auto.get("reason", "unknown")
        success, reason = apply_status_reason(auto, status, "auto")
    else:
        success, reason, source = ask_result(auto)
        if source == "auto":
            success, reason = apply_status_reason(auto, status, "auto")
    trial_logger.append(
        {
            "layout_name": layout_name,
            "trial": trial,
            "mode": "yaml",
            "policy": args.policy,
            "detected_layout": layout_to_dict(layout),
            "status": status,
            "seconds": round(float(outcome.get("seconds", 0.0)), 3),
            "auto": auto,
            "success": success,
            "reason": reason,
            "source": source,
            "overlay_path": None,
            "run_dir": str(run_dir) if run_dir is not None else (args.log or ""),
            "attempts": outcome.get("attempts"),
            "cube_lost": bool(outcome.get("cube_lost", False)),
        }
    )


def attach_wrist_refine(args, cfg, twin, policy, extra_streams) -> None:
    if not args.expert or args.no_wrist_refine:
        return
    if "wrist" not in extra_streams:
        print("Wrist refine off: no wrist camera stream, grasping on the top-camera estimate.")
        return
    from robotics.envs.so101.wrist_refine import WristRefiner

    policy.wrist_refiner = WristRefiner(cfg, twin, extra_streams["wrist"])
    print("Wrist refine on: hover above the cube, re-measure with the wrist camera, then grasp.")


def open_wrist_stream(cfg, cams) -> dict:
    from robotics.envs.so101.cameras import CameraStream

    spec = cams.get("wrist")
    if spec is None:
        print("Wrist camera not configured or not connected: recording top camera only.")
        return {}
    wrist = CameraStream(
        spec["name"],
        spec["index"],
        width=spec["width"],
        height=spec["height"],
        fps=spec["fps"],
    )
    wrist.start()
    return {"wrist": wrist}


def prepare_objects_run_dir(args, cfg, twin, arm, cam_cal, stream, layout, run_dir) -> Path:
    import time

    import cv2

    from robotics.envs.so101 import perception

    run_dir.mkdir(parents=True, exist_ok=True)
    perception.layout_to_objects_yaml(layout, run_dir / "objects.yaml")
    try:
        frame = None
        for _ in range(40):
            frame, _ts = stream.latest()
            if frame is not None:
                break
            time.sleep(0.05)
        if frame is not None:
            joints = {j: float(v) for j, v in arm.read_positions_deg().items()}
            table_z = float(cfg["twin"].get("table_z", 0.0))
            bgr = perception.live_frame_to_bgr(frame, cam_cal)
            det = perception.detect_scene(bgr, cam_cal, twin, joints, table_z)
            cv2.imwrite(
                str(run_dir / "overlay.png"), perception.overlay(bgr, det, cam_cal, table_z)
            )
    except Exception as exc:
        print(f"overlay.png skipped: {exc}")
    print(f"Run dir: {run_dir}")
    return run_dir


def run_watch_real(args, cfg, policy, twin, arm, trial_logger: TrialLogger | None) -> None:
    from robotics.envs.so101 import perception
    from robotics.envs.so101.cameras import CameraStream, resolve_cameras
    from robotics.envs.so101.watch import watch_real

    cams = resolve_cameras(cfg.get("cameras"))
    if args.camera_name not in cams:
        names = list(cams.keys())
        sys.exit(f"Camera {args.camera_name!r} not in config. Options: {names}")
    spec = cams[args.camera_name]
    cam_cal = perception.load_camera(cfg)
    stream = CameraStream(
        spec["name"],
        spec["index"],
        width=spec["width"],
        height=spec["height"],
        fps=spec["fps"],
    )
    stream.start()
    extra_streams = open_wrist_stream(cfg, cams) if args.camera_name != "wrist" else {}
    attach_wrist_refine(args, cfg, twin, policy, extra_streams)
    stop_event = threading.Event()
    print("Watch loop: place blocks and tape the X. Ctrl+C (or Esc in the camera window) stops.")
    send = not args.dry_run
    torque_was_on = False
    try:
        if send:
            arm.hold_and_enable_torque(
                cfg["safety"]["torque_limit"],
                cfg["safety"]["acceleration"],
            )
            torque_was_on = True
            home = home_real_deg(twin)
            measured = arm.read_positions_deg()
            if not near_home([measured[j] for j in JOINTS], home, args.home_tol_deg):
                print("Moving to home pose at 20 deg/s...")
                if not move_to_home(
                    arm, home, stop_event=stop_event, step_check=pose_step_check(twin)
                ):
                    sys.exit("Could not reach home pose.")
        if args.protocol:
            run_protocol(
                args,
                cfg,
                policy,
                twin,
                arm,
                cam_cal,
                stream,
                trial_logger,
                stop_event,
                extra_streams,
            )
            return
        watch_real(
            arm,
            twin,
            cam_cal,
            stream,
            policy,
            cfg,
            hz=args.hz,
            speed_limit_deg_s=args.speed_limit_deg_s,
            range_margin_deg=cfg["safety"]["range_margin_deg"],
            max_seconds=args.max_seconds,
            home_tol_deg=args.home_tol_deg,
            static_s=args.static_s,
            stop_event=stop_event,
            confirm=args.confirm,
            show=not args.no_window,
            send=send,
            dry_run=args.dry_run,
            trial_logger=trial_logger,
            layout_name=args.layout_name,
            trial_index=args.trial,
            result_prompt=not args.no_result_prompt,
            policy_path=args.policy,
            extra_streams=extra_streams,
            max_attempts=args.max_attempts,
            clear_view=not args.no_clear_view,
        )
    except (KeyboardInterrupt, StopSession):
        stop_event.set()
        print("Stopped.")
    finally:
        stream.stop()
        for extra in extra_streams.values():
            extra.stop()
        if send and torque_was_on:
            try:
                hold = arm.read_positions_deg()
            except Exception:
                hold = None
            if hold is not None:
                arm.set_goal_deg(hold)
            try:
                answer = input("Disable torque? Arm will fall, support it first [y/N]: ")
            except (KeyboardInterrupt, EOFError):
                answer = ""
            if answer.strip().lower() in ("y", "yes"):
                arm.disable_torque()
                print("Torque disabled.")
            else:
                print("Torque left ON, arm holds position.")


def run_protocol(
    args, cfg, policy, twin, arm, cam_cal, stream, trial_logger, stop_event, extra_streams=None
):
    from robotics.envs.so101 import perception
    from robotics.envs.so101.place_guide import guide_until_placed
    from robotics.envs.so101.watch import watch_real

    send = not args.dry_run
    layouts = load_eval_layouts()
    global_trial = args.trial
    use_guide = not args.no_window
    table_z = float(cfg["twin"].get("table_z", 0.0))
    joints = perception.home_joints_dict(twin)

    def guide(layout, name):
        return guide_until_placed(
            stream, cam_cal, twin, joints, table_z, layout, name, window="so101 watch"
        )

    for name, layout in layouts:
        print_layout_targets(name, layout)
        if use_guide:
            result = guide(layout, name)
            if result == "quit":
                raise StopSession()
            if result == "skip":
                continue
        else:
            try:
                answer = input("Objects placed at target positions? Enter to continue (q = quit): ")
            except (KeyboardInterrupt, EOFError) as exc:
                raise StopSession() from exc
            if answer.strip().lower() == "q":
                raise StopSession()
        for k in range(1, args.trials_per_layout + 1):
            if use_guide:
                print(f"Trial {k}/{args.trials_per_layout}: reset cube to start outline")
                if k == 1:
                    result = "placed"
                else:
                    result = guide(layout, name)
                if result == "quit":
                    raise StopSession()
                if result == "skip":
                    break
            else:
                prompt = (
                    f"Trial {k}/{args.trials_per_layout}: reset cube to start, Enter when ready "
                    "(s = skip layout, q = quit): "
                )
                try:
                    answer = input(prompt)
                except (KeyboardInterrupt, EOFError) as exc:
                    raise StopSession() from exc
                low = answer.strip().lower()
                if low == "q":
                    raise StopSession()
                if low == "s":
                    break
            watch_real(
                arm,
                twin,
                cam_cal,
                stream,
                policy,
                cfg,
                hz=args.hz,
                speed_limit_deg_s=args.speed_limit_deg_s,
                range_margin_deg=cfg["safety"]["range_margin_deg"],
                max_seconds=args.max_seconds,
                home_tol_deg=args.home_tol_deg,
                static_s=args.static_s,
                stop_event=stop_event,
                confirm=args.confirm,
                show=not args.no_window,
                send=send,
                dry_run=args.dry_run,
                trial_logger=trial_logger,
                layout_name=name,
                trial_index=global_trial,
                max_runs=1,
                result_prompt=not args.no_result_prompt,
                policy_path=args.policy,
                extra_streams=extra_streams,
                max_attempts=args.max_attempts,
                clear_view=not args.no_clear_view,
            )
            global_trial += 1
        if trial_logger is not None:
            rows = trial_logger.load()
            summary = summarize_records([r for r in rows if r.get("layout_name") == name])
            bucket = summary["layouts"].get(name, {})
            n = bucket.get("n", 0)
            ok = bucket.get("successes", 0)
            print(f"Tally {name}: {ok}/{n} successes")


def main():
    args = parse_args()
    if args.expert == (args.policy is not None):
        sys.exit("Pass exactly one of --policy or --expert")
    if args.expert:
        from robotics.envs.so101.expert_policy import ExpertPolicy

        args.policy = "expert"
        real_cfg = load_config(args.config) if args.mode == "real" else None
        twin = build_twin(real_cfg) if real_cfg else None
        grasp_point_m = real_cfg["twin"].get("grasp_point_m") if real_cfg else None
        policy = ExpertPolicy(twin=twin, grasp_point_m=grasp_point_m)
    else:
        policy = BCPolicy.load(args.policy)
        policy.replan_every = args.replan_every

    if args.mode == "sim":
        from robotics.envs.so101.policy_runner import run_sim

        layout = resolve_layout(args)
        physics = resolve_physics(args)
        viewer_factory = None
        if args.viewer:
            import mujoco.viewer

            def viewer_factory(model, data):
                return mujoco.viewer.launch_passive(model, data)

        outcome = run_sim(
            policy,
            layout,
            physics=physics,
            viewer_factory=viewer_factory,
        )
        print(outcome)
        return

    from robotics.envs.so101.arm import So101Arm

    cfg = load_config(args.config)
    twin = build_twin(cfg)
    safety = {
        "hz": args.hz,
        "speed_limit_deg_s": args.speed_limit_deg_s,
        "range_margin_deg": cfg["safety"]["range_margin_deg"],
        "torque_limit": cfg["safety"]["torque_limit"],
        "acceleration": cfg["safety"]["acceleration"],
        "max_seconds": args.max_seconds,
        "home_tol_deg": args.home_tol_deg,
        "dry_run": args.dry_run,
    }
    watch_mode = args.objects is None
    if args.protocol and args.objects is not None:
        sys.exit("--protocol is watch mode only (do not pass --objects)")
    if not args.dry_run and not confirm_real(safety):
        print("Not confirmed: aborted.")
        return

    trial_logger = None if args.dry_run else TrialLogger(root=args.sim2real_log)

    port = resolve_port(cfg, args.port)
    arm = So101Arm(port)
    print(f"Connecting to arm on {port}...")
    arm.connect()
    try:
        if watch_mode:
            run_watch_real(args, cfg, policy, twin, arm, trial_logger)
            return

        from robotics.envs.so101 import perception
        from robotics.envs.so101.cameras import CameraStream, resolve_cameras

        layout = load_objects_yaml(args.objects)
        layout_name = args.layout_name or Path(args.objects).stem
        stop_event = threading.Event()
        print("Press Ctrl+C to stop.")
        cams = resolve_cameras(cfg.get("cameras"))
        if args.camera_name not in cams:
            names = list(cams.keys())
            sys.exit(f"Camera {args.camera_name!r} not in config. Options: {names}")
        spec = cams[args.camera_name]
        cam_cal = perception.load_camera(cfg)
        stream = CameraStream(
            spec["name"],
            spec["index"],
            width=spec["width"],
            height=spec["height"],
            fps=spec["fps"],
        )
        stream.start()
        extra_streams = open_wrist_stream(cfg, cams) if args.camera_name != "wrist" else {}
        attach_wrist_refine(args, cfg, twin, policy, extra_streams)
        from robotics.envs.so101.watch import _run_output_root

        run_root = _run_output_root()
        send = not args.dry_run
        max_attempts = args.max_attempts if send else 1
        table_z = float(cfg["twin"].get("table_z", 0.0))
        attempt_dirs = {}

        def run_attempt(attempt_layout, attempt):
            run_dir = prepare_objects_run_dir(
                args,
                cfg,
                twin,
                arm,
                cam_cal,
                stream,
                attempt_layout,
                run_root / f"run_1_try{attempt}",
            )
            attempt_dirs[attempt] = run_dir
            recorder = EpisodeRecorder(run_dir, {stream.name: stream, **extra_streams})
            log_path = args.log if (args.log and attempt == 1) else str(run_dir / "arm_log.npz")
            out = run_real(
                arm,
                twin,
                policy,
                attempt_layout,
                hz=args.hz,
                speed_limit_deg_s=args.speed_limit_deg_s,
                range_margin_deg=cfg["safety"]["range_margin_deg"],
                torque_limit=cfg["safety"]["torque_limit"],
                acceleration=cfg["safety"]["acceleration"],
                max_seconds=args.max_seconds,
                home_tol_deg=args.home_tol_deg,
                stop_event=stop_event,
                log_path=log_path,
                send=send,
                recorder=recorder,
                input_fn=lambda _=None: "",
            )
            print(f"Try {attempt}: {out}")
            write_attempt_meta(
                run_dir,
                attempt,
                max_attempts,
                policy=args.policy,
                outcome=out,
                layout=attempt_layout,
                recorder=recorder,
                arm=arm,
            )
            return out

        def redetect(previous):
            if stop_event.is_set():
                return None
            return redetect_layout(
                arm,
                twin,
                cam_cal,
                stream,
                table_z,
                previous,
                view_poses=None if args.no_clear_view or not send else clear_view_poses(twin),
                go_to=lambda pose: move_clear(arm, twin, pose, stop_event=stop_event),
            )

        try:
            outcome = run_with_retries(
                layout,
                run_attempt,
                redetect,
                max_attempts,
                on_redetect=lambda attempt, out: add_meta_fields(
                    attempt_dirs[attempt], redetect_s=round(out["redetect_s"], 2)
                ),
            )
            layout = outcome.pop("final_layout")
            run_dir = attempt_dirs[outcome["attempt"]]
            print(outcome)
            if trial_logger is not None and not args.dry_run:
                log_yaml_run(
                    args,
                    cfg,
                    twin,
                    arm,
                    cam_cal,
                    stream,
                    layout,
                    outcome,
                    trial_logger,
                    layout_name,
                    args.trial,
                    run_dir=run_dir,
                )
        except (KeyboardInterrupt, StopSession):
            stop_event.set()
            print("Stopped.")
        finally:
            stream.stop()
            for extra in extra_streams.values():
                extra.stop()
            if send:
                try:
                    answer = input("Disable torque? Arm will fall, support it first [y/N]: ")
                except (KeyboardInterrupt, EOFError):
                    answer = ""
                if answer.strip().lower() in ("y", "yes"):
                    arm.disable_torque()
                    print("Torque disabled.")
                else:
                    print("Torque left ON, arm holds position.")
    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
