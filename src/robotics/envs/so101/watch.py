import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from robotics.envs.so101 import perception
from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.clear_view import clear_view_poses, cube_near_arm, move_clear
from robotics.envs.so101.episode_recorder import EpisodeRecorder
from robotics.envs.so101.policy_runner import (
    add_meta_fields,
    home_real_deg,
    near_home,
    redetect_layout,
    run_real_episode,
    run_with_retries,
    write_attempt_meta,
)
from robotics.envs.so101.sim2real_log import (
    StopSession,
    apply_status_reason,
    ask_result,
    judge_after_run,
)
from robotics.envs.so101.task_gen import layout_to_dict
from robotics.envs.so101.task_scene import TaskLayout

WATCH_HZ = 10.0
STABLE_FRACTION = 0.7
STILL_FRACTION = 0.8
ESC_KEY = 27
# The arm at home hides part of the table from the top camera: with no cube in view, park the
# arm in a clear-view pose (clear_view.py) and look again, then go home before the run.
CLEAR_VIEW_AFTER_S = 2.0


def _xy_dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _presence_tuple(det) -> tuple:
    return (
        bool(det["cube"]["present"]),
        bool(det["cylinder"]["present"]),
        bool(det["x"]["present"]),
    )


def _layout_positions(layout: TaskLayout) -> dict:
    out = {"x": layout.x_xy}
    if layout.cube_present:
        out["cube"] = layout.cube_xy
    if layout.cylinder_present:
        out["cylinder"] = layout.cylinder_xy
    return out


class SceneTracker:
    def __init__(self, static_s=2.0, pos_tol_m=0.012):
        self.static_s = float(static_s)
        self.pos_tol_m = float(pos_tol_m)
        self._samples: list[tuple[float, dict]] = []
        self._latched: TaskLayout | None = None

    def update(self, now: float, det: dict) -> None:
        self._samples.append((float(now), det))
        keep_after = now - max(self.static_s * 3.0, 1.0)
        self._samples = [(t, d) for t, d in self._samples if t >= keep_after]

    def stable_layout(self, now: float) -> TaskLayout | None:
        # Detection can be slower than static_s / 2, so the window starts at the newest
        # sample at least static_s old instead of requiring a sample inside the span.
        start = None
        for i, (t, _) in enumerate(self._samples):
            if t <= now - self.static_s + 1e-3:
                start = i
        if start is None:
            return None
        window = self._samples[start:]
        if len(window) < 2:
            return None
        # Majority vote: on the real camera single frames flicker (a missed X, a spurious
        # cylinder), and requiring every frame to agree never latches a scene.
        n = len(window)
        merged = {}
        for key in ("cube", "cylinder", "x"):
            hits = [d[key] for _, d in window if d[key]["present"]]
            if len(hits) < STABLE_FRACTION * n:
                merged[key] = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
                continue
            med = (
                float(np.median([h["xy"][0] for h in hits])),
                float(np.median([h["xy"][1] for h in hits])),
            )
            close = [h for h in hits if _xy_dist(h["xy"], med) <= self.pos_tol_m]
            if len(close) < STILL_FRACTION * len(hits):
                return None
            item = dict(close[-1])
            item["xy"] = med
            merged[key] = item
        if not merged["cube"]["present"] or not merged["x"]["present"]:
            return None
        layout = perception.to_layout(merged)
        if layout is None or not layout.cube_present:
            return None
        return layout

    def latch(self, layout: TaskLayout) -> None:
        self._latched = layout

    def reset_latch(self) -> None:
        self._latched = None

    def is_new(self, layout: TaskLayout, tol_m=0.02) -> bool:
        if self._latched is None:
            return True
        lat = self._latched
        tol = float(tol_m)
        if layout.cube_present != lat.cube_present:
            return True
        if layout.cylinder_present != lat.cylinder_present:
            return True
        if layout.cube_present and _xy_dist(layout.cube_xy, lat.cube_xy) > tol:
            return True
        if layout.cylinder_present and _xy_dist(layout.cylinder_xy, lat.cylinder_xy) > tol:
            return True
        if _xy_dist(layout.x_xy, lat.x_xy) > tol:
            return True
        return False


def _run_output_root() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("outputs/runs") / stamp


def collect_frames(camera_stream, duration_s=1.5, poll_s=0.05) -> list:
    images = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration_s:
        frame, _ts = camera_stream.latest()
        if frame is not None:
            images.append(frame.copy())
        time.sleep(poll_s)
    return images


def after_layout_at_home(arm, twin, cam, camera_stream, cfg, table_z) -> TaskLayout | None:
    home = home_real_deg(twin)
    for _ in range(40):
        measured = arm.read_positions_deg()
        obs = np.array([measured[j] for j in JOINTS], dtype=np.float32)
        if near_home(obs, home, 8.0):
            break
        time.sleep(0.05)
    images = [
        perception.live_frame_to_bgr(im, cam)
        for im in collect_frames(camera_stream, duration_s=1.5)
    ]
    if not images:
        return None
    joints = {j: float(arm.read_positions_deg()[j]) for j in JOINTS}
    det = perception.detect_from_frames(images, cam, twin, joints, table_z)
    return perception.to_layout(det)


def _log_trial_after_episode(
    *,
    trial_logger,
    layout_name,
    trial_index,
    policy_path,
    layout,
    outcome,
    status,
    overlay_path,
    run_dir,
    arm,
    twin,
    cam,
    camera_stream,
    cfg,
    auto_judge,
    result_prompt,
    input_fn,
    print_fn,
):
    auto = {"success": None, "reason": "unknown", "cube_to_x_m": None, "cylinder_shift_m": None}
    if auto_judge and send_ok_for_judge(status):
        after = after_layout_at_home(
            arm, twin, cam, camera_stream, cfg, float(cfg["twin"].get("table_z", 0.0))
        )
        auto = judge_after_run(before=layout, after=after)
    if result_prompt:
        try:
            success, reason, source = ask_result(auto, input_fn=input_fn, print_fn=print_fn)
        except StopSession:
            raise
    else:
        source = "auto"
        success = auto.get("success")
        reason = auto.get("reason", "unknown")
    if source == "auto":
        success, reason = apply_status_reason(auto, status, "auto")
    record = {
        "layout_name": layout_name,
        "trial": trial_index,
        "mode": "watch",
        "policy": policy_path,
        "detected_layout": layout_to_dict(layout),
        "status": status,
        "seconds": round(float(outcome.get("seconds", 0.0)), 3),
        "auto": auto,
        "success": success,
        "reason": reason,
        "source": source,
        "overlay_path": str(overlay_path),
        "run_dir": str(run_dir),
        "attempts": outcome.get("attempts"),
        "cube_lost": bool(outcome.get("cube_lost", False)),
    }
    trial_logger.append(record)


def send_ok_for_judge(status: str) -> bool:
    return status in ("returned_home", "timeout", "unsafe", "stopped", "idle")


def watch_real(
    arm,
    twin,
    cam,
    camera_stream,
    policy,
    cfg,
    hz,
    speed_limit_deg_s,
    range_margin_deg,
    max_seconds,
    home_tol_deg,
    static_s,
    stop_event,
    confirm=False,
    show=True,
    send=True,
    dry_run=False,
    input_fn=input,
    print_fn=print,
    run_root: Path | None = None,
    trial_logger=None,
    layout_name: str | None = None,
    trial_index: int = 1,
    auto_judge: bool = True,
    max_runs: int | None = None,
    result_prompt: bool = True,
    policy_path: str = "",
    extra_streams: dict | None = None,
    record_hz: float = 10.0,
    max_attempts: int = 3,
    clear_view: bool = True,
) -> None:
    table_z = float(cfg["twin"].get("table_z", 0.0))
    home = home_real_deg(twin)
    tracker = SceneTracker(static_s=static_s)
    run_root = run_root or _run_output_root()
    run_root.mkdir(parents=True, exist_ok=True)
    run_idx = 0
    episodes_done = 0
    do_send = send and not dry_run
    record_streams = {getattr(camera_stream, "name", "top"): camera_stream}
    record_streams.update(extra_streams or {})
    period = 1.0 / WATCH_HZ
    next_tick = time.monotonic()
    warned_pose = False
    view_poses = clear_view_poses(twin) if clear_view else []
    view_pose = None
    view_tried = 0
    cube_absent_since = None

    def go_to(pose):
        return move_clear(arm, twin, pose, stop_event=stop_event, print_fn=print_fn)

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.05))
                continue
            next_tick += period
            frame, _ts = camera_stream.latest()
            if frame is None:
                continue
            measured = arm.read_positions_deg()
            obs = np.array([measured[j] for j in JOINTS], dtype=np.float32)
            pose_ref = home if view_pose is None else view_pose
            if not near_home(obs, pose_ref, home_tol_deg):
                if not warned_pose:
                    print_fn(
                        "Arm not near home: move to the task home pose before scene detection runs."
                    )
                    warned_pose = True
                continue
            warned_pose = False
            joints = {j: float(measured[j]) for j in JOINTS}
            frame = perception.live_frame_to_bgr(frame, cam)
            det = perception.detect_scene(frame, cam, twin, joints, table_z)
            tracker.update(now, det)
            overlay = perception.overlay(frame, det, cam, table_z)
            if show:
                cv2.imshow("so101 watch", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key == ESC_KEY:
                    stop_event.set()
                    break
            if do_send and clear_view:
                cube_seen = det["cube"]["present"] and not (
                    view_pose is None
                    and cube_near_arm(twin, joints, cam, det["cube"]["xy"], table_z)
                )
                if cube_seen:
                    cube_absent_since = None
                else:
                    cube_absent_since = cube_absent_since or now
                    waited = now - cube_absent_since >= CLEAR_VIEW_AFTER_S
                    if view_tried < len(view_poses):
                        if waited:
                            view_pose = view_poses[view_tried]
                            view_tried += 1
                            print_fn(
                                f"No cube in view: parking the arm out of the top camera view "
                                f"(pose {view_tried}/{len(view_poses)})."
                            )
                            if not go_to(view_pose):
                                view_pose = None
                                go_to(home)
                            tracker = SceneTracker(static_s=static_s)
                            cube_absent_since = None
                            next_tick = time.monotonic()
                        continue
                    if view_pose is not None and waited:
                        print_fn("Still no cube: back to home.")
                        view_pose = None
                        go_to(home)
                        tracker = SceneTracker(static_s=static_s)
                        cube_absent_since = None
                        next_tick = time.monotonic()
                        continue
            layout = tracker.stable_layout(now)
            if layout is None or not tracker.is_new(layout):
                continue
            if confirm:
                print_fn("Stable scene detected:")
                for key in ("cube", "cylinder", "x"):
                    item = det[key]
                    if item["present"]:
                        print_fn(f"  {key}: xy={item['xy']} score={item['score']:.3f}")
                    else:
                        print_fn(f"  {key}: absent")
                try:
                    answer = input_fn("Enter to run policy, anything else to skip: ")
                except (KeyboardInterrupt, EOFError):
                    tracker.latch(layout)
                    continue
                if answer != "":
                    tracker.latch(layout)
                    continue
            else:
                print_fn(
                    f"Run scene cube={layout.cube_xy} x={layout.x_xy} "
                    f"cylinder={'yes' if layout.cylinder_present else 'no'}"
                )
            if view_pose is not None:
                print_fn("Scene seen from the side pose: back to home before the run.")
                view_pose = None
                go_to(home)
                next_tick = time.monotonic()
            view_tried = 0
            cube_absent_since = None
            run_idx += 1
            attempt_dirs = {}

            def run_attempt(
                attempt_layout, attempt, run_idx=run_idx, first_overlay=overlay, dirs=attempt_dirs
            ):
                run_dir = run_root / f"run_{run_idx}_try{attempt}"
                run_dir.mkdir(parents=True, exist_ok=True)
                dirs[attempt] = run_dir
                if attempt == 1:
                    cv2.imwrite(str(run_dir / "overlay.png"), first_overlay)
                perception.layout_to_objects_yaml(attempt_layout, run_dir / "objects.yaml")
                log_path = run_dir / "arm_log.npz"
                recorder = EpisodeRecorder(run_dir, record_streams, hz=record_hz)
                recorder.start()
                try:
                    out = run_real_episode(
                        arm,
                        twin,
                        policy,
                        attempt_layout,
                        hz=hz,
                        speed_limit_deg_s=speed_limit_deg_s,
                        range_margin_deg=range_margin_deg,
                        max_seconds=max_seconds,
                        stop_event=stop_event,
                        send=do_send,
                        log_path=str(log_path) if do_send or dry_run else None,
                        print_fn=print_fn,
                    )
                finally:
                    recorder.stop()
                write_attempt_meta(
                    run_dir,
                    attempt,
                    max_attempts if do_send else 1,
                    policy=policy_path or "unknown",
                    outcome=out,
                    layout=attempt_layout,
                    recorder=recorder,
                    arm=arm,
                )
                print_fn(f"Episode {run_idx} try {attempt}: {out}")
                return out

            def redetect(previous):
                if stop_event.is_set():
                    return None
                return redetect_layout(
                    arm,
                    twin,
                    cam,
                    camera_stream,
                    table_z,
                    previous,
                    view_poses=view_poses if do_send else None,
                    go_to=go_to,
                )

            outcome = run_with_retries(
                layout,
                run_attempt,
                redetect,
                max_attempts if do_send else 1,
                print_fn=print_fn,
                on_redetect=lambda attempt, out, dirs=attempt_dirs: add_meta_fields(
                    dirs[attempt], redetect_s=round(out["redetect_s"], 2)
                ),
            )
            layout = outcome.pop("final_layout")
            run_dir = attempt_dirs[outcome["attempt"]]
            status = outcome.get("status", "timeout")
            print_fn(f"Episode {run_idx}: {outcome}")
            episodes_done += 1
            if trial_logger is not None and send and not dry_run:
                _log_trial_after_episode(
                    trial_logger=trial_logger,
                    layout_name=layout_name or "ad_hoc",
                    trial_index=trial_index if max_runs == 1 else trial_index + episodes_done - 1,
                    policy_path=policy_path,
                    layout=layout,
                    outcome=outcome,
                    status=status,
                    overlay_path=attempt_dirs[1] / "overlay.png",
                    run_dir=run_dir,
                    arm=arm,
                    twin=twin,
                    cam=cam,
                    camera_stream=camera_stream,
                    cfg=cfg,
                    auto_judge=auto_judge,
                    result_prompt=result_prompt,
                    input_fn=input_fn,
                    print_fn=print_fn,
                )
            tracker.latch(layout)
            if max_runs is not None and episodes_done >= max_runs:
                break
            if stop_event.is_set():
                break
    except (KeyboardInterrupt, StopSession):
        stop_event.set()
        raise
    finally:
        if show:
            try:
                cv2.destroyWindow("so101 watch")
            except cv2.error:
                pass
