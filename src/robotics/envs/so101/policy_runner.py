import math
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.rollout import IDLE_STEPS, POLICY_TAIL_STEPS
from robotics.envs.so101.safety import clamp_to_ranges, describe_violations, limit_step
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import scene_vector
from robotics.envs.so101.task_scene import HOME_CTRL, TaskLayout
from robotics.envs.so101.twin import tip_position


def load_objects_yaml(path) -> TaskLayout:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        data = {}
    cube = data.get("cube")
    cylinder = data.get("cylinder")
    x = data.get("x")
    if not isinstance(x, dict) or "xy" not in x:
        raise ValueError("objects yaml requires x with xy")
    x_xy = tuple(float(v) for v in x["xy"])
    cube_present = cube is not None
    cylinder_present = cylinder is not None
    default = TaskLayout()
    if cube_present:
        cube_xy = tuple(float(v) for v in cube["xy"])
        cube_yaw = math.radians(float(cube.get("yaw_deg", 0.0)))
    else:
        cube_xy = default.cube_xy
        cube_yaw = 0.0
    if cylinder_present:
        cylinder_xy = tuple(float(v) for v in cylinder["xy"])
    else:
        cylinder_xy = default.cylinder_xy
    return TaskLayout(
        cube_xy=cube_xy,
        cube_yaw=cube_yaw,
        cylinder_xy=cylinder_xy,
        x_xy=x_xy,
        cube_present=cube_present,
        cylinder_present=cylinder_present,
    )


def home_real_deg(twin) -> np.ndarray:
    named = dict(zip(JOINTS, HOME_CTRL, strict=True))
    real = twin.to_real_deg(named)
    return np.array([real[name] for name in JOINTS], dtype=np.float64)


def near_home(measured_deg, home_deg, tol_deg) -> bool:
    measured = np.asarray(measured_deg, dtype=np.float64)
    home = np.asarray(home_deg, dtype=np.float64)
    return float(np.max(np.abs(measured - home))) <= float(tol_deg)


HOME_LEFT_THRESH_DEG = 15.0
HOME_RETURN_TOL_DEG = 6.0
HOME_RETURN_HOLD_S = 1.5
IDLE_REAL_MAX_S = 4.0


ROLL_LIMIT_DEG = 60.0
GRIPPER_HOLD_RANGE_DEG = (-60.0, -36.0)
SIM_GRIPPER_HOLD_DEG = -40.4


def real_obs_for_policy(obs):
    # Lab 2026-11-27: the real gripper stops on the cube anywhere from -45 to -51 deg (sim: -40.4)
    # and is -64 when empty. Off the sim value the policy thinks the grasp missed and hovers.
    out = np.array(obs, dtype=np.float32, copy=True)
    if GRIPPER_HOLD_RANGE_DEG[0] < out[5] < GRIPPER_HOLD_RANGE_DEG[1]:
        out[5] = SIM_GRIPPER_HOLD_DEG
    return out


# Lab 2026-11-27 run 20261127_195813: the expert closed beside the cube, the gripper read
# -59 deg (hold on the cube -42..-47, empty -64) and it carried an empty gripper.
GRIPPER_CLOSED_TARGET_DEG = -35.0
MISS_CLOSED_HOLD_S = 0.8
MISS_EMPTY_DEG = -55.0
RECOVER_OPEN_DEG = -20.0
RECOVER_OPEN_S = 1.0
RECOVER_LIFT_M = 0.06
RECOVER_LIFT_FALLBACK_DEG = 12.0
RECOVER_TIMEOUT_S = 6.0
RECOVER_TRANSIT_ABOVE_TABLE_M = 0.10
RECOVER_LIFT_MAX_M = 0.12
RECOVER_LIFT_MIN_M = 0.02
RECOVER_LIFT_MAX_JOINT_DEG = 70.0
RECOVER_HOME_SPEED_DEG_S = 35.0
RECOVER_HOME_TOL_DEG = 4.0
REDETECT_AT_DEG = HOME_RETURN_TOL_DEG
REDETECT_SETTLE_S = 0.3
REDETECT_COLLECT_S = 0.5
REDETECT_MAX_FRAMES = 3
LIFT_JOINTS = ("shoulder_lift", "elbow_flex")

MAX_LEAD_DEG = {"gripper": 35.0}
DEFAULT_MAX_LEAD_DEG = 15.0


def safe_command(measured, target, ranges, margin_deg, max_step_deg, twin, previous=None):
    clamped = clamp_to_ranges(target, ranges, margin_deg, current=measured)
    # Rate-limit against the previous command, not the measured pose: a loaded servo sags
    # and a goal only one step ahead of it never moves (or never squeezes the cube).
    command = limit_step(previous if previous is not None else measured, clamped, max_step_deg)
    if previous is not None:
        command = {
            j: measured[j]
            + max(
                -MAX_LEAD_DEG.get(j, DEFAULT_MAX_LEAD_DEG),
                min(MAX_LEAD_DEG.get(j, DEFAULT_MAX_LEAD_DEG), v - measured[j]),
            )
            for j, v in command.items()
        }
    # The sim home pose (shoulder_lift -1.8 rad) lies past the model joint limit (-1.745 rad),
    # so targets near home are clamped into the model range instead of rejected.
    model_ranges = twin.model_ranges_deg()
    command = {
        j: min(max(v, model_ranges[j][0] + 0.05), model_ranges[j][1] - 0.05)
        if j in model_ranges
        else v
        for j, v in command.items()
    }
    # Wrist camera cable: never roll more than ROLL_LIMIT_DEG from the home roll (a 180 deg
    # flip near the base tears the cable).
    if "wrist_roll" in command and hasattr(twin, "to_real_deg"):
        home_roll = float(home_real_deg(twin)[JOINTS.index("wrist_roll")])
        command["wrist_roll"] = min(
            max(command["wrist_roll"], home_roll - ROLL_LIMIT_DEG), home_roll + ROLL_LIMIT_DEG
        )
    if not twin.is_pose_safe(command):
        return None
    return command


def _radial_z(twin, joints):
    xyz = tip_position(twin, joints)
    return np.array([math.hypot(xyz[0], xyz[1]), xyz[2]], dtype=np.float64)


def _solve_lift(twin, joints, dz):
    pose = dict(joints)
    want = _radial_z(twin, pose) + np.array([0.0, dz])
    for _ in range(25):
        cur = _radial_z(twin, pose)
        err = want - cur
        if float(np.linalg.norm(err)) < 0.002:
            break
        jac = np.zeros((2, 2))
        for k, name in enumerate(LIFT_JOINTS):
            probe = dict(pose)
            probe[name] += 1.0
            jac[:, k] = _radial_z(twin, probe) - cur
        step = np.clip(np.linalg.lstsq(jac, err, rcond=None)[0], -5.0, 5.0)
        for k, name in enumerate(LIFT_JOINTS):
            pose[name] += float(step[k])
    return pose, float(np.linalg.norm(want - _radial_z(twin, pose)))


def lift_pose(twin, joints, dz=RECOVER_LIFT_M) -> dict:
    # Straight up: keep the tip's radius (pan is fixed) and raise z, solving shoulder_lift and
    # elbow_flex on the twin. Near the table a few cm of lift take 40+ deg of joint motion, so
    # try the full dz first and settle for the largest reachable lift. Without a usable twin,
    # shoulder_lift - 12 deg lifts about 6 cm.
    fallback = dict(joints)
    fallback["shoulder_lift"] -= RECOVER_LIFT_FALLBACK_DEG
    if not hasattr(twin, "set_joints_deg"):
        return fallback
    try:
        saved = twin.data.qpos.copy()
        try:
            candidates = [dz - k * 0.01 for k in range(int(round(dz / 0.01)) + 1)]
            for want_dz in candidates:
                if want_dz < RECOVER_LIFT_MIN_M:
                    break
                pose, final_err = _solve_lift(twin, joints, want_dz)
                moved = max(abs(pose[j] - joints[j]) for j in LIFT_JOINTS)
                if final_err <= 0.015 and moved <= RECOVER_LIFT_MAX_JOINT_DEG:
                    return pose
        finally:
            twin.data.qpos[:] = saved
    except Exception:
        return fallback
    return fallback


def _step_ok(twin, current, nxt) -> bool:
    if twin.is_pose_safe(nxt):
        return True
    # Backing off from a pose already inside the table margin is fine while it does not get
    # closer to the table (2 mm slack for the opening jaw).
    if hasattr(twin, "table_clearance_m"):
        return twin.table_clearance_m(nxt) >= twin.table_clearance_m(current) - 0.002
    return False


def _ramp_goal(arm, twin, target, hz, max_step_deg, range_margin_deg, stop_event, timeout_s):
    ranges = arm.calibrated_ranges_deg()
    goal = dict(arm.read_positions_deg())
    target = clamp_to_ranges(target, ranges, range_margin_deg, current=goal)
    model_ranges = twin.model_ranges_deg()
    target = {
        j: min(max(v, model_ranges[j][0] + 0.05), model_ranges[j][1] - 0.05)
        if j in model_ranges
        else v
        for j, v in target.items()
    }
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return False
        nxt = limit_step(goal, target, max_step_deg)
        if not _step_ok(twin, goal, nxt):
            return False
        arm.set_goal_deg(nxt)
        goal = nxt
        if all(abs(goal[j] - target[j]) < 1e-6 for j in target):
            return True
        time.sleep(1.0 / hz)
    return False


def _reach_limit_text(limit_fn, which) -> str:
    # limit_fn(which) -> radius (m) the expert still reaches at this object's angle, or None.
    try:
        limit = limit_fn(which) if limit_fn is not None else None
    except Exception:
        limit = None
    return f" (reachable up to r={limit:.2f} m at this angle)" if limit is not None else ""


def refusal_message(status, layout, limit_fn=None) -> str | None:
    if not (status.startswith("refused") or status == "gave_up"):
        return None
    cube_r = math.hypot(layout.cube_xy[0], layout.cube_xy[1]) if layout.cube_present else 0.0
    x_r = math.hypot(layout.x_xy[0], layout.x_xy[1])
    if status == "refused_cube_reach":
        return (
            f"REFUSED: cube out of reach at r={cube_r:.2f} m, "
            f"move it closer to the base{_reach_limit_text(limit_fn, 'cube')}"
        )
    if status == "refused_x_reach":
        return (
            f"REFUSED: X out of reach at r={x_r:.2f} m, "
            f"move the X closer to the base{_reach_limit_text(limit_fn, 'x')}"
        )
    if status == "refused_unverified_shift":
        return (
            "REFUSED: the wrist camera correction was large and could not be verified, "
            "re-place the cube and try again"
        )
    if status == "refused_roll":
        return (
            "REFUSED: no grasp face inside the wrist roll window, "
            "turn the cube about 45 deg and place it again"
        )
    return f"REFUSED ({status}): the expert gave up on this layout, re-place the cube"


def _grasp_point(twin, pose, grasp_point_m=None):
    from robotics.envs.so101.scripted import GRASP_POINT_GRIPPER_M

    offset = GRASP_POINT_GRIPPER_M if grasp_point_m is None else np.asarray(grasp_point_m, float)
    twin.set_joints_deg(pose)
    body = twin.data.body("gripper")
    return body.xpos + body.xmat.reshape(3, 3) @ offset


def _tip_to_cube_note(twin, pose, layout, grasp_point_m=None) -> str:
    # The grasp point (jaw centre the expert aims with), not the closed-jaw tip.
    try:
        point = _grasp_point(twin, pose, grasp_point_m)
    except Exception:
        return "Grasp point to cube xy error: unavailable"
    dx = point[0] - layout.cube_xy[0]
    dy = point[1] - layout.cube_xy[1]
    return (
        f"Grasp point to cube xy error: dx={dx * 1000:+.0f} mm dy={dy * 1000:+.0f} mm "
        f"(grasp point {point[0]:.3f}, {point[1]:.3f}; "
        f"cube {layout.cube_xy[0]:.3f}, {layout.cube_xy[1]:.3f})"
    )


def _is_home(arm, home) -> bool:
    measured = arm.read_positions_deg()
    return near_home([measured[j] for j in JOINTS], home, HOME_RETURN_TOL_DEG)


def pose_step_check(twin):
    # Per-step guard for autonomous joint-space moves: (previous goal, next goal) -> safe?
    return lambda current, nxt: _step_ok(twin, current, nxt)


def _recover_lift_dz(twin, pose) -> float:
    try:
        height = tip_position(twin, pose)[2] - float(twin.table_z)
    except Exception:
        return RECOVER_LIFT_M
    want = RECOVER_TRANSIT_ABOVE_TABLE_M - height
    return float(min(max(want, RECOVER_LIFT_M), RECOVER_LIFT_MAX_M))


def back_off_and_home(
    arm,
    twin,
    hz,
    speed_limit_deg_s,
    range_margin_deg,
    stop_event,
    print_fn=print,
    reason="",
    timings=None,
) -> bool:
    max_step = float(speed_limit_deg_s) / float(hz)
    pose = dict(arm.read_positions_deg())
    home = home_real_deg(twin)
    step_check = pose_step_check(twin)
    # Still at home (e.g. a refused or idle policy): nothing to back off from.
    if near_home([pose[j] for j in JOINTS], home, HOME_LEFT_THRESH_DEG):
        return move_to_home(
            arm, home, stop_event=stop_event, print_fn=print_fn, step_check=step_check
        ) and _is_home(arm, home)
    # Lift straight up first (a held cube comes with the gripper), only then open above the table.
    print_fn(f"{reason or 'Episode ended'}: lifting straight up, then opening the gripper.")
    t_lift = time.monotonic()
    lifted = lift_pose(twin, pose, dz=_recover_lift_dz(twin, pose))
    if not _ramp_goal(
        arm, twin, lifted, hz, max_step, range_margin_deg, stop_event, RECOVER_TIMEOUT_S
    ):
        if stop_event is None or not stop_event.is_set():
            print_fn("Back off: lift failed, holding; move the arm by hand.")
            arm.set_goal_deg(dict(arm.read_positions_deg()))
        return False
    opened = dict(arm.read_positions_deg())
    opened["gripper"] = RECOVER_OPEN_DEG
    if not _ramp_goal(
        arm, twin, opened, hz, max_step, range_margin_deg, stop_event, RECOVER_OPEN_S
    ):
        print_fn("Back off: gripper open did not finish, continuing.")
    t_open = time.monotonic()
    while time.monotonic() - t_open < RECOVER_OPEN_S:
        if stop_event is not None and stop_event.is_set():
            return False
        if arm.read_positions_deg()["gripper"] > RECOVER_OPEN_DEG - 10.0:
            break
        time.sleep(1.0 / hz)
    if timings is not None:
        timings["lift_s"] = t_open - t_lift
        timings["open_s"] = time.monotonic() - t_open
    reached = move_to_home(
        arm,
        home,
        speed_deg_s=min(float(speed_limit_deg_s), RECOVER_HOME_SPEED_DEG_S),
        hz=hz,
        tol_deg=RECOVER_HOME_TOL_DEG,
        stop_event=stop_event,
        print_fn=print_fn,
        step_check=step_check,
    )
    return bool(reached) and _is_home(arm, home)


# Every non-success end backs off and goes home (lab 2026-11-27: an unsafe stop without a grasp
# left the arm on the table and watch mode waited for home forever). "stopped" (user) holds.
BACK_OFF_STATUSES = ("unsafe", "timeout", "missed_grasp", "refused")


def should_retry(outcome: dict) -> bool:
    status = outcome.get("status")
    return status == "missed_grasp" or (status == "unsafe" and bool(outcome.get("grasp_attempted")))


def run_with_retries(
    first_layout, run_attempt, redetect, max_attempts, print_fn=print, on_redetect=None
) -> dict:
    # run_attempt(layout, attempt) -> outcome; redetect(previous_layout) -> TaskLayout | None;
    # on_redetect(attempt, outcome) runs once outcome["redetect_s"] is known (meta.json update).
    layout = first_layout
    history = []
    outcome = {"status": "stopped", "seconds": 0.0}
    ungrasped_unsafe_retried = False
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        outcome = dict(run_attempt(layout, attempt))
        outcome["attempt"] = attempt
        history.append(outcome.get("status"))
        retry = should_retry(outcome)
        if outcome.get("recovered") is False:
            print_fn("Arm did not get back home: not retrying, move it home by hand.")
            break
        # An unsafe stop before any grasp gets one retry from a fresh look.
        if not retry and outcome.get("status") == "unsafe" and not ungrasped_unsafe_retried:
            retry = True
            ungrasped_unsafe_retried = True
        if not retry:
            break
        if attempt >= max_attempts:
            print_fn(f"Missed after {attempt} attempts: giving up.")
            break
        t_redetect = time.monotonic()
        new_layout = redetect(layout)
        outcome["redetect_s"] = time.monotonic() - t_redetect
        if on_redetect is not None:
            on_redetect(attempt, outcome)
        print_fn(f"Re-detect took {outcome['redetect_s']:.1f} s.")
        if new_layout is None or not new_layout.cube_present:
            print_fn("Cube no longer detected after the miss: stopping.")
            outcome["cube_lost"] = True
            break
        print_fn(
            f"Retry {attempt + 1}/{max_attempts}: cube now at "
            f"({new_layout.cube_xy[0]:.3f}, {new_layout.cube_xy[1]:.3f})"
        )
        layout = new_layout
    outcome["attempts"] = history
    outcome["final_layout"] = layout
    return outcome


def _detect_cube_now(arm, twin, cam, camera_stream, table_z, collect_s):
    from robotics.envs.so101 import perception

    time.sleep(REDETECT_SETTLE_S)
    frames = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < collect_s:
        frame, _ts = camera_stream.latest()
        if frame is not None:
            frames.append(perception.live_frame_to_bgr(frame.copy(), cam))
        time.sleep(0.05)
    if not frames:
        return None
    # One detection costs about 1.5 s: spread a few frames over the window instead of all of them.
    picks = np.linspace(0, len(frames) - 1, min(REDETECT_MAX_FRAMES, len(frames))).round()
    frames = [frames[int(i)] for i in picks]
    joints = {j: float(v) for j, v in arm.read_positions_deg().items()}
    return perception.detect_from_frames(frames, cam, twin, joints, table_z)


def redetect_layout(
    arm,
    twin,
    cam,
    camera_stream,
    table_z,
    previous,
    collect_s=REDETECT_COLLECT_S,
    print_fn=print,
    view_poses=None,
    go_to=None,
):
    # view_poses (real deg arrays) + go_to(pose) -> bool: when home shows no cube, look again
    # from each clear-view pose (arm out of the top camera's view of the table), then go home.
    from robotics.envs.so101 import perception

    home = home_real_deg(twin)
    at_home = False
    for _ in range(40):
        measured = arm.read_positions_deg()
        if near_home([measured[j] for j in JOINTS], home, REDETECT_AT_DEG):
            at_home = True
            break
        time.sleep(0.05)
    if not at_home:
        print_fn("Re-detect: arm not back at home, the arm would be in the camera view.")
        return None
    det = _detect_cube_now(arm, twin, cam, camera_stream, table_z, collect_s)
    if det is None:
        return None
    hidden = not det["cube"]["present"]
    if det["cube"]["present"] and view_poses and go_to is not None:
        from robotics.envs.so101.clear_view import cube_near_arm

        joints = {j: float(v) for j, v in arm.read_positions_deg().items()}
        hidden = cube_near_arm(twin, joints, cam, det["cube"]["xy"], table_z)
    if hidden and view_poses and go_to is not None:
        try:
            for pose in view_poses:
                print_fn("Re-detect: no cube at home, looking from the clear-view pose.")
                if not go_to(pose):
                    break
                seen = _detect_cube_now(arm, twin, cam, camera_stream, table_z, collect_s)
                if seen is not None and seen["cube"]["present"]:
                    det = seen
                    break
        finally:
            go_to(home)
    if not det["x"]["present"]:
        det = dict(det)
        det["x"] = {"present": True, "xy": tuple(previous.x_xy), "yaw": 0.0, "score": 0.0}
    # The X does not move between tries: a "cube" on it is the tape, not the cube.
    cube = dict(det["cube"])
    prev_on_x = previous.cube_present and (
        math.hypot(previous.cube_xy[0] - previous.x_xy[0], previous.cube_xy[1] - previous.x_xy[1])
        < perception.CUBE_X_MIN_DIST_M
    )
    if not prev_on_x and perception.drop_cube_on_x(cube, previous.x_xy):
        print_fn("Re-detect: cube candidate sits on the X tape, ignoring it.")
    det = dict(det)
    det["cube"] = cube
    if not det["cube"]["present"]:
        return None
    return perception.to_layout(det)


def write_attempt_meta(run_dir, attempt, max_attempts, **kwargs):
    import json

    from robotics.envs.so101.episode_recorder import write_run_meta

    path = write_run_meta(run_dir, **kwargs)
    meta = json.loads(path.read_text())
    meta["attempt"] = int(attempt)
    meta["max_attempts"] = int(max_attempts)
    meta["grasp_attempted"] = bool(kwargs["outcome"].get("grasp_attempted", False))
    for key in ("phases", "refine", "recovered", "refusal"):
        meta[key] = kwargs["outcome"].get(key)
    path.write_text(json.dumps(meta, indent=2, default=float))
    return path


def add_meta_fields(run_dir, **fields):
    import json

    path = Path(run_dir) / "meta.json"
    meta = json.loads(path.read_text())
    meta.update(fields)
    path.write_text(json.dumps(meta, indent=2, default=float))
    return path


def run_sim(
    policy,
    layout,
    physics=None,
    max_steps=700,
    viewer_factory=None,
    realtime=False,
) -> dict:
    env = TaskEnv()
    env.reset(layout, physics)
    viewer = viewer_factory(env.model, env.data) if viewer_factory is not None else None
    policy.reset()
    scene = scene_vector(layout)
    step_limit = IDLE_STEPS if not layout.cube_present else max_steps
    tail = 0
    t0 = time.monotonic()
    for step in range(step_limit):
        obs = env.joints_deg()
        target = policy.act(obs, scene)
        env.step(env.real_to_model(target))
        if viewer is not None:
            viewer.sync()
        if realtime:
            elapsed = time.monotonic() - t0
            target_t = (step + 1) * env.dt
            if target_t > elapsed:
                time.sleep(target_t - elapsed)
        if not layout.cube_present:
            if step + 1 >= IDLE_STEPS:
                break
            continue
        if env.done_step is not None and env.at_home():
            tail += 1
            if tail >= POLICY_TAIL_STEPS:
                break
    outcome = env.outcome()
    outcome["steps"] = env.steps
    return outcome


def run_real_episode(
    arm,
    twin,
    policy,
    layout,
    hz,
    speed_limit_deg_s,
    range_margin_deg,
    max_seconds,
    stop_event,
    send=True,
    log_path=None,
    print_fn=print,
) -> dict:
    scene = scene_vector(layout)
    home = home_real_deg(twin)
    max_seconds = float(max_seconds)
    if layout.cube_present:
        cube_r = math.hypot(layout.cube_xy[0], layout.cube_xy[1])
        print_fn(f"Cube radius from base: r={cube_r:.3f} m")
    if not layout.cube_present:
        max_seconds = min(max_seconds, IDLE_REAL_MAX_S)
    max_step_deg = float(speed_limit_deg_s) / float(hz)
    period = 1.0 / float(hz)
    log_times = []
    log_measured = []
    log_target = []
    log_command = []
    last_measured = arm.read_positions_deg()
    previous_command = dict(last_measured)
    policy.reset()
    status = "timeout"
    left_home = False
    home_return_since = None
    closed_since = None
    grasp_attempted = False
    refusal_note = None
    t_start = time.monotonic()
    t_close = None
    t_end_loop = None
    next_tick = t_start
    try:
        while not stop_event.is_set():
            now = time.monotonic()
            if now - t_start >= max_seconds:
                if not layout.cube_present:
                    status = "idle"
                break
            if now < next_tick:
                time.sleep(min(next_tick - now, 0.05))
                continue
            next_tick += period
            measured = arm.read_positions_deg()
            last_measured = dict(measured)
            obs = np.array([measured[j] for j in JOINTS], dtype=np.float32)
            dev = float(np.max(np.abs(obs - home)))
            if dev > HOME_LEFT_THRESH_DEG:
                left_home = True
            if left_home and near_home(obs, home, HOME_RETURN_TOL_DEG):
                if home_return_since is None:
                    home_return_since = now
                elif now - home_return_since >= HOME_RETURN_HOLD_S:
                    status = "returned_home"
                    break
            else:
                home_return_since = None
            target = policy.act(real_obs_for_policy(obs), scene)
            next_tick = max(next_tick, time.monotonic())
            target_dict = dict(zip(JOINTS, (float(v) for v in target), strict=True))
            expert_status = str(getattr(policy, "status", "active"))
            refusal_note = (
                refusal_message(expert_status, layout, getattr(policy, "reach_limit_m", None))
                if layout.cube_present
                else None
            )
            if refusal_note is not None:
                print_fn(refusal_note)
                status = "refused"
                break
            if layout.cube_present and target_dict["gripper"] < GRIPPER_CLOSED_TARGET_DEG:
                if closed_since is None:
                    closed_since = now
                if t_close is None:
                    t_close = now
                grasp_attempted = True
            else:
                closed_since = None
            # An empty close (or a cube dropped while carrying) reads below the hold range.
            if (
                closed_since is not None
                and now - closed_since >= MISS_CLOSED_HOLD_S
                and float(obs[JOINTS.index("gripper")]) < MISS_EMPTY_DEG
            ):
                print_fn(
                    f"Missed grasp: gripper {float(obs[JOINTS.index('gripper')]):.1f} deg "
                    f"< {MISS_EMPTY_DEG} deg with the gripper closed"
                )
                print_fn(
                    _tip_to_cube_note(
                        twin, measured, layout, getattr(policy, "grasp_point_m", None)
                    )
                )
                log_times.append(now - t_start)
                log_measured.append(obs.copy())
                log_target.append(np.asarray(target, dtype=np.float32).copy())
                log_command.append(obs.copy())
                status = "missed_grasp"
                break
            command = safe_command(
                measured,
                target_dict,
                arm.calibrated_ranges_deg(),
                range_margin_deg,
                max_step_deg,
                twin,
                previous=previous_command,
            )
            log_times.append(now - t_start)
            log_measured.append(obs.copy())
            log_target.append(target.copy())
            if command is None:
                margins = twin.safety_margins(target_dict)
                print_fn(f"Command rejected: {describe_violations(margins)}")
                if send:
                    arm.set_goal_deg(measured)
                log_command.append(np.array([measured[j] for j in JOINTS], dtype=np.float32))
                status = "unsafe"
                break
            previous_command = dict(command)
            cmd_arr = np.array([command[j] for j in JOINTS], dtype=np.float32)
            log_command.append(cmd_arr)
            if send:
                arm.set_goal_deg(command)
        else:
            status = "stopped"
    except KeyboardInterrupt:
        status = "stopped"
        raise
    finally:
        if send and status in ("timeout", "unsafe", "stopped", "missed_grasp"):
            try:
                hold = arm.read_positions_deg()
            except Exception:
                hold = last_measured
            arm.set_goal_deg(hold)
    t_end_loop = time.monotonic()
    recovered = None
    timings = {}
    if send and status in BACK_OFF_STATUSES and not stop_event.is_set():
        recovered = back_off_and_home(
            arm,
            twin,
            hz,
            speed_limit_deg_s,
            range_margin_deg,
            stop_event,
            print_fn=print_fn,
            reason=status,
            timings=timings,
        )
        if not recovered and status != "refused" and not stop_event.is_set():
            status = "unsafe"
    t_done = time.monotonic()
    if t_close is not None:
        timings["approach_s"] = t_close - t_start
        timings["grasp_s"] = t_end_loop - t_close
    else:
        timings["approach_s"] = t_end_loop - t_start
    timings["back_off_s"] = t_done - t_end_loop
    print_fn(
        "Phase times: "
        + ", ".join(f"{k[:-2]} {v:.1f} s" for k, v in timings.items() if k.endswith("_s"))
    )
    if log_path is not None and log_times:
        np.savez(
            log_path,
            time=np.asarray(log_times, dtype=np.float64),
            measured=np.asarray(log_measured, dtype=np.float32),
            target=np.asarray(log_target, dtype=np.float32),
            command=np.asarray(log_command, dtype=np.float32),
        )
    refine_log = getattr(getattr(policy, "expert", None), "refine_log", [])
    return {
        "status": status,
        "seconds": time.monotonic() - t_start,
        "grasp_attempted": grasp_attempted,
        "recovered": recovered,
        "refusal": refusal_note,
        "phases": {k: round(float(v), 2) for k, v in timings.items()},
        "refine": [dict(info) for info in refine_log],
    }


def move_to_home(
    arm,
    home_deg_array,
    speed_deg_s=20.0,
    hz=25.0,
    tol_deg=2.0,
    timeout_s=15.0,
    stop_event=None,
    print_fn=print,
    step_check=None,
):
    # step_check(previous goal dict, next goal dict) -> bool: refuses an unsafe step, the arm then
    # holds where it is and the move returns False.
    ranges = arm.calibrated_ranges_deg()
    target = np.array(
        [min(max(home_deg_array[i], ranges[j][0]), ranges[j][1]) for i, j in enumerate(JOINTS)],
        dtype=np.float64,
    )
    max_step = speed_deg_s / hz
    deadline = time.monotonic() + timeout_s
    measured = arm.read_positions_deg()
    # Ramp the goal itself (not measured + step): a goal only one step ahead of a loaded
    # servo is inside its deadband and the joint never moves.
    goal = np.array([measured[j] for j in JOINTS], dtype=np.float64)
    error = target - goal
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return False
        previous = goal
        goal = goal + np.clip(target - goal, -max_step, max_step)
        goal_dict = {j: float(goal[i]) for i, j in enumerate(JOINTS)}
        if step_check is not None and not step_check(
            {j: float(previous[i]) for i, j in enumerate(JOINTS)}, goal_dict
        ):
            print_fn("move_to_home: next step fails the pose safety check, holding.")
            arm.set_goal_deg(dict(arm.read_positions_deg()))
            return False
        arm.set_goal_deg(goal_dict)
        measured = arm.read_positions_deg()
        current = np.array([measured[j] for j in JOINTS], dtype=np.float64)
        error = target - current
        if np.all(goal == target) and np.all(np.abs(error) <= tol_deg):
            return True
        time.sleep(1.0 / hz)
    worst = {j: round(float(error[i]), 1) for i, j in enumerate(JOINTS)}
    print_fn(f"move_to_home: goal sent, remaining error {worst} deg")
    return bool(np.all(np.abs(error) <= 10.0))


def run_real(
    arm,
    twin,
    policy,
    layout,
    hz,
    speed_limit_deg_s,
    range_margin_deg,
    torque_limit,
    acceleration,
    max_seconds,
    home_tol_deg,
    stop_event,
    log_path=None,
    send=True,
    input_fn=input,
    print_fn=print,
    recorder=None,
):
    home = home_real_deg(twin)
    measured = arm.read_positions_deg()
    obs_home = np.array([measured[j] for j in JOINTS], dtype=np.float32)
    not_home_error = RuntimeError(
        f"Arm not near home: per-joint error must be <= {home_tol_deg} deg "
        f"(move to the task home pose first)"
    )
    last_measured = dict(measured)
    torque_was_on = False
    outcome = {"status": "stopped", "seconds": 0.0}
    needs_homing = not near_home(obs_home, home, home_tol_deg)
    if needs_homing and not send:
        raise not_home_error
    try:
        if send:
            arm.hold_and_enable_torque(torque_limit, acceleration)
            torque_was_on = True
        if needs_homing:
            print_fn("Moving to home pose at 20 deg/s...")
            if not move_to_home(
                arm,
                home,
                stop_event=stop_event,
                print_fn=print_fn,
                step_check=pose_step_check(twin),
            ):
                raise not_home_error
        if recorder is not None:
            recorder.start()
        try:
            outcome = run_real_episode(
                arm,
                twin,
                policy,
                layout,
                hz=hz,
                speed_limit_deg_s=speed_limit_deg_s,
                range_margin_deg=range_margin_deg,
                max_seconds=max_seconds,
                stop_event=stop_event,
                send=send,
                log_path=log_path,
                print_fn=print_fn,
            )
        finally:
            if recorder is not None:
                recorder.stop()
    except KeyboardInterrupt:
        raise
    finally:
        if send and torque_was_on:
            try:
                hold = arm.read_positions_deg()
            except Exception:
                hold = last_measured
            arm.set_goal_deg(hold)
            try:
                answer = input_fn("Disable torque? Arm will fall, support it first [y/N]: ")
            except (KeyboardInterrupt, EOFError):
                answer = ""
            if answer.strip().lower() in ("y", "yes"):
                arm.disable_torque()
                print_fn("Torque disabled.")
            else:
                print_fn("Torque left ON, arm holds position.")
    return outcome


def confirm_real(safety: dict, input_fn=input, print_fn=print) -> bool:
    print_fn("Running a learned policy on the real arm. Safety settings:")
    for key, value in safety.items():
        print_fn(f"  {key}: {value}")
    print_fn("Torque will turn on and the arm will follow policy commands.")
    answer = input_fn('Type "yes" to proceed: ')
    return answer.strip().lower() == "yes"


def stop_on_enter(stop_event) -> threading.Thread:
    def worker():
        try:
            input()
        except EOFError:
            pass
        stop_event.set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread
