import collections
import contextlib
import math
import time

import mujoco
import rerun as rr

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.live import (
    BUS_ERRORS,
    ROBOT_ROOT,
    TARGET_RGBA,
    TARGET_ROOT,
    TIMELINE,
    BusFailures,
    CameraLogger,
    log_series_names,
    log_telemetry,
    make_blueprint,
    read_torque_enabled,
    stop_cameras,
)
from robotics.envs.so101.safety import (
    clamp_to_ranges,
    describe_violations,
    is_acceptable_move,
    limit_step,
)

MIRROR = "MIRROR"
FOLLOW = "FOLLOW"
HOLD = "HOLD"

# GLFW keycodes as delivered to the passive viewer key_callback. None of these is bound by the
# MuJoCo simulate UI (PageUp = select parent, F1-F7 = help/info/profiler/sensors/fullscreen/...).
KEY_PAGE_DOWN = 267
KEY_HOME = 268
KEY_F9 = 298
KEY_F10 = 299
ENGAGE_KEYS = frozenset({KEY_PAGE_DOWN, KEY_F9})
HOLD_KEYS = frozenset({KEY_HOME, KEY_F10})

KEY_LEGEND = """Keys (MuJoCo viewer window focused):
  PageDown (fn+Down on Mac) or F9 (fn+F9) : ENGAGE - torque on, real arm follows the sim
  Home (fn+Left on Mac) or F10 (fn+F10)   : HOLD - real arm holds, sim resyncs to real
  Control panel sliders                   : move the sim arm (in FOLLOW the real arm follows)
  Mouse drag of bodies does nothing: the sim is kinematic (no physics), sliders set joints directly.
  Close the viewer window or Ctrl+C       : quit (holds first, then asks about torque)
  Avoid Backspace (sim reset): in FOLLOW it is detected and switches to HOLD."""

DEFAULT_FOLLOW_SPEED_DEG_S = 30.0
DEFAULT_STALL_S = 0.3
DEFAULT_JUMP_DEG = 20.0
DEFAULT_MAX_LEAD_DEG = 15.0
REJECT_PRINT_PERIOD_S = 1.0
BLOCKED_PRINT_PERIOD_S = 1.0
RESET_HOME_TOL_DEG = 0.5
STATUS_PERIOD_S = 1.0
VIEWER_HZ = 30.0
GOAL_EPS_DEG = 1e-3
FOLLOW_DEADBAND_DEG = 0.5


class SimControlSession:
    def __init__(
        self,
        cfg: dict,
        arm,
        twin,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        allow_move: bool = False,
        print_fn=print,
        input_fn=input,
        lock=contextlib.nullcontext,
        log_rerun: bool = True,
        debug: bool = False,
    ):
        self.cfg = cfg
        self.safety = cfg["safety"]
        self.arm = arm
        self.twin = twin
        self.model = model
        self.data = data
        self.allow_move = allow_move
        self.print_fn = print_fn
        self.input_fn = input_fn
        self.lock = lock
        self.log_rerun = log_rerun
        self.debug = debug or bool(cfg.get("debug", False))

        self.follow_speed = float(self.safety.get("follow_speed_deg_s", DEFAULT_FOLLOW_SPEED_DEG_S))
        self.stall_s = float(self.safety.get("follow_stall_s", DEFAULT_STALL_S))
        self.jump_deg = float(self.safety.get("follow_jump_deg", DEFAULT_JUMP_DEG))
        self.max_lead = float(self.safety.get("follow_max_lead_deg", DEFAULT_MAX_LEAD_DEG))

        self._qpos_adr, self._dof_adr, self._act_id = self._build_index(
            cfg["twin"].get("joint_map")
        )
        self._keys: collections.deque[int] = collections.deque()
        self.state = MIRROR
        self.torque_on = False
        self.goal: dict[str, float] | None = None
        self.ranges: dict[str, tuple[float, float]] = {}
        self.last_measured: dict[str, float] | None = None
        self._last_tick: float | None = None
        self._last_sim_deg: dict[str, float] | None = None
        self._last_sim_time = 0.0
        self._last_reject_print = -math.inf
        self._last_blocked_print = -math.inf
        self._last_status = -math.inf
        self._now = 0.0
        self._hold_pending = False
        self.read_failures = BusFailures("telemetry read", print_fn)
        self.write_failures = BusFailures("goal write", print_fn)

    def _build_index(self, joint_map):
        joint_map = joint_map or {}
        m = self.model
        qpos, dof, act = {}, {}, {}
        for name in JOINTS:
            model_name = (joint_map.get(name) or {}).get("joint", name)
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, model_name)
            if jid < 0:
                raise ValueError(f"model has no joint {model_name!r} for real joint {name!r}")
            qpos[name] = int(m.jnt_qposadr[jid])
            dof[name] = int(m.jnt_dofadr[jid])
            act[name] = next(
                (
                    a
                    for a in range(m.nu)
                    if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                    and m.actuator_trnid[a][0] == jid
                ),
                None,
            )
        return qpos, dof, act

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.print_fn(f"STATE: {state}")

    def key_callback(self, keycode: int) -> None:
        if keycode in ENGAGE_KEYS or keycode in HOLD_KEYS:
            self._keys.append(keycode)

    def sim_deg(self) -> dict[str, float]:
        with self.lock():
            rad = {name: float(self.data.qpos[adr]) for name, adr in self._qpos_adr.items()}
        return self.twin.to_real_deg(rad)

    def sync_sim_to(self, joints_deg: dict[str, float]) -> None:
        rad = self.twin.to_model_rad(joints_deg)
        m, d = self.model, self.data
        with self.lock():
            for name, value in rad.items():
                jid = m.dof_jntid[self._dof_adr[name]]
                if m.jnt_limited[jid]:
                    value = min(max(value, m.jnt_range[jid][0]), m.jnt_range[jid][1])
                d.qpos[self._qpos_adr[name]] = value
                d.qvel[self._dof_adr[name]] = 0.0
                act = self._act_id[name]
                if act is not None:
                    if m.actuator_ctrllimited[act]:
                        lo, hi = m.actuator_ctrlrange[act]
                        value = min(max(value, lo), hi)
                    d.ctrl[act] = value
            mujoco.mj_forward(m, d)
            self._last_sim_time = float(d.time)
        self._last_sim_deg = None

    def apply_sliders(self) -> None:
        m, d = self.model, self.data
        with self.lock():
            for name, act in self._act_id.items():
                if act is None:
                    continue
                value = float(d.ctrl[act])
                jid = m.dof_jntid[self._dof_adr[name]]
                if m.jnt_limited[jid]:
                    value = min(max(value, m.jnt_range[jid][0]), m.jnt_range[jid][1])
                d.qpos[self._qpos_adr[name]] = value
                d.qvel[self._dof_adr[name]] = 0.0
            mujoco.mj_forward(m, d)

    def start(self) -> None:
        self.ranges = self.arm.calibrated_ranges_deg()
        measured = self.arm.read_positions_deg()
        self.last_measured = measured
        self.goal = dict(measured)
        self.sync_sim_to(measured)
        try:
            torque_on = [joint for joint, on in read_torque_enabled(self.arm).items() if on]
        except Exception as e:
            self.print_fn(f"Could not read torque state ({e}), assuming torque OFF.")
            torque_on = []
        if torque_on:
            self.torque_on = True
            self.print_fn(f"Torque already ON for {torque_on}: starting in HOLD.")
            self.state = HOLD
        self.print_fn(f"STATE: {self.state}")

    def _send_goal(self, goals: dict[str, float], strict: bool = False) -> bool:
        try:
            self.arm.set_goal_deg(goals)
        except BUS_ERRORS as e:
            if strict:
                raise
            self.write_failures.failed(e, self._now)
            return False
        self.write_failures.succeeded(self._now)
        self.goal = dict(goals)
        return True

    def hold(
        self,
        reason: str | None = None,
        measured: dict[str, float] | None = None,
        strict: bool = False,
    ) -> None:
        measured = measured if measured is not None else self.last_measured
        if self.torque_on and measured:
            self._hold_pending = not self._send_goal(measured, strict)
        if measured:
            self.sync_sim_to(measured)
        if reason:
            self.print_fn(f"HOLD: {reason}")
        self._set_state(HOLD if self.torque_on else MIRROR)

    def _engage(self, measured: dict[str, float]) -> None:
        if not self.allow_move:
            self.print_fn(
                "ENGAGE refused: moving is not allowed. Restart with --allow-move and confirm."
            )
            return
        if self.state == FOLLOW:
            return
        if not self.torque_on:
            self.arm.hold_and_enable_torque(
                int(self.safety["torque_limit"]), int(self.safety["acceleration"])
            )
            self.torque_on = True
            measured = self.arm.read_positions_deg()
            self.last_measured = measured
            self.goal = dict(measured)
        self._hold_pending = False
        self.sync_sim_to(measured)
        self._set_state(FOLLOW)

    def _handle_keys(self, measured: dict[str, float]) -> None:
        while self._keys:
            key = self._keys.popleft()
            if key in ENGAGE_KEYS:
                self._engage(measured)
            elif key in HOLD_KEYS:
                if self.torque_on:
                    self.hold("key pressed", measured)
                else:
                    self.print_fn("HOLD ignored: torque is OFF (MIRROR).")

    def tick(self, now: float) -> None:
        # A tick skipped on a bus error still counts as a live loop for the stall watchdog.
        dt = None if self._last_tick is None else now - self._last_tick
        self._last_tick = now
        self._now = now
        try:
            telemetry = self.arm.read_telemetry()
        except BUS_ERRORS as e:
            self.read_failures.failed(e, now)
            return
        outage = self.read_failures.succeeded(now)
        if self.log_rerun:
            rr.set_time(TIMELINE, timestamp=time.time())
        measured = {joint: telemetry[joint]["position_deg"] for joint in JOINTS}
        self.last_measured = measured

        if self._hold_pending and self.torque_on and self.state != FOLLOW:
            self._hold_pending = not self._send_goal(measured)
        if self.state == FOLLOW:
            if dt is not None and dt > self.stall_s:
                self.hold(f"loop stalled {dt:.2f} s", measured)
            elif outage > self.stall_s:
                self.hold(f"bus reads failed for {outage:.2f} s", measured)
        self._handle_keys(measured)

        if self.state == FOLLOW:
            self.apply_sliders()
            self._follow(now, min(dt or 0.0, self.stall_s), measured)
        else:
            self.sync_sim_to(measured)
        if self.debug:
            self._print_status(now, measured)

        if self.log_rerun:
            log_telemetry(telemetry)
            self.twin.set_joints_deg(self.sim_deg())
            self.twin.log_pose(TARGET_ROOT)
            self.twin.set_joints_deg(measured)
            self.twin.log_pose(ROBOT_ROOT)

    def _sim_jumped(self, sim_deg: dict[str, float]) -> bool:
        with self.lock():
            sim_time = float(self.data.time)
        reset = sim_time < self._last_sim_time
        self._last_sim_time = sim_time
        previous, self._last_sim_deg = self._last_sim_deg, sim_deg
        if reset:
            return True
        if previous is None:
            return False
        # A slider click legitimately jumps one joint (the goal is rate limited anyway).
        # Only the Backspace reset (every joint back at qpos0) counts as a jump.
        home = self.twin.to_real_deg(
            {name: float(self.model.qpos0[adr]) for name, adr in self._qpos_adr.items()}
        )
        at_home = all(abs(sim_deg[j] - home[j]) <= RESET_HOME_TOL_DEG for j in sim_deg)
        return at_home and any(abs(sim_deg[j] - previous[j]) > self.jump_deg for j in sim_deg)

    def _print_status(self, now: float, measured: dict[str, float]) -> None:
        if now - self._last_status < STATUS_PERIOD_S:
            return
        self._last_status = now
        sim = self.sim_deg()
        self.print_fn(
            f"{self.state} "
            + " | ".join(
                f"{j} sim {sim[j]:.1f} goal {self.goal[j]:.1f} real {measured[j]:.1f}"
                for j in JOINTS
            )
        )

    def _limit_lead(
        self, now: float, candidate: dict[str, float], measured: dict[str, float]
    ) -> dict[str, float]:
        # The servo lags its goal under load, so the lead is bounded instead of the step.
        # A joint that would lead by more than max_lead is blocked: its goal stops advancing.
        limited, blocked = dict(candidate), []
        for j, value in candidate.items():
            lead = value - measured[j]
            if abs(lead) <= self.max_lead or abs(lead) <= abs(self.goal[j] - measured[j]):
                continue
            blocked.append(j)
            edge = measured[j] + math.copysign(self.max_lead, lead)
            limited[j] = edge if (edge - self.goal[j]) * lead > 0 else self.goal[j]
        if blocked and now - self._last_blocked_print >= BLOCKED_PRINT_PERIOD_S:
            self._last_blocked_print = now
            for j in blocked:
                self.print_fn(f"joint {j} blocked: goal {limited[j]:.1f} real {measured[j]:.1f}")
        return limited

    def _report_rejection(self, now: float, margins: dict[str, float]) -> None:
        if now - self._last_reject_print < REJECT_PRINT_PERIOD_S:
            return
        self._last_reject_print = now
        reason = describe_violations(margins) or "a violated constraint did not improve"
        self.print_fn(f"Move rejected: {reason}")

    def _follow(self, now: float, dt: float, measured: dict[str, float]) -> None:
        sim_deg = self.sim_deg()
        if self._sim_jumped(sim_deg):
            self.hold(
                f"sim jumped more than {self.jump_deg:.0f} deg in one tick (reset?)", measured
            )
            return
        target = clamp_to_ranges(
            sim_deg, self.ranges, self.safety["range_margin_deg"], current=self.goal
        )
        # Rounding through the model (ctrl range, joint limits) can leave the sim slightly off.
        if all(abs(target[j] - self.goal[j]) <= FOLLOW_DEADBAND_DEG for j in target):
            return
        candidate = limit_step(self.goal, target, self.follow_speed * dt)
        candidate = self._limit_lead(now, candidate, measured)
        if all(abs(candidate[j] - self.goal[j]) < GOAL_EPS_DEG for j in candidate):
            return
        margins = self.twin.safety_margins(candidate)
        if not is_acceptable_move(self.twin.safety_margins(self.goal), margins):
            self._report_rejection(now, margins)
            return
        self._send_goal(candidate)

    def emergency_hold(self, reason: str) -> None:
        try:
            measured = self.arm.read_positions_deg()
        except (Exception, KeyboardInterrupt) as e:
            self.print_fn(f"Could not read positions ({e!r}), holding last measured pose.")
            measured = self.last_measured
        try:
            self.hold(reason, measured, strict=True)
        except (Exception, KeyboardInterrupt) as e:
            self.print_fn(f"ERROR sending hold goal: {e}")

    def shutdown(self) -> None:
        try:
            if self.torque_on:
                self.emergency_hold("exiting")
                try:
                    answer = self.input_fn(
                        "Disable torque? Arm will fall, support it first [y/N]: "
                    )
                except (KeyboardInterrupt, EOFError):
                    answer = ""
                if answer.strip().lower() in ("y", "yes"):
                    self.arm.disable_torque()
                    self.torque_on = False
                    self.print_fn("Torque disabled.")
                else:
                    self.print_fn("Torque left ON, arm holds position.")
        finally:
            self.arm.disconnect()


def confirm_allow_move(safety: dict, input_fn=input, print_fn=print) -> bool:
    print_fn("Moving the real arm from the sim is requested. Safety settings:")
    for key, value in safety.items():
        print_fn(f"  {key}: {value}")
    answer = input_fn('ENGAGE will enable torque and the arm will follow the sim. Type "yes": ')
    return answer.strip().lower() == "yes"


def state_text(state: str) -> tuple:
    return (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "STATE", state)


def run_sim_control(
    session: SimControlSession,
    viewer,
    cameras: dict,
    clock=time.monotonic,
    sleep=time.sleep,
    frame_s: float = 1.0 / VIEWER_HZ,
) -> None:
    if session.log_rerun:
        rr.send_blueprint(make_blueprint(list(cameras)))
        log_series_names()
        session.twin.log_static(ROBOT_ROOT)
        session.twin.log_static(TARGET_ROOT, rgba=TARGET_RGBA)
    camera_logger = CameraLogger(cameras)
    period = 1.0 / float(session.cfg["arm"]["telemetry_hz"])
    shown_state = None
    try:
        for camera in cameras.values():
            camera.start()
        camera_logger.start()
        next_tick = clock()
        last_sync = -math.inf
        while viewer.is_running():
            now = clock()
            if now >= next_tick:
                session.tick(now)
                next_tick = max(next_tick + period, now)
            if session.state != shown_state:
                shown_state = session.state
                viewer.set_texts(state_text(shown_state))
            if now - last_sync >= frame_s:
                viewer.sync()
                last_sync = now
            sleep(max(0.0, min(frame_s, next_tick - clock())))
        session.print_fn("Viewer closed.")
    except KeyboardInterrupt:
        session.print_fn("\nStopped.")
    except Exception as e:
        session.print_fn(f"ERROR: {e!r}")
        raise
    finally:
        try:
            session.shutdown()
        finally:
            stop_cameras(camera_logger, cameras)
