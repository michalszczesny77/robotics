import math
from pathlib import Path

import glfw
import mujoco
import pytest
import rerun as rr

from robotics.envs.so101 import sim_control
from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import METRICS
from robotics.envs.so101.sim_control import (
    FOLLOW,
    HOLD,
    KEY_F9,
    KEY_F10,
    KEY_HOME,
    KEY_PAGE_DOWN,
    MIRROR,
    SimControlSession,
    confirm_allow_move,
    run_sim_control,
)
from robotics.envs.so101.twin import So101Twin

CFG = {
    "arm": {"port": "auto", "telemetry_hz": 50},
    "cameras": {},
    "twin": {"joint_map": {}},
    "safety": {
        "range_margin_deg": 5,
        "max_step_deg": 2,
        "torque_limit": 400,
        "acceleration": 20,
        "follow_speed_deg_s": 30,
        "follow_stall_s": 0.3,
        "follow_jump_deg": 20,
    },
}


def chain_xml():
    body = ""
    for name in reversed(JOINTS):
        body = (
            f'<body name="{name}_link" pos="0 0 0.05">'
            f'<joint name="{name}" type="hinge" axis="0 1 0" range="-2 2"/>'
            f'<geom type="capsule" size="0.01 0.02" mass="0.05"/>{body}</body>'
        )
    actuators = "".join(
        f'<position name="{n}" joint="{n}" kp="5" ctrlrange="-2 2"/>' for n in JOINTS
    )
    return (
        '<mujoco><compiler angle="radian"/><option timestep="0.005"/>'
        f"<worldbody>{body}</worldbody><actuator>{actuators}</actuator></mujoco>"
    )


class FakeBus:
    def __init__(self, arm):
        self.arm = arm

    def sync_read(self, register, motors=None, normalize=True, num_retry=0):
        assert register == "Torque_Enable"
        return dict.fromkeys(JOINTS, int(self.arm.torque))


class FakeArm:
    def __init__(self, torque=False):
        self.torque = torque
        self.positions = dict.fromkeys(JOINTS, 0.0)
        self.events = []
        self.bus = FakeBus(self)
        self.fail_reads = 0
        self.fail_goals = 0

    def read_telemetry(self):
        if self.fail_reads:
            self.fail_reads -= 1
            raise ConnectionError("There is no status packet!")
        return {
            joint: {m: (self.positions[joint] if m == "position_deg" else 1.0) for m in METRICS}
            for joint in JOINTS
        }

    def read_positions_deg(self):
        return dict(self.positions)

    def calibrated_ranges_deg(self):
        return dict.fromkeys(JOINTS, (-90.0, 90.0))

    def hold_and_enable_torque(self, torque_limit, acceleration):
        self.events.append(("enable", torque_limit, acceleration))
        self.torque = True

    def set_goal_deg(self, goals):
        if self.fail_goals:
            self.fail_goals -= 1
            raise OSError("write failed")
        self.events.append(("goal", dict(goals)))

    def disable_torque(self):
        self.events.append(("disable",))
        self.torque = False

    def disconnect(self):
        self.events.append(("disconnect",))

    def goals(self):
        return [e[1] for e in self.events if e[0] == "goal"]

    def count(self, kind):
        return sum(1 for e in self.events if e[0] == kind)


class FakeTwin:
    def __init__(self):
        self.table = lambda pose: 1.0
        self.extra_margins = {}
        self.margin_calls = 0
        self.static = []

    def to_model_rad(self, joints_deg):
        return {j: math.radians(v) for j, v in joints_deg.items()}

    def to_real_deg(self, model_rad):
        return {j: math.degrees(v) for j, v in model_rad.items()}

    def safety_margins(self, joints_deg):
        self.margin_calls += 1
        return {"table": self.table(joints_deg), **self.extra_margins}

    def set_joints_deg(self, joints_deg):
        pass

    def log_pose(self, entity_root="world/robot"):
        pass

    def log_static(self, entity_root="world/robot", rgba=None):
        self.static.append(entity_root)


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string(chain_xml())


def make_session(model, allow_move=True, arm=None, answers=("",), cfg=CFG, debug=False):
    arm = arm or FakeArm()
    printed = []
    answers = list(answers)
    session = SimControlSession(
        cfg,
        arm,
        FakeTwin(),
        model,
        mujoco.MjData(model),
        allow_move=allow_move,
        print_fn=printed.append,
        input_fn=lambda prompt: answers.pop(0),
        log_rerun=False,
        debug=debug,
    )
    session.start()
    return session, arm, printed


def set_sim_deg(session, **joints):
    for name, deg in joints.items():
        session.data.ctrl[session._act_id[name]] = math.radians(deg)


def engage(session, now=0.0):
    session.key_callback(KEY_PAGE_DOWN)
    session.tick(now)
    assert session.state == FOLLOW


def test_keycodes_match_glfw():
    assert KEY_PAGE_DOWN == glfw.KEY_PAGE_DOWN
    assert KEY_HOME == glfw.KEY_HOME
    assert KEY_F9 == glfw.KEY_F9
    assert KEY_F10 == glfw.KEY_F10


def test_mirror_copies_real_pose_into_qpos_and_ctrl(model):
    session, arm, _ = make_session(model)
    arm.positions["shoulder_pan"] = 40.0
    arm.positions["elbow_flex"] = -25.0
    session.tick(0.0)
    assert session.state == MIRROR
    for name, deg in (("shoulder_pan", 40.0), ("elbow_flex", -25.0)):
        assert session.data.qpos[session._qpos_adr[name]] == pytest.approx(math.radians(deg))
        assert session.data.ctrl[session._act_id[name]] == pytest.approx(math.radians(deg))
    assert session.sim_deg()["shoulder_pan"] == pytest.approx(40.0)
    assert arm.events == []


def test_engage_refused_without_allow(model):
    session, arm, printed = make_session(model, allow_move=False)
    session.key_callback(KEY_PAGE_DOWN)
    session.tick(0.0)
    assert session.state == MIRROR
    assert arm.count("enable") == 0 and arm.count("goal") == 0
    assert any("ENGAGE refused" in line for line in printed)


def test_unknown_keys_ignored(model):
    session, arm, _ = make_session(model)
    session.key_callback(32)
    session.tick(0.0)
    assert session.state == MIRROR and arm.events == []


def test_engage_enables_torque_and_syncs_sim(model):
    session, arm, printed = make_session(model)
    arm.positions["wrist_flex"] = 12.0
    engage(session)
    assert arm.events[0] == ("enable", 400, 20)
    assert session.goal["wrist_flex"] == pytest.approx(12.0)
    assert session.sim_deg()["wrist_flex"] == pytest.approx(12.0)
    assert "STATE: FOLLOW" in printed


def test_follow_rate_limited_by_speed(model):
    session, arm, _ = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=15.0)
    session.tick(0.02)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(0.6)
    arm.positions["shoulder_pan"] = 0.6
    session.tick(0.04)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(1.2)


FAST_SLIDER_CFG = {**CFG, "safety": {**CFG["safety"], "follow_jump_deg": 45}}


def run_follow(session, arm, sag, seconds, period=0.02):
    now = 0.0
    for _ in range(round(seconds / period)):
        now += period
        session.tick(now)
        if sag is not None and arm.goals():
            arm.positions["elbow_flex"] = arm.goals()[-1]["elbow_flex"] + sag
    return now


@pytest.mark.parametrize("target", [30.0, -30.0])
@pytest.mark.parametrize("sag", [2.5, -2.5])
def test_follow_reaches_target_despite_servo_tracking_error(model, target, sag):
    session, arm, printed = make_session(model, cfg=FAST_SLIDER_CFG)
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=target)
    run_follow(session, arm, sag, seconds=1.2)
    assert session.state == FOLLOW
    assert arm.goals()[-1]["elbow_flex"] == pytest.approx(target, abs=0.5)
    assert arm.positions["elbow_flex"] == pytest.approx(target + sag, abs=0.5)
    assert not any("blocked" in line for line in printed)


@pytest.mark.parametrize("target", [30.0, -30.0])
def test_follow_blocked_arm_stops_goal_at_max_lead(model, target):
    session, arm, printed = make_session(model, cfg=FAST_SLIDER_CFG)
    arm.positions["elbow_flex"] = 1.0
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=target)
    run_follow(session, arm, sag=None, seconds=2.0)
    expected = 1.0 + math.copysign(15.0, target)
    assert session.state == FOLLOW
    assert session.goal["elbow_flex"] == pytest.approx(expected)
    assert all(abs(g["elbow_flex"] - 1.0) <= 15.0 + 1e-9 for g in arm.goals())
    blocked = [line for line in printed if "blocked" in line]
    assert blocked[0] == f"joint elbow_flex blocked: goal {expected:.1f} real 1.0"
    assert 1 <= len(blocked) <= 2


def test_follow_max_lead_read_from_config(model):
    cfg = {**FAST_SLIDER_CFG, "safety": {**FAST_SLIDER_CFG["safety"], "follow_max_lead_deg": 5}}
    session, arm, _ = make_session(model, cfg=cfg)
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=30.0)
    run_follow(session, arm, sag=None, seconds=1.0)
    assert session.goal["elbow_flex"] == pytest.approx(5.0)


def test_follow_lead_shrinking_back_toward_arm_is_allowed(model):
    session, arm, printed = make_session(model, cfg=FAST_SLIDER_CFG)
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=30.0)
    run_follow(session, arm, sag=None, seconds=1.0)
    arm.positions["elbow_flex"] = -10.0
    printed.clear()
    set_sim_deg(session, elbow_flex=0.0)
    session.tick(1.02)
    assert session.goal["elbow_flex"] == pytest.approx(14.4)
    assert not any("blocked" in line for line in printed)


def test_status_line_only_in_debug(model):
    session, _, printed = make_session(model)
    tick_range(session, 0.0, 100)
    assert not any("sim" in line and "goal" in line for line in printed)

    session, _, printed = make_session(model, debug=True)
    tick_range(session, 0.0, 100)
    status = [line for line in printed if line.startswith(MIRROR)]
    assert len(status) == 2
    assert "elbow_flex sim 0.0 goal 0.0 real 0.0" in status[0]

    session, _, printed = make_session(model, cfg={**CFG, "debug": True})
    tick_range(session, 0.0, 10)
    assert any(line.startswith(MIRROR) for line in printed)


def test_follow_clamps_to_calibrated_range_minus_margin(model):
    cfg = {**CFG, "safety": {**CFG["safety"], "follow_speed_deg_s": 10000}}
    arm = FakeArm()
    arm.positions["elbow_flex"] = 84.0
    session, arm, _ = make_session(model, arm=arm, cfg=cfg)
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=100.0)
    session.tick(0.02)
    assert arm.goals()[-1]["elbow_flex"] == pytest.approx(85.0)


def test_follow_does_not_pull_joint_resting_inside_range_margin(model):
    arm = FakeArm()
    arm.positions["gripper"] = -88.0
    session, arm, _ = make_session(model, arm=arm)
    engage(session, 0.0)
    for i in range(1, 50):
        session.tick(i * 0.02)
    assert arm.count("goal") == 0
    set_sim_deg(session, gripper=-89.5)
    session.tick(1.0)
    assert arm.count("goal") == 0
    set_sim_deg(session, gripper=-80.0)
    session.tick(1.02)
    assert arm.goals()[-1]["gripper"] == pytest.approx(-87.4)


def test_unsafe_move_rejected_and_reported_once_per_second(model):
    session, arm, printed = make_session(model)
    session.twin.table = lambda pose: -0.01 if pose["shoulder_pan"] > 0.1 else 0.05
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=10.0)
    session.tick(0.02)
    session.tick(0.04)
    assert arm.count("goal") == 0
    assert session.goal["shoulder_pan"] == 0.0
    rejections = [line for line in printed if "Move rejected" in line]
    assert rejections == ["Move rejected: table clearance 10.0 mm below margin"]
    for i in range(1, 60):
        session.tick(0.04 + i * 0.02)
    assert sum("Move rejected" in line for line in printed) == 2


def test_rejection_names_violated_joint_and_is_throttled_at_loop_rate(model):
    session, arm, printed = make_session(model)
    session.twin.extra_margins = {"gripper": -8.4}
    t0 = 1000.0
    engage(session, t0)
    set_sim_deg(session, shoulder_pan=10.0)
    for i in range(1, 151):
        session.tick(t0 + i * 0.02)
    rejections = [line for line in printed if "Move rejected" in line]
    assert rejections[0] == "Move rejected: gripper 8.4 deg outside model range"
    assert len(rejections) == 3
    assert arm.count("goal") == 0


def test_follow_deadband_sends_nothing_and_skips_safety(model):
    session, arm, printed = make_session(model)
    session.twin.extra_margins = {"gripper": -8.4}
    engage(session, 0.0)
    calls = session.twin.margin_calls
    set_sim_deg(session, shoulder_pan=0.4, elbow_flex=-0.45, gripper=0.3)
    for i in range(1, 50):
        session.tick(i * 0.02)
    assert arm.count("goal") == 0
    assert session.twin.margin_calls == calls
    assert not any("Move rejected" in line for line in printed)
    set_sim_deg(session, shoulder_pan=0.6)
    session.twin.extra_margins = {}
    session.tick(1.0)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(0.6)


def test_hold_key_sends_measured_and_engage_resumes(model):
    session, arm, _ = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=15.0)
    session.tick(0.02)
    arm.positions["shoulder_pan"] = 0.5
    session.key_callback(KEY_HOME)
    session.tick(0.04)
    assert session.state == HOLD
    assert arm.goals()[-1] == arm.positions
    assert session.sim_deg()["shoulder_pan"] == pytest.approx(0.5)
    session.key_callback(KEY_F9)
    session.tick(0.06)
    assert session.state == FOLLOW
    assert arm.count("enable") == 1


def test_hold_key_ignored_with_torque_off(model):
    session, arm, _ = make_session(model)
    session.key_callback(KEY_F10)
    session.tick(0.0)
    assert session.state == MIRROR and arm.events == []


def test_watchdog_stall_holds(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=30.0)
    arm.positions["shoulder_pan"] = 3.0
    session.tick(0.5)
    assert session.state == HOLD
    assert arm.goals()[-1] == arm.positions
    assert any("stalled" in line for line in printed)


def test_slider_jump_keeps_follow_and_ramps(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=5.0)
    session.tick(0.02)
    set_sim_deg(session, shoulder_pan=60.0)
    session.tick(0.04)
    assert session.state == FOLLOW
    assert not any("jumped" in line for line in printed)
    assert arm.goals()[-1]["shoulder_pan"] < 5.0 + 60.0 * 0.5


def test_sim_reset_to_qpos0_goes_to_hold(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=40.0)
    session.tick(0.02)
    assert session.state == FOLLOW
    session.data.ctrl[:] = 0.0
    session.data.qpos[:] = model.qpos0
    session.tick(0.04)
    assert session.state == HOLD
    assert arm.goals()[-1] == arm.positions
    assert any("jumped" in line for line in printed)


def test_sim_reset_detected_by_time(model):
    session, arm, _ = make_session(model)
    engage(session, 0.0)
    session.data.time = 1.0
    session.tick(0.02)
    mujoco.mj_resetData(session.model, session.data)
    session.tick(0.04)
    assert session.state == HOLD


def test_follow_is_kinematic_qpos_tracks_sliders(model):
    session, _, _ = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, elbow_flex=10.0)
    tick_range(session, 0.02, 50)
    assert session.data.time == 0.0
    assert session.data.qpos[session._qpos_adr["elbow_flex"]] == pytest.approx(math.radians(10.0))
    assert session.data.qpos[session._qpos_adr["shoulder_lift"]] == 0.0


def test_exit_keeps_torque_without_yes(model):
    session, arm, printed = make_session(model, answers=("",))
    engage(session, 0.0)
    session.shutdown()
    assert arm.count("disable") == 0
    assert arm.events[-1] == ("disconnect",)
    assert arm.goals()[-1] == arm.positions
    assert any("Torque left ON" in line for line in printed)


def test_exit_disables_torque_on_y(model):
    session, arm, _ = make_session(model, answers=("y",))
    engage(session, 0.0)
    session.shutdown()
    assert arm.events[-2:] == [("disable",), ("disconnect",)]


def test_exit_with_torque_off_asks_nothing(model):
    session, arm, _ = make_session(model, answers=())
    session.shutdown()
    assert arm.events == [("disconnect",)]


def test_start_with_torque_on_is_hold(model):
    session, arm, printed = make_session(model, arm=FakeArm(torque=True), allow_move=False)
    assert session.state == HOLD and session.torque_on
    assert arm.events == []


def test_confirm_allow_move_needs_yes():
    out = []
    assert confirm_allow_move(CFG["safety"], lambda p: "yes", out.append)
    assert not confirm_allow_move(CFG["safety"], lambda p: "y", out.append)
    assert any("follow_speed_deg_s" in line for line in out)


class FakeViewer:
    def __init__(self, frames):
        self.frames = frames
        self.texts = []
        self.syncs = 0

    def is_running(self):
        self.frames -= 1
        return self.frames >= 0

    def set_texts(self, texts):
        self.texts.append(texts)

    def sync(self):
        self.syncs += 1


def test_run_loop_exits_on_viewer_close_and_holds(model):
    rr.init("so101_sim_control_test")
    rr.memory_recording()
    session, arm, _ = make_session(model, answers=("",))
    viewer = FakeViewer(frames=5)
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]

    session.key_callback(KEY_PAGE_DOWN)
    run_sim_control(session, viewer, {}, clock=clock, sleep=lambda s: None, frame_s=0.0)
    assert viewer.syncs == 5
    assert viewer.texts[0][3] == FOLLOW
    assert arm.goals()[-1] == arm.positions
    assert arm.count("disable") == 0
    assert arm.events[-1] == ("disconnect",)
    assert session.twin.static == []


def test_viewer_sync_capped_at_30_hz(model):
    session, _, _ = make_session(model)
    viewer = FakeViewer(frames=300)
    t = [0.0]

    def clock():
        t[0] += 0.001
        return t[0]

    run_sim_control(session, viewer, {}, clock=clock, sleep=lambda s: None)
    assert 0 < viewer.syncs <= t[0] * 30 + 1


def test_no_rerun_path_never_calls_rr(model, monkeypatch):
    calls = []

    class Spy:
        def __getattr__(self, name):
            def record(*args, **kwargs):
                calls.append(name)

            return record

    monkeypatch.setattr(sim_control, "rr", Spy())
    session, arm, _ = make_session(model)
    session.key_callback(KEY_PAGE_DOWN)
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]

    run_sim_control(session, FakeViewer(frames=20), {}, clock=clock, sleep=lambda s: None)
    assert calls == []
    assert session.twin.static == []


class StuckCamera:
    def __init__(self, interrupt):
        self.interrupt = interrupt
        self.stopped_with = None

    def start(self):
        return self

    def latest(self):
        return None, 0.0

    def stop(self, timeout=None):
        self.stopped_with = timeout
        if self.interrupt:
            raise KeyboardInterrupt


def test_run_loop_ctrl_c_holds_and_stops_cameras_without_traceback(model):
    rr.init("so101_sim_control_test")
    rr.memory_recording()
    session, arm, printed = make_session(model, answers=("",))
    stuck, other = StuckCamera(interrupt=True), StuckCamera(interrupt=False)

    class InterruptingViewer(FakeViewer):
        def sync(self):
            super().sync()
            if self.syncs == 3:
                raise KeyboardInterrupt

    ticks = iter(range(1000))
    session.key_callback(KEY_PAGE_DOWN)
    run_sim_control(
        session,
        InterruptingViewer(frames=10),
        {"top": stuck, "wrist": other},
        clock=lambda: next(ticks) * 0.01,
        sleep=lambda s: None,
    )
    assert "\nStopped." in printed
    assert not any("stalled" in line for line in printed)
    assert arm.goals()[-1] == arm.positions
    assert arm.events[-1] == ("disconnect",)
    assert stuck.stopped_with is not None and other.stopped_with is not None


def tick_range(session, start, count, period=0.02):
    for i in range(count):
        session.tick(start + i * period)
    return start + count * period


def test_failed_read_skips_tick_without_sim_update_or_goal(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=15.0)
    arm.fail_reads = 1
    session.tick(0.02)
    assert arm.count("goal") == 0
    assert session.sim_deg()["shoulder_pan"] == pytest.approx(0.0)
    assert session.state == FOLLOW
    assert any("WARNING: telemetry read failed" in line for line in printed)
    session.tick(0.04)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(0.6)


def test_failed_read_in_mirror_keeps_sim_pose(model):
    session, arm, _ = make_session(model)
    arm.positions["elbow_flex"] = 30.0
    arm.fail_reads = 1
    session.tick(0.0)
    assert session.sim_deg()["elbow_flex"] == pytest.approx(0.0)
    session.tick(0.02)
    assert session.sim_deg()["elbow_flex"] == pytest.approx(30.0)


def test_isolated_read_errors_survive_and_warn_once_per_second(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    for i in range(1, 151):
        arm.fail_reads = i % 2
        session.tick(i * 0.02)
    assert session.state == FOLLOW
    warnings = [line for line in printed if line.startswith("WARNING")]
    assert 3 <= len(warnings) <= 4
    assert not any("stalled" in line or "HOLD" in line for line in printed)


def test_fatal_after_25_consecutive_read_failures(model):
    session, arm, printed = make_session(model)
    arm.fail_reads = 25
    t = tick_range(session, 0.0, 24)
    with pytest.raises(ConnectionError):
        session.tick(t)
    assert any("25 times in a row" in line for line in printed)


def test_success_resets_read_failure_counter(model):
    session, arm, _ = make_session(model)
    arm.fail_reads = 24
    t = tick_range(session, 0.0, 25)
    arm.fail_reads = 24
    tick_range(session, t, 25)
    assert session.read_failures.consecutive == 0


def test_short_read_outage_keeps_follow(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    arm.fail_reads = 5
    tick_range(session, 0.02, 6)
    assert session.state == FOLLOW


def test_long_read_outage_in_follow_holds_on_recovery(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    arm.fail_reads = 20
    t = tick_range(session, 0.02, 20)
    assert session.state == FOLLOW
    arm.positions["shoulder_pan"] = 4.0
    session.tick(t)
    assert session.state == HOLD
    assert arm.goals()[-1] == arm.positions
    assert any("bus reads failed" in line for line in printed)
    assert not any("stalled" in line for line in printed)


def test_failed_goal_write_retried_next_tick(model):
    session, arm, printed = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=15.0)
    arm.fail_goals = 1
    session.tick(0.02)
    assert arm.count("goal") == 0 and session.goal["shoulder_pan"] == 0.0
    session.tick(0.04)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(0.6)
    assert any("WARNING: goal write failed" in line for line in printed)


def test_fatal_after_25_consecutive_goal_write_failures(model):
    session, arm, _ = make_session(model)
    engage(session, 0.0)
    set_sim_deg(session, shoulder_pan=15.0)
    arm.fail_goals = 25
    t = tick_range(session, 0.02, 24)
    with pytest.raises(OSError):
        session.tick(t)


def test_failed_hold_write_retried_in_hold(model):
    session, arm, _ = make_session(model)
    engage(session, 0.0)
    arm.positions["wrist_flex"] = 3.0
    arm.fail_goals = 1
    session.key_callback(KEY_HOME)
    session.tick(0.02)
    assert session.state == HOLD and arm.count("goal") == 0
    session.tick(0.04)
    assert arm.goals()[-1] == arm.positions
    session.tick(0.06)
    assert arm.count("goal") == 1


def test_run_loop_fatal_read_failures_hold_and_ask(model):
    rr.init("so101_sim_control_test")
    rr.memory_recording()
    session, arm, printed = make_session(model, answers=("",))
    prompts = []
    session.input_fn = lambda prompt: prompts.append(prompt) or ""
    t = [0.0]

    def clock():
        t[0] += 0.01
        return t[0]

    session.key_callback(KEY_PAGE_DOWN)
    session.tick(0.0)
    arm.fail_reads = 10**6
    with pytest.raises(ConnectionError):
        run_sim_control(session, FakeViewer(frames=1000), {}, clock=clock, sleep=lambda s: None)
    assert arm.goals()[-1] == arm.positions
    assert arm.events[-1] == ("disconnect",)
    assert prompts and "Disable torque" in prompts[0]
    assert sum(line.startswith("WARNING") for line in printed) <= 2


REST_POSE = {
    "shoulder_pan": 4.2,
    "shoulder_lift": -98.7,
    "elbow_flex": 96.3,
    "wrist_flex": 35.0,
    "wrist_roll": -89.9,
    "gripper": -63.4,
}
REAL_RANGES = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-104.0, 104.0),
    "elbow_flex": (-100.0, 100.0),
    "wrist_flex": (-100.0, 100.0),
    "wrist_roll": (-160.0, 160.0),
    "gripper": (-65.0, 65.0),
}


class FollowingArm(FakeArm):
    def calibrated_ranges_deg(self):
        return dict(REAL_RANGES)

    def set_goal_deg(self, goals):
        super().set_goal_deg(goals)
        self.positions = dict(goals)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml").exists(),
    reason="run scripts/so101_fetch_model.py to download the model",
)
def test_real_model_rest_pose_does_not_sag_and_slider_moves_arm():
    cfg = load_config(DEFAULT_CONFIG_PATH, use_local=False)
    twin_cfg = cfg["twin"]
    twin = So101Twin(
        twin_cfg["model_path"],
        twin_cfg["joint_map"],
        twin_cfg["table_z"],
        twin_cfg["table_margin_m"],
    )
    arm = FollowingArm()
    arm.positions = dict(REST_POSE)
    printed = []
    session = SimControlSession(
        cfg,
        arm,
        twin,
        twin.model,
        mujoco.MjData(twin.model),
        allow_move=True,
        print_fn=printed.append,
        log_rerun=False,
    )
    session.start()
    engage(session, 0.0)
    t = tick_range(session, 0.02, 100)
    assert arm.count("goal") == 0
    assert not any("Move rejected" in line for line in printed)
    for joint, deg in REST_POSE.items():
        assert session.sim_deg()[joint] == pytest.approx(deg, abs=0.5)

    target = {**REST_POSE, "shoulder_pan": REST_POSE["shoulder_pan"] + 20.0}
    pan_act = session._act_id["shoulder_pan"]
    session.data.ctrl[pan_act] = twin.to_model_rad(target)["shoulder_pan"]
    step = cfg["safety"]["follow_speed_deg_s"] * 0.02
    tick_range(session, t, 10)
    pans = [goal["shoulder_pan"] for goal in arm.goals()]
    assert len(pans) == 10
    assert pans[0] == pytest.approx(REST_POSE["shoulder_pan"] + step)
    assert all(b - a == pytest.approx(step) for a, b in zip(pans, pans[1:], strict=False))
    tick_range(session, t + 0.2, 200)
    assert arm.goals()[-1]["shoulder_pan"] == pytest.approx(target["shoulder_pan"], abs=0.5)
    assert not any("Move rejected" in line for line in printed)
    assert session.state == FOLLOW
