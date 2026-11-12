import time

import numpy as np
import pytest
import rerun as rr

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.live import (
    LIGHT_VIZ,
    METRICS,
    TARGET_ROOT,
    CameraLogger,
    downscale,
    run_live,
    viz_config,
)

CFG = {
    "arm": {"port": "auto", "telemetry_hz": 50},
    "cameras": {},
    "twin": {},
    "viz": {"rerun_hz": 0},
    "safety": {
        "range_margin_deg": 5,
        "max_step_deg": 2,
        "jog_speed_deg_s": 15,
        "deadman_s": 0.25,
        "torque_limit": 400,
        "acceleration": 20,
    },
}


class FakeBus:
    def __init__(self, arm):
        self.arm = arm

    def sync_read(self, register, motors=None, normalize=True, num_retry=0):
        assert register == "Torque_Enable" and normalize is False and num_retry == 2
        return dict.fromkeys(JOINTS, int(self.arm.torque))


class FakeArm:
    def __init__(self, torque=False, fail_after=None, fail_reads=(), fail_goals=0):
        self.torque = torque
        self.fail_after = fail_after
        self.fail_reads = set(fail_reads)
        self.fail_goals = fail_goals
        self.events = []
        self.goals = []
        self.reads = 0
        self.positions = dict.fromkeys(JOINTS, 0.0)
        self.bus = FakeBus(self)

    def read_telemetry(self):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise ConnectionError("serial glitch")
        if self.reads in self.fail_reads:
            raise ConnectionError("There is no status packet!")
        return {
            joint: {
                metric: (self.positions[joint] if metric == "position_deg" else 1.0)
                for metric in METRICS
            }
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
        self.goals.append(dict(goals))

    def disable_torque(self):
        self.events.append(("disable",))
        self.torque = False

    def disconnect(self):
        self.events.append(("disconnect",))


class FakeTwin:
    def __init__(self):
        self.static = []
        self.poses = []

    def set_joints_deg(self, joints):
        self.joints = dict(joints)

    def log_static(self, entity_root="world/robot", rgba=None):
        self.static.append((entity_root, rgba))

    def log_pose(self, entity_root="world/robot"):
        self.poses.append(entity_root)

    def is_pose_safe(self, joints):
        return True

    def safety_margins(self, joints):
        return {"table": 1.0}


class FakeCamera:
    def __init__(self):
        self.started = False
        self.stopped = False
        self.actual_fps = 30.0

    def start(self):
        self.started = True
        return self

    def stop(self, timeout=None):
        self.stopped = True

    def latest(self):
        return np.zeros((48, 64, 3), dtype=np.uint8), time.time()


class FakeKeys:
    def __init__(self, script):
        self.script = list(script)
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False

    def read_keys(self):
        return list(self.script.pop(0)) if self.script else []


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class Answers:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt=""):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture
def recording():
    rr.init("so101_live_test")
    return rr.memory_recording()


def run(arm, answers, jog=False, keys=None, cameras=None, max_ticks=10, twin=None, printed=None):
    clock = FakeClock()
    twin = twin or FakeTwin()
    run_live(
        CFG,
        arm,
        cameras or {},
        twin,
        jog=jog,
        key_source=keys,
        input_fn=answers,
        print_fn=(lambda *a, **k: None) if printed is None else printed.append,
        clock=clock,
        sleep=clock.sleep,
        max_ticks=max_ticks,
    )
    return twin


def test_mode_a_torque_off_never_prompts_or_writes(recording):
    arm = FakeArm(torque=False)
    cam = FakeCamera()
    twin = run(arm, Answers(), cameras={"wrist": cam}, max_ticks=60)
    assert arm.events == [("disconnect",)]
    assert arm.reads == 60
    assert twin.static == [("world/robot", None)]
    assert twin.poses.count("world/robot") == 60
    assert cam.started and cam.stopped
    assert recording.num_msgs() > 0


def test_mode_a_disables_torque_after_confirmation(recording):
    arm = FakeArm(torque=True)
    answers = Answers("")
    run(arm, answers, max_ticks=3)
    assert len(answers.prompts) == 1 and "Support the arm" in answers.prompts[0]
    assert arm.events == [("disable",), ("disconnect",)]


def test_mode_a_ctrl_c_at_prompt_keeps_torque(recording):
    arm = FakeArm(torque=True)
    run(arm, Answers(KeyboardInterrupt()), max_ticks=3)
    assert arm.events == [("disconnect",)]
    assert arm.reads == 0


def test_mode_b_requires_yes(recording):
    arm = FakeArm()
    run(arm, Answers("y"), jog=True, keys=FakeKeys([]))
    assert arm.events == [("disconnect",)]


def test_mode_b_jogs_and_exits_holding(recording):
    arm = FakeArm()
    keys = FakeKeys(["", "q", "q", "q", "x"])
    twin = run(arm, Answers("yes", ""), jog=True, keys=keys)
    assert arm.events[0] == ("enable", 400, 20)
    jog_goals = arm.goals[:-1]
    assert jog_goals and all(g["shoulder_pan"] > 0 for g in jog_goals)
    assert arm.goals[-1] == arm.positions
    assert arm.events[-1] == ("disconnect",)
    assert ("disable",) not in arm.events
    assert keys.entered and keys.exited
    assert (TARGET_ROOT, [0.2, 0.6, 1.0, 0.35]) in twin.static
    assert TARGET_ROOT in twin.poses


def test_mode_b_exception_sends_hold_then_asks(recording):
    arm = FakeArm(fail_after=3)
    answers = Answers("yes", "y")
    with pytest.raises(ConnectionError):
        run(arm, answers, jog=True, keys=FakeKeys(["q"] * 10), max_ticks=100)
    assert arm.reads == 3 + 25
    kinds = [e[0] for e in arm.events]
    assert kinds[-3:] == ["goal", "disable", "disconnect"]
    assert arm.goals[-1] == arm.positions
    assert "Disable torque" in answers.prompts[-1]


def test_mode_b_ctrl_c_holds_and_default_keeps_torque(recording):
    class InterruptingKeys(FakeKeys):
        def read_keys(self):
            raise KeyboardInterrupt

    arm = FakeArm()
    run(arm, Answers("yes", KeyboardInterrupt()), jog=True, keys=InterruptingKeys([]))
    kinds = [e[0] for e in arm.events]
    assert kinds == ["enable", "goal", "disconnect"]
    assert arm.torque


def test_ctrl_c_while_stopping_cameras_still_stops_all_and_disconnects(recording):
    class StuckCamera(FakeCamera):
        def stop(self, timeout=None):
            self.timeout = timeout
            raise KeyboardInterrupt

    stuck, other = StuckCamera(), FakeCamera()
    arm = FakeArm()
    run(arm, Answers(), cameras={"top": stuck, "wrist": other}, max_ticks=3)
    assert stuck.timeout is not None and stuck.timeout <= 2.0
    assert other.stopped
    assert arm.events[-1] == ("disconnect",)


def test_mode_b_ctrl_c_during_hold_read_holds_last_measured(recording):
    class InterruptingKeys(FakeKeys):
        def read_keys(self):
            raise KeyboardInterrupt

    class InterruptedReadArm(FakeArm):
        position_reads = 0

        def read_positions_deg(self):
            self.position_reads += 1
            if self.position_reads > 1:
                raise KeyboardInterrupt
            return super().read_positions_deg()

    arm = InterruptedReadArm()
    run(arm, Answers("yes", ""), jog=True, keys=InterruptingKeys([]))
    kinds = [e[0] for e in arm.events]
    assert kinds == ["enable", "goal", "disconnect"]
    assert arm.goals[-1] == arm.positions


def test_camera_logger_rate_limits(recording):
    class StampedCamera:
        def __init__(self):
            self.stamp = 0.0

        def latest(self):
            return np.zeros((8, 8, 3), dtype=np.uint8), self.stamp

    cam = StampedCamera()
    logger = CameraLogger({"left": cam}, max_hz=15)
    logged = 0
    for i in range(30):
        cam.stamp = 1000.0 + i / 30
        logged += logger.poll()
    assert 14 <= logged <= 16


def test_mode_a_survives_isolated_read_errors_and_warns_once_per_second(recording):
    arm = FakeArm(fail_reads=range(2, 401, 2))
    printed = []
    twin = run(arm, Answers(), max_ticks=400, printed=printed)
    assert arm.reads == 400
    assert twin.poses.count("world/robot") == 200
    warnings = [line for line in printed if line.startswith("WARNING")]
    assert 7 <= len(warnings) <= 9
    assert arm.events == [("disconnect",)]


def test_mode_a_fatal_after_25_consecutive_read_failures(recording):
    arm = FakeArm(fail_reads=range(5, 30))
    printed = []
    with pytest.raises(ConnectionError):
        run(arm, Answers(), max_ticks=100, printed=printed)
    assert arm.reads == 29
    assert arm.events == [("disconnect",)]
    assert any("25 times in a row" in line for line in printed)


def test_mode_a_success_resets_failure_counter(recording):
    arm = FakeArm(fail_reads=[*range(2, 26), *range(27, 51)])
    run(arm, Answers(), max_ticks=60)
    assert arm.reads == 60


def test_mode_b_failed_read_skips_jog_step(recording):
    arm = FakeArm(fail_reads=[2])
    keys = FakeKeys(["", "q", "q"])
    run(arm, Answers("yes", ""), jog=True, keys=keys, max_ticks=3)
    assert keys.script == ["q"]


def test_mode_b_failed_goal_write_retried_next_tick(recording):
    arm = FakeArm(fail_goals=1)
    printed = []
    keys = FakeKeys(["", "q"])
    run(arm, Answers("yes", ""), jog=True, keys=keys, max_ticks=3, printed=printed)
    jog_goals = arm.goals[:-1]
    assert len(jog_goals) == 1 and jog_goals[0]["shoulder_pan"] > 0
    assert any("WARNING: goal write failed" in line for line in printed)


def test_mode_b_fatal_after_25_goal_write_failures_holds_and_asks(recording):
    arm = FakeArm(fail_goals=25)
    answers = Answers("yes", "")
    with pytest.raises(OSError):
        run(arm, answers, jog=True, keys=FakeKeys(["q"] * 100), max_ticks=100)
    assert arm.goals[-1] == arm.positions
    assert "Disable torque" in answers.prompts[-1]
    assert arm.events[-1] == ("disconnect",)


def test_viz_config_defaults_override_and_light():
    assert viz_config({})["rerun_hz"] == 15
    assert viz_config({"viz": {"rerun_hz": 20}})["rerun_hz"] == 20
    light = viz_config({"viz": {"rerun_hz": 20}}, light=True)
    assert light["rerun_3d"] is False
    assert light["camera_log_hz"] == LIGHT_VIZ["camera_log_hz"]
    assert light["rerun_hz"] == 10


def test_rerun_logging_decimated_while_loop_runs_full_rate(recording):
    cfg = {**CFG, "viz": {"rerun_hz": 10}}
    clock = FakeClock()
    arm, twin = FakeArm(), FakeTwin()
    run_live(
        cfg,
        arm,
        {},
        twin,
        input_fn=Answers(),
        print_fn=lambda *a, **k: None,
        clock=clock,
        sleep=clock.sleep,
        max_ticks=100,
    )
    assert 18 <= len(twin.poses) <= 22


def test_rerun_3d_off_skips_twin_poses(recording):
    cfg = {**CFG, "viz": {"rerun_3d": False}}
    clock = FakeClock()
    twin = FakeTwin()
    run_live(
        cfg,
        FakeArm(),
        {},
        twin,
        input_fn=Answers(),
        print_fn=lambda *a, **k: None,
        clock=clock,
        sleep=clock.sleep,
        max_ticks=20,
    )
    assert twin.poses == [] and twin.static == []


def test_downscale_halves_frame():
    assert downscale(np.zeros((480, 640, 3), dtype=np.uint8), 0.5).shape == (240, 320, 3)
    assert downscale(np.zeros((48, 64, 3), dtype=np.uint8), 1.0).shape == (48, 64, 3)
