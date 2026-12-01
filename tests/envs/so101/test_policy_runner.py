import json
import math
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.policy_runner import (
    HOME_RETURN_TOL_DEG,
    RECOVER_HOME_SPEED_DEG_S,
    RECOVER_HOME_TOL_DEG,
    RECOVER_LIFT_FALLBACK_DEG,
    RECOVER_LIFT_M,
    RECOVER_LIFT_MAX_M,
    RECOVER_OPEN_DEG,
    REDETECT_AT_DEG,
    REDETECT_SETTLE_S,
    _recover_lift_dz,
    confirm_real,
    lift_pose,
    load_objects_yaml,
    move_to_home,
    near_home,
    redetect_layout,
    refusal_message,
    run_real,
    run_real_episode,
    run_with_retries,
    safe_command,
    should_retry,
    write_attempt_meta,
)
from robotics.envs.so101.task_scene import HOME_CTRL, TaskLayout
from robotics.envs.so101.twin import So101Twin

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"

HAS_MODEL = MODEL_PATH.exists()


def _write_yaml(tmp_path, text):
    path = tmp_path / "objects.yaml"
    path.write_text(textwrap.dedent(text).strip() + "\n")
    return path


def test_load_objects_yaml_full(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        cube: {xy: [0.22, 0.07], yaw_deg: 10}
        cylinder: {xy: [0.21, 0.01]}
        x: {xy: [0.22, -0.07]}
        """,
    )
    layout = load_objects_yaml(path)
    assert layout.cube_present and layout.cylinder_present
    assert layout.cube_xy == (0.22, 0.07)
    assert layout.cube_yaw == pytest.approx(math.radians(10))
    assert layout.cylinder_xy == (0.21, 0.01)
    assert layout.x_xy == (0.22, -0.07)


def test_load_objects_yaml_no_cube(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        cylinder: {xy: [0.22, 0.0]}
        x: {xy: [0.30, -0.05]}
        """,
    )
    layout = load_objects_yaml(path)
    assert not layout.cube_present and layout.cylinder_present
    assert layout.x_xy == (0.30, -0.05)


def test_load_objects_yaml_no_cylinder(tmp_path):
    path = _write_yaml(
        tmp_path,
        """
        cube: {xy: [0.18, 0.04], yaw_deg: 0}
        x: {xy: [0.22, -0.07]}
        """,
    )
    layout = load_objects_yaml(path)
    assert layout.cube_present and not layout.cylinder_present


def test_near_home():
    home = np.zeros(6)
    assert near_home(home, home, 1.0)
    assert not near_home(home + 2.0, home, 1.0)
    assert near_home(home + [1, 0, 0, 0, 0, 0], home, 1.0)


class FakeTwin:
    def __init__(self, safe, model_ranges=None):
        self.safe = safe
        self.model_ranges = model_ranges or {j: (-180.0, 180.0) for j in JOINTS}

    def model_ranges_deg(self):
        return self.model_ranges

    def is_pose_safe(self, joints_deg):
        return self.safe

    def safety_margins(self, joints_deg):
        return {k: 1.0 for k in joints_deg}


def test_safe_command_clamp_and_step():
    twin = FakeTwin(True)
    measured = {j: 0.0 for j in JOINTS}
    target = {j: 50.0 for j in JOINTS}
    ranges = {j: (-180.0, 180.0) for j in JOINTS}
    cmd = safe_command(measured, target, ranges, margin_deg=0.0, max_step_deg=2.0, twin=twin)
    assert cmd is not None
    for j in JOINTS:
        assert cmd[j] == pytest.approx(2.0)
    tight = {j: (0.0, 5.0) for j in JOINTS}
    cmd2 = safe_command(measured, target, tight, margin_deg=0.0, max_step_deg=10.0, twin=twin)
    for j in JOINTS:
        assert cmd2[j] == pytest.approx(5.0)


def test_safe_command_clamps_to_model_range_instead_of_rejecting():
    twin = FakeTwin(True, {j: (-10.0, 10.0) for j in JOINTS})
    measured = {j: 0.0 for j in JOINTS}
    target = {j: 50.0 for j in JOINTS}
    ranges = {j: (-180.0, 180.0) for j in JOINTS}
    cmd = safe_command(measured, target, ranges, 0.0, 100.0, twin)
    assert cmd is not None
    for j in JOINTS:
        assert cmd[j] == pytest.approx(10.0 - 0.05)


def test_safe_command_unsafe_returns_none():
    twin = FakeTwin(False)
    measured = {j: 0.0 for j in JOINTS}
    target = dict(measured)
    ranges = {j: (-180.0, 180.0) for j in JOINTS}
    assert safe_command(measured, target, ranges, 0.0, 10.0, twin) is None


def test_confirm_real_yes_only():
    assert confirm_real({"a": 1}, input_fn=lambda _=None: "yes")
    assert not confirm_real({"a": 1}, input_fn=lambda _=None: "y")
    assert not confirm_real({"a": 1}, input_fn=lambda _=None: "no")


class FakeArm:
    def __init__(self, pose, wide=True):
        self.pose = dict(pose)
        self.wide = wide
        self.goals = []
        self.torque_calls = []
        self.disabled_torque = False
        self.connected = True

    def read_positions_deg(self):
        return dict(self.pose)

    def calibrated_ranges_deg(self):
        if self.wide:
            return {j: (-180.0, 180.0) for j in JOINTS}
        return {j: (0.0, 10.0) for j in JOINTS}

    def hold_and_enable_torque(self, torque_limit, acceleration):
        self.torque_calls.append((torque_limit, acceleration))

    def set_goal_deg(self, goals):
        self.goals.append(dict(goals))
        self.pose = dict(goals)

    def disable_torque(self):
        self.disabled_torque = True


class SafeTwin:
    def __init__(self, inner):
        self._inner = inner

    def to_real_deg(self, model_rad):
        return self._inner.to_real_deg(model_rad)

    def model_ranges_deg(self):
        return self._inner.model_ranges_deg()

    def is_pose_safe(self, joints_deg):
        return True

    def safety_margins(self, joints_deg):
        return {k: 1.0 for k in joints_deg}


class FakePolicy:
    def __init__(self, offset):
        self.offset = offset
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def act(self, joints_deg, scene):
        return np.asarray(joints_deg, dtype=np.float32) + self.offset


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_move_to_home_reaches_home_within_step():
    home = np.array([10.0, -20.0, 30.0, 5.0, 0.0, 15.0])
    offsets = [30, -25, 12, 0, 4, -31]
    start = {j: float(h + o) for j, h, o in zip(JOINTS, home, offsets, strict=True)}
    arm = FakeArm(start)
    assert move_to_home(arm, home, speed_deg_s=200.0, hz=500.0, print_fn=lambda *_: None)
    max_step = 200.0 / 500.0
    prev = start
    for goal in arm.goals:
        assert all(abs(goal[j] - prev[j]) <= max_step + 1e-9 for j in JOINTS)
        prev = goal
    assert all(abs(arm.pose[j] - home[i]) <= 2.0 for i, j in enumerate(JOINTS))


def test_move_to_home_timeout_and_stop():
    home = np.zeros(6)
    arm = FakeArm({j: 100.0 for j in JOINTS})
    assert not move_to_home(
        arm, home, speed_deg_s=1.0, hz=500.0, timeout_s=0.05, print_fn=lambda *_: None
    )
    stop = threading.Event()
    stop.set()
    assert not move_to_home(arm, home, stop_event=stop)


def test_move_to_home_clips_to_ranges():
    arm = FakeArm({j: 5.0 for j in JOINTS}, wide=False)
    assert move_to_home(arm, np.full(6, 50.0), speed_deg_s=200.0, hz=500.0)
    assert all(0.0 <= g[j] <= 10.0 for g in arm.goals for j in JOINTS)


def _far_arm_and_home(twin):
    home = twin.to_real_deg(dict(zip(JOINTS, HOME_CTRL, strict=True)))
    far = dict(home)
    far["shoulder_pan"] += 30.0
    return FakeArm(far)


def _run_real_far(arm, twin, send):
    return run_real(
        arm,
        twin,
        FakePolicy(np.zeros(6, dtype=np.float32)),
        TaskLayout(),
        hz=25,
        speed_limit_deg_s=30,
        range_margin_deg=0,
        torque_limit=100,
        acceleration=10,
        max_seconds=0.1,
        home_tol_deg=15,
        stop_event=threading.Event(),
        send=send,
        input_fn=lambda _=None: "",
        print_fn=lambda *_: None,
    )


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_run_real_moves_to_home_when_far():
    twin = SafeTwin(So101Twin(MODEL_PATH, None, 0.0, 0.02))
    arm = _far_arm_and_home(twin)
    _run_real_far(arm, twin, send=True)
    assert arm.torque_calls == [(100, 10)]
    assert arm.goals


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_run_real_dry_run_refuses_not_near_home():
    twin = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    arm = _far_arm_and_home(twin)
    with pytest.raises(RuntimeError, match="near home"):
        _run_real_far(arm, twin, send=False)
    assert arm.goals == []


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_run_real_dry_run_no_torque_or_goals():
    twin = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    home_named = twin.to_real_deg(dict(zip(JOINTS, HOME_CTRL, strict=True)))
    arm = FakeArm(home_named)
    policy = FakePolicy(np.ones(6, dtype=np.float32))
    stop = threading.Event()
    run_real(
        arm,
        twin,
        policy,
        TaskLayout(),
        hz=200,
        speed_limit_deg_s=30,
        range_margin_deg=0,
        torque_limit=100,
        acceleration=10,
        max_seconds=0.05,
        home_tol_deg=15,
        stop_event=stop,
        send=False,
        input_fn=lambda _=None: "",
    )
    assert arm.torque_calls == []
    assert arm.goals == []


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_run_real_send_respects_step_and_keeps_torque():
    inner = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    twin = SafeTwin(inner)
    home_named = inner.to_real_deg(dict(zip(JOINTS, HOME_CTRL, strict=True)))
    arm = FakeArm(home_named)
    max_step = 30.0 / 200.0
    policy = FakePolicy(np.full(6, max_step * 2, dtype=np.float32))
    stop = threading.Event()
    run_real(
        arm,
        twin,
        policy,
        TaskLayout(cube_present=False),
        hz=200,
        speed_limit_deg_s=30,
        range_margin_deg=0,
        torque_limit=100,
        acceleration=10,
        max_seconds=0.05,
        home_tol_deg=15,
        stop_event=stop,
        send=True,
        input_fn=lambda _=None: "",
    )
    assert len(arm.torque_calls) == 1
    assert not arm.disabled_torque
    model_ranges = inner.model_ranges_deg()
    prev = np.array(
        [
            min(max(home_named[j], model_ranges[j][0] + 0.05), model_ranges[j][1] - 0.05)
            for j in JOINTS
        ]
    )
    for goals in arm.goals:
        cmd = np.array([goals[j] for j in JOINTS])
        assert np.max(np.abs(cmd - prev)) <= max_step + 1e-5
        prev = cmd


class EmptyGripperArm(FakeArm):
    # Closing on nothing: the gripper reads hold_deg once the goal is closed.
    def __init__(self, pose, hold_deg=-60.0):
        super().__init__(pose)
        self.hold_deg = hold_deg

    def read_positions_deg(self):
        out = dict(self.pose)
        if out["gripper"] < -35.0:
            out["gripper"] = self.hold_deg
        return out


class CloseGripperPolicy:
    def __init__(self, home):
        self.home = np.asarray(home, dtype=np.float32)

    def reset(self):
        pass

    def act(self, joints_deg, scene):
        out = self.home.copy()
        out[JOINTS.index("shoulder_lift")] += REACH_OFFSET_DEG
        out[JOINTS.index("gripper")] = -60.0
        return out


REACH_OFFSET_DEG = 30.0


def _home_twin():
    from robotics.envs.so101.config import load_config

    cfg = load_config()
    inner = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), 0.0, 0.02)
    twin = SafeTwin(inner)
    home = twin.to_real_deg(dict(zip(JOINTS, HOME_CTRL, strict=True)))
    return twin, home


def _episode(arm, twin, home, max_seconds=5.0):
    return run_real_episode(
        arm,
        twin,
        CloseGripperPolicy([home[j] for j in JOINTS]),
        TaskLayout(),
        hz=100,
        speed_limit_deg_s=300,
        range_margin_deg=0,
        max_seconds=max_seconds,
        stop_event=threading.Event(),
        send=True,
        print_fn=lambda *_: None,
    )


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_missed_grasp_opens_lifts_and_homes():
    twin, home = _home_twin()
    arm = EmptyGripperArm(home)
    outcome = _episode(arm, twin, home)
    assert outcome["status"] == "missed_grasp"
    assert outcome["grasp_attempted"] and outcome["recovered"]
    lifted = home["shoulder_lift"] + REACH_OFFSET_DEG - RECOVER_LIFT_FALLBACK_DEG
    assert any(
        abs(g["gripper"] - RECOVER_OPEN_DEG) < 1e-6 and abs(g["shoulder_lift"] - lifted) < 1e-3
        for g in arm.goals
    )
    assert all(abs(arm.pose[j] - home[j]) <= 2.0 for j in JOINTS)


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_holding_cube_is_not_a_miss():
    twin, home = _home_twin()
    arm = EmptyGripperArm(home, hold_deg=-45.0)
    outcome = _episode(arm, twin, home, max_seconds=1.2)
    assert outcome["status"] == "timeout"
    # A timeout is not a miss, but the arm still backs off and goes home.
    assert outcome["recovered"]
    assert all(abs(arm.pose[j] - home[j]) <= 2.0 for j in JOINTS)


class TableTwin(SafeTwin):
    # The table is reached once shoulder_lift goes TABLE_AT_DEG past home.
    def __init__(self, inner, limit_deg):
        super().__init__(inner)
        self.limit_deg = limit_deg

    def is_pose_safe(self, joints_deg):
        return joints_deg["shoulder_lift"] < self.limit_deg


class PushDownPolicy:
    def __init__(self, home):
        self.home = np.asarray(home, dtype=np.float32)

    def reset(self):
        pass

    def act(self, joints_deg, scene):
        out = self.home.copy()
        out[JOINTS.index("shoulder_lift")] += 60.0
        return out


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_unsafe_without_grasp_backs_off_home_and_retries_once():
    plain, home = _home_twin()
    twin = TableTwin(plain._inner, home["shoulder_lift"] + 35.0)
    arm = FakeArm(home)
    policy = PushDownPolicy([home[j] for j in JOINTS])

    def run_attempt(layout, attempt):
        out = run_real_episode(
            arm,
            twin,
            policy,
            layout,
            hz=100,
            speed_limit_deg_s=300,
            range_margin_deg=0,
            max_seconds=5.0,
            stop_event=threading.Event(),
            send=True,
            print_fn=lambda *_: None,
        )
        assert out["status"] == "unsafe" and not out["grasp_attempted"]
        assert out["recovered"]
        assert all(abs(arm.pose[j] - home[j]) <= 2.0 for j in JOINTS)
        return out

    lowest = []
    orig_set = arm.set_goal_deg

    def track(goals):
        lowest.append(goals["shoulder_lift"])
        orig_set(goals)

    arm.set_goal_deg = track
    outcome = run_with_retries(
        TaskLayout(),
        run_attempt,
        lambda prev: TaskLayout(cube_xy=(0.2, 0.0), x_xy=prev.x_xy),
        max_attempts=3,
        print_fn=lambda *_: None,
    )
    assert outcome["attempts"] == ["unsafe", "unsafe"]
    assert max(lowest) < home["shoulder_lift"] + 35.0
    assert any(abs(g["gripper"] - RECOVER_OPEN_DEG) < 1e-6 for g in arm.goals)


def test_run_with_retries_caps_attempts():
    calls = []

    def run_attempt(layout, attempt):
        calls.append((attempt, layout.cube_xy))
        return {"status": "missed_grasp", "grasp_attempted": True}

    seen = iter([(0.2, 0.05), (0.21, 0.06)])
    outcome = run_with_retries(
        TaskLayout(),
        run_attempt,
        lambda prev: TaskLayout(cube_xy=next(seen), x_xy=prev.x_xy),
        max_attempts=3,
        print_fn=lambda *_: None,
    )
    assert [c[0] for c in calls] == [1, 2, 3]
    assert calls[1][1] == (0.2, 0.05) and calls[2][1] == (0.21, 0.06)
    assert outcome["attempts"] == ["missed_grasp"] * 3 and outcome["attempt"] == 3


def test_run_with_retries_stops_when_cube_lost_or_success():
    outcome = run_with_retries(
        TaskLayout(),
        lambda layout, attempt: {"status": "missed_grasp"},
        lambda prev: None,
        max_attempts=3,
        print_fn=lambda *_: None,
    )
    assert outcome["cube_lost"] and outcome["attempts"] == ["missed_grasp"]
    done = run_with_retries(
        TaskLayout(),
        lambda layout, attempt: {"status": "returned_home"},
        lambda prev: pytest.fail("no redetect after success"),
        max_attempts=3,
    )
    assert done["attempts"] == ["returned_home"]
    unsafe_no_grasp = run_with_retries(
        TaskLayout(),
        lambda layout, attempt: {"status": "unsafe", "grasp_attempted": False},
        lambda prev: prev,
        max_attempts=3,
    )
    assert unsafe_no_grasp["attempts"] == ["unsafe", "unsafe"]
    timeout = run_with_retries(
        TaskLayout(),
        lambda layout, attempt: {"status": "timeout"},
        lambda prev: pytest.fail("no retry after a timeout"),
        max_attempts=3,
    )
    assert timeout["attempts"] == ["timeout"]


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_miss_then_retry_with_fake_detection(monkeypatch, tmp_path):
    from robotics.envs.so101 import perception

    twin, home = _home_twin()
    arm = EmptyGripperArm(home)
    first = TaskLayout(cube_xy=(0.28, 0.016), x_xy=(0.31, 0.15))

    class FakeStream:
        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), 0.0

    det = {
        "cube": {"present": True, "xy": (0.25, 0.03), "yaw": 0.3, "score": 0.9},
        "cylinder": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
        "x": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
    }
    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(perception, "detect_from_frames", lambda *a, **k: det)
    layouts = []

    def run_attempt(layout, attempt):
        layouts.append(layout)
        arm.hold_deg = -60.0 if attempt == 1 else -45.0
        out = _episode(arm, twin, home, max_seconds=5.0 if attempt == 1 else 1.2)
        run_dir = tmp_path / f"run_1_try{attempt}"
        run_dir.mkdir()
        write_attempt_meta(run_dir, attempt, 3, policy="fake", outcome=out, layout=layout)
        return out

    outcome = run_with_retries(
        first,
        run_attempt,
        lambda prev: redetect_layout(arm, twin, {}, FakeStream(), 0.0, prev, collect_s=0.1),
        max_attempts=3,
        print_fn=lambda *_: None,
    )
    assert outcome["attempts"] == ["missed_grasp", "timeout"]
    assert layouts[1].cube_xy == (0.25, 0.03)
    assert layouts[1].x_xy == first.x_xy
    meta = json.loads((tmp_path / "run_1_try2" / "meta.json").read_text())
    assert meta["attempt"] == 2 and meta["max_attempts"] == 3


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_lift_pose_raises_tip_straight_up():
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.twin import tip_position

    cfg = load_config()
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    grasp = dict(zip(JOINTS, [-0.6, 22.2, -11.2, 88.3, -97.0, -59.4], strict=True))
    before = np.array(tip_position(twin, grasp))
    after = np.array(tip_position(twin, lift_pose(twin, grasp)))
    assert after[2] - before[2] == pytest.approx(RECOVER_LIFT_M, abs=0.005)
    assert np.hypot(*(after[:2] - before[:2])) < 0.01


class RefusingPolicy:
    status = "refused_cube_reach"

    def reset(self):
        pass

    def act(self, joints_deg, scene):
        return np.asarray(joints_deg, dtype=np.float32)


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_refusal_ends_try_at_once_with_reason_and_reach_hint():
    twin, home = _home_twin()
    arm = FakeArm(home)
    lines = []
    outcome = run_real_episode(
        arm,
        twin,
        RefusingPolicy(),
        TaskLayout(cube_xy=(0.31, 0.05), cube_present=True),
        hz=100,
        speed_limit_deg_s=300,
        range_margin_deg=0,
        max_seconds=40.0,
        stop_event=threading.Event(),
        send=True,
        print_fn=lines.append,
    )
    assert outcome["status"] == "refused"
    assert outcome["seconds"] < 5.0
    assert not should_retry(outcome)
    text = "\n".join(lines)
    assert "cube out of reach at r=0.31 m" in text
    assert "move it closer to the base" in text
    assert "WARNING" not in text
    assert "Phase times" in text


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_missed_grasp_reports_phase_times():
    twin, home = _home_twin()
    outcome = _episode(EmptyGripperArm(home), twin, home)
    assert {"approach_s", "grasp_s", "back_off_s"} <= set(outcome["phases"])


def test_refusal_message_only_for_refusals():
    layout = TaskLayout(cube_xy=(0.2, 0.0), cube_present=True)
    assert refusal_message("active", layout) is None
    assert refusal_message("refused_x_reach", layout).startswith("REFUSED: X out of reach")
    assert "wrist roll" in refusal_message("refused_roll", layout)


class GivesUpAfterMovingPolicy:
    def __init__(self, home):
        self.home = np.asarray(home, dtype=np.float32)
        self.calls = 0
        self.status = "active"

    def reset(self):
        pass

    def act(self, joints_deg, scene):
        self.calls += 1
        out = self.home.copy()
        if self.calls > 10:
            self.status = "gave_up"
        else:
            out[JOINTS.index("shoulder_lift")] += 20.0
        return out


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_gave_up_after_moving_backs_off_with_fast_home_move(monkeypatch):
    from robotics.envs.so101 import policy_runner

    twin, home = _home_twin()
    calls = []

    def spy(arm, home_deg, **kwargs):
        calls.append(kwargs)
        arm.set_goal_deg({j: float(home_deg[i]) for i, j in enumerate(JOINTS)})
        return True

    monkeypatch.setattr(policy_runner, "move_to_home", spy)
    outcome = run_real_episode(
        FakeArm(home),
        twin,
        GivesUpAfterMovingPolicy([home[j] for j in JOINTS]),
        TaskLayout(cube_xy=(0.2, 0.0), cube_present=True),
        hz=100,
        speed_limit_deg_s=300,
        range_margin_deg=0,
        max_seconds=5.0,
        stop_event=threading.Event(),
        send=True,
        print_fn=lambda *_: None,
    )
    assert outcome["status"] == "refused"
    assert "back_off_s" in outcome["phases"]
    assert len(calls) == 1
    assert calls[0]["speed_deg_s"] == RECOVER_HOME_SPEED_DEG_S
    assert calls[0]["tol_deg"] == RECOVER_HOME_TOL_DEG


class UnsafeTwin(SafeTwin):
    def is_pose_safe(self, joints_deg):
        return False

    def table_clearance_m(self, joints_deg):
        # any move of the lift joints reads as getting closer to the table
        return -(abs(joints_deg["shoulder_lift"]) + abs(joints_deg["elbow_flex"]))


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_back_off_holds_when_the_lift_fails_and_never_opens_the_gripper():
    from robotics.envs.so101.policy_runner import back_off_and_home

    twin, home = _home_twin()
    pose = dict(home)
    pose["shoulder_lift"] += 30.0
    arm = FakeArm(pose)
    lines = []
    ok = back_off_and_home(
        arm,
        UnsafeTwin(twin._inner),
        100,
        300,
        0,
        threading.Event(),
        print_fn=lines.append,
    )
    assert ok is False
    assert any("lift failed, holding; move the arm by hand" in line for line in lines)
    assert all(g["gripper"] == pose["gripper"] for g in arm.goals)


def test_retries_stop_when_the_arm_did_not_get_home():
    attempts = []

    def run_attempt(layout, attempt):
        attempts.append(attempt)
        return {"status": "unsafe", "grasp_attempted": True, "recovered": False}

    outcome = run_with_retries(
        TaskLayout(), run_attempt, lambda previous: previous, 3, print_fn=lambda *_: None
    )
    assert attempts == [1]
    assert outcome["status"] == "unsafe"


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_recover_lift_dz_stays_between_bounds():
    twin, home = _home_twin()
    dz = _recover_lift_dz(twin, home)
    assert RECOVER_LIFT_M <= dz <= RECOVER_LIFT_MAX_M
    assert _recover_lift_dz(object(), home) == RECOVER_LIFT_M


def test_redetect_constants_wait_for_settled_home():
    assert REDETECT_AT_DEG == HOME_RETURN_TOL_DEG
    assert REDETECT_SETTLE_S >= 0.2


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/so101_fetch_model.py to download the model")
def test_lift_pose_near_table_really_lifts_not_the_small_fallback():
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.twin import tip_position

    cfg = load_config()
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    # Lab 2026-12-01 181010 try 1: unsafe stop with the tip 1 mm above the table at r=0.19 m.
    low = dict(zip(JOINTS, [-9.8, 25.5, 14.8, 87.7, -112.6, -32.5], strict=True))
    before = np.array(tip_position(twin, low))
    lifted = lift_pose(twin, low, dz=0.099)
    after = np.array(tip_position(twin, lifted))
    assert after[2] - before[2] >= 0.05
    assert np.hypot(*(after[:2] - before[:2])) < 0.01
    assert twin.is_pose_safe(lifted)


def test_redetect_ignores_cube_candidate_on_the_x(monkeypatch):
    from robotics.envs.so101 import perception

    twin, home = _home_twin()
    previous = TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3037, 0.0561))

    class FakeStream:
        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), 0.0

    det = {
        "cube": {"present": True, "xy": (0.298, 0.058), "yaw": 0.3, "score": 0.9},
        "cylinder": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
        "x": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
    }
    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(perception, "detect_from_frames", lambda *a, **k: det)
    lines = []
    layout = redetect_layout(
        FakeArm(home), twin, {}, FakeStream(), 0.0, previous, collect_s=0.1, print_fn=lines.append
    )
    assert layout is None
    assert any("X tape" in line for line in lines)


def test_redetect_uses_few_frames(monkeypatch):
    from robotics.envs.so101 import perception

    twin, home = _home_twin()
    seen = []

    class FakeStream:
        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), 0.0

    def fake_detect(frames, *a, **k):
        seen.append(len(frames))
        return {
            "cube": {"present": True, "xy": (0.2, 0.1), "yaw": 0.0, "score": 0.9},
            "cylinder": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
            "x": {"present": True, "xy": (0.3, 0.05), "yaw": 0.0, "score": 0.9},
        }

    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(perception, "detect_from_frames", fake_detect)
    previous = TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3, 0.05))
    layout = redetect_layout(FakeArm(home), twin, {}, FakeStream(), 0.0, previous, collect_s=0.3)
    assert layout is not None and layout.cube_xy == (0.2, 0.1)
    assert seen == [3]


def test_redetect_keeps_cube_on_x_when_previous_cube_was_on_x(monkeypatch):
    from robotics.envs.so101 import perception

    twin, home = _home_twin()
    previous = TaskLayout(cube_xy=(0.30, 0.058), x_xy=(0.3037, 0.0561))

    class FakeStream:
        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), 0.0

    det = {
        "cube": {"present": True, "xy": (0.298, 0.058), "yaw": 0.3, "score": 0.9},
        "cylinder": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
        "x": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
    }
    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(perception, "detect_from_frames", lambda *a, **k: det)
    layout = redetect_layout(FakeArm(home), twin, {}, FakeStream(), 0.0, previous, collect_s=0.1)
    assert layout is not None and layout.cube_present
