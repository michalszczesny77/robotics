import math
import threading
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101 import clear_view, perception
from robotics.envs.so101 import watch as watch_mod
from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.clear_view import (
    CLEAR_VIEW_OVERRIDES,
    clear_view_poses,
    move_clear,
    occlusion_fraction,
    path_is_safe,
)
from robotics.envs.so101.policy_runner import home_real_deg, redetect_layout
from robotics.envs.so101.task_scene import TaskLayout

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "data/models/so101/scene.xml"
CALIB = ROOT / "outputs/calib/top_extrinsics.yaml"
PAN_I = JOINTS.index("shoulder_pan")


class FakeTwin:
    # Table clearance falls as the shoulder lift rises past -90 deg; pan is free.
    table_margin_m = 0.02

    def __init__(self, ranges=None):
        self.ranges = ranges or {j: (-180.0, 180.0) for j in JOINTS}

    def to_real_deg(self, model_rad):
        return {k: math.degrees(v) for k, v in model_rad.items()}

    def in_model_range(self, joints_deg):
        return all(self.ranges[j][0] <= v <= self.ranges[j][1] for j, v in joints_deg.items())

    def table_clearance_m(self, joints_deg):
        return 0.10 - max(0.0, joints_deg["shoulder_lift"] + 90.0) * 0.01

    def is_pose_safe(self, joints_deg):
        return self.in_model_range(joints_deg) and (
            self.table_clearance_m(joints_deg) >= self.table_margin_m
        )


class FakeArm:
    def __init__(self, pose):
        self.pose = dict(pose)
        self.goals = []

    def read_positions_deg(self):
        return dict(self.pose)

    def calibrated_ranges_deg(self):
        return self.ranges

    ranges = {j: (-180.0, 180.0) for j in JOINTS}

    def set_goal_deg(self, goals):
        self.goals.append(dict(goals))
        self.pose = dict(goals)


def _pose_dict(arr):
    return {j: float(v) for j, v in zip(JOINTS, arr, strict=True)}


def test_occlusion_fraction_counts_arm_pixels_inside_workspace(monkeypatch):
    workspace = np.zeros((10, 10), bool)
    workspace[:, :5] = True
    arm = np.zeros((10, 10), bool)
    arm[:5, :] = True
    monkeypatch.setattr(perception, "arm_mask", lambda twin, joints, cam, grow_px=0: arm)
    assert occlusion_fraction(None, {}, {}, workspace) == pytest.approx(0.5)
    assert occlusion_fraction(None, {}, {}, np.zeros((10, 10), bool)) == 0.0


def test_poses_are_home_with_overrides():
    twin = FakeTwin()
    home = home_real_deg(twin)
    poses = clear_view_poses(twin)
    assert len(poses) == len(CLEAR_VIEW_OVERRIDES) >= 1
    for pose, override in zip(poses, CLEAR_VIEW_OVERRIDES, strict=True):
        for i, name in enumerate(JOINTS):
            expected = override.get(name, home[i])
            assert pose[i] == pytest.approx(expected)
    # the gripper and wrist roll are never touched
    for name in ("wrist_roll", "gripper"):
        assert all(p[JOINTS.index(name)] == home[JOINTS.index(name)] for p in poses)


def test_path_is_safe_checks_table_margin_and_goal_range():
    twin = FakeTwin(ranges={**{j: (-180.0, 180.0) for j in JOINTS}, "shoulder_pan": (-90.0, 90.0)})
    start = np.array([0.0, -100.0, 70.0, 70.0, -84.0, -33.0])
    ok_goal = start.copy()
    ok_goal[PAN_I] = 70.0
    assert path_is_safe(twin, start, ok_goal)
    out_of_range = start.copy()
    out_of_range[PAN_I] = 120.0
    assert not path_is_safe(twin, start, out_of_range)
    assert path_is_safe(twin, start, out_of_range, check_goal_range=False)
    low = start.copy()
    low[1] = -40.0
    assert not path_is_safe(twin, start, low)


def test_move_clear_moves_when_safe_and_refuses_when_not():
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    target = clear_view_poses(twin)[0]
    lines = []
    assert move_clear(arm, twin, target, print_fn=lines.append)
    assert arm.pose["shoulder_pan"] == pytest.approx(target[PAN_I], abs=2.0)
    unsafe = target.copy()
    unsafe[1] = 0.0
    arm2 = FakeArm(_pose_dict(home))
    assert not move_clear(arm2, twin, unsafe, print_fn=lines.append)
    assert arm2.goals == []
    assert any("too close to the table" in line for line in lines)


def test_move_clear_skips_a_pose_the_calibrated_range_would_clamp():
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    arm.ranges = {**arm.ranges, "shoulder_pan": (-60.0, 60.0)}
    target = clear_view_poses(twin)[0]
    lines = []
    assert not move_clear(arm, twin, target, print_fn=lines.append)
    assert arm.goals == []
    assert any("calibrated joint ranges" in line for line in lines)


def test_move_clear_announces_the_autonomous_move_and_checks_every_step():
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    lines = []
    assert move_clear(arm, twin, clear_view_poses(twin)[0], print_fn=lines.append)
    assert lines[0].startswith("AUTONOMOUS MOVE")


def test_move_to_home_holds_when_a_step_fails_the_safety_check():
    from robotics.envs.so101.policy_runner import move_to_home

    twin = FakeTwin()
    arm = FakeArm(_pose_dict(home_real_deg(twin)))
    lines = []
    assert not move_to_home(
        arm,
        clear_view_poses(twin)[0],
        print_fn=lines.append,
        step_check=lambda current, nxt: False,
    )
    assert any("holding" in line for line in lines)


@pytest.mark.skipif(
    not MODEL_PATH.exists() or not CALIB.exists(), reason="need model and top camera calibration"
)
def test_chosen_poses_clear_the_workspace_and_are_reachable():
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.twin import So101Twin

    cfg = load_config()
    t = cfg["twin"]
    twin = So101Twin(
        t["model_path"], t.get("joint_map"), t.get("table_z", 0.0), t.get("table_margin_m", 0.02)
    )
    cam = perception.load_camera(cfg)
    workspace = clear_view.workspace_mask(cam, float(t["table_z"]))
    home = home_real_deg(twin)
    at_home = occlusion_fraction(twin, _pose_dict(home), cam, workspace)
    assert at_home > 0.2
    poses = clear_view_poses(twin)
    for pose in poses:
        assert clear_view.pose_is_parkable(twin, pose, home)
        assert twin.table_clearance_m(_pose_dict(pose)) >= clear_view.PARK_MIN_CLEARANCE_M
        assert occlusion_fraction(twin, _pose_dict(pose), cam, workspace) < 0.05
    assert occlusion_fraction(twin, _pose_dict(poses[-1]), cam, workspace) < 0.01


class SeqStream:
    def latest(self):
        return np.zeros((4, 4, 3), np.uint8), 0.0


def _det(cube_xy=None):
    empty = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
    cube = dict(empty) if cube_xy is None else {**empty, "present": True, "xy": cube_xy}
    return {
        "cube": cube,
        "cylinder": dict(empty),
        "x": {"present": True, "xy": (0.3, 0.05), "yaw": 0.0, "score": 0.9},
    }


def _patch_detection(monkeypatch, arm, cube_visible_when):
    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(
        perception,
        "detect_from_frames",
        lambda *a, **k: _det((0.2, 0.1) if cube_visible_when(arm.pose) else None),
    )
    monkeypatch.setattr(clear_view, "cube_near_arm", lambda *a, **k: False)


def _go_to_factory(arm, calls):
    def go_to(pose):
        calls.append(np.asarray(pose))
        arm.pose = _pose_dict(pose)
        return True

    return go_to


def test_redetect_parks_when_cube_hidden_at_home_then_returns_home(monkeypatch):
    twin = FakeTwin()
    home = home_real_deg(twin)
    poses = clear_view_poses(twin)
    arm = FakeArm(_pose_dict(home))
    _patch_detection(monkeypatch, arm, lambda pose: pose["shoulder_pan"] > 50)
    calls = []
    layout = redetect_layout(
        arm,
        twin,
        {},
        SeqStream(),
        0.0,
        TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3, 0.05)),
        collect_s=0.1,
        view_poses=poses,
        go_to=_go_to_factory(arm, calls),
    )
    assert layout is not None and layout.cube_xy == (0.2, 0.1)
    assert len(calls) == 2
    assert np.allclose(calls[0], poses[0])
    assert np.allclose(calls[-1], home)


def test_redetect_tries_every_pose_then_goes_home_and_gives_up(monkeypatch):
    twin = FakeTwin()
    home = home_real_deg(twin)
    poses = clear_view_poses(twin)
    arm = FakeArm(_pose_dict(home))
    _patch_detection(monkeypatch, arm, lambda pose: False)
    calls = []
    layout = redetect_layout(
        arm,
        twin,
        {},
        SeqStream(),
        0.0,
        TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3, 0.05)),
        collect_s=0.1,
        view_poses=poses,
        go_to=_go_to_factory(arm, calls),
    )
    assert layout is None
    assert len(calls) == len(poses) + 1
    assert np.allclose(calls[-1], home)


def test_redetect_does_not_park_when_cube_seen_or_no_poses(monkeypatch):
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    previous = TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3, 0.05))
    calls = []
    _patch_detection(monkeypatch, arm, lambda pose: True)
    layout = redetect_layout(
        arm,
        twin,
        {},
        SeqStream(),
        0.0,
        previous,
        collect_s=0.1,
        view_poses=clear_view_poses(twin),
        go_to=_go_to_factory(arm, calls),
    )
    assert layout is not None and calls == []
    _patch_detection(monkeypatch, arm, lambda pose: False)
    assert (
        redetect_layout(
            arm, twin, {}, SeqStream(), 0.0, previous, collect_s=0.1, view_poses=None, go_to=None
        )
        is None
    )
    assert calls == []


def test_redetect_parks_when_cube_sits_beside_the_arm(monkeypatch):
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    _patch_detection(monkeypatch, arm, lambda pose: True)
    monkeypatch.setattr(
        clear_view, "cube_near_arm", lambda twin, joints, *a, **k: joints["shoulder_pan"] < 50
    )
    calls = []
    layout = redetect_layout(
        arm,
        twin,
        {},
        SeqStream(),
        0.0,
        TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.3, 0.05)),
        collect_s=0.1,
        view_poses=clear_view_poses(twin),
        go_to=_go_to_factory(arm, calls),
    )
    assert layout is not None
    assert len(calls) == 2 and np.allclose(calls[-1], home)


class DummyRecorder:
    def __init__(self, *a, **k):
        pass

    def start(self):
        pass

    def stop(self):
        pass


def _run_watch(monkeypatch, tmp_path, cube_visible_when, clear_view_flag, seconds):
    twin = FakeTwin()
    home = home_real_deg(twin)
    arm = FakeArm(_pose_dict(home))
    moves = []

    def fake_move_clear(arm_, twin_, pose, stop_event=None, print_fn=print):
        moves.append(np.asarray(pose))
        arm_.pose = _pose_dict(pose)
        return True

    runs = []

    def fake_episode(*args, **kwargs):
        runs.append(dict(arm.pose))
        stop.set()
        return {"status": "returned_home", "seconds": 0.1}

    stop = threading.Event()
    monkeypatch.setattr(watch_mod, "move_clear", fake_move_clear)
    monkeypatch.setattr(watch_mod, "run_real_episode", fake_episode)
    monkeypatch.setattr(watch_mod, "EpisodeRecorder", DummyRecorder)
    monkeypatch.setattr(watch_mod, "write_attempt_meta", lambda *a, **k: None)
    monkeypatch.setattr(watch_mod, "cube_near_arm", lambda *a, **k: False)
    monkeypatch.setattr(watch_mod, "CLEAR_VIEW_AFTER_S", 0.3)
    monkeypatch.setattr(perception, "live_frame_to_bgr", lambda frame, cam: frame)
    monkeypatch.setattr(
        perception,
        "detect_scene",
        lambda img, cam, twin_, joints, tz: _det((0.2, 0.1) if cube_visible_when(joints) else None),
    )
    monkeypatch.setattr(perception, "overlay", lambda *a, **k: np.zeros((4, 4, 3), np.uint8))
    threading.Timer(seconds, stop.set).start()
    watch_mod.watch_real(
        arm,
        twin,
        {},
        SeqStream(),
        object(),
        {"twin": {"table_z": 0.0}},
        hz=100,
        speed_limit_deg_s=200,
        range_margin_deg=0,
        max_seconds=1,
        home_tol_deg=8,
        static_s=0.3,
        stop_event=stop,
        show=False,
        send=True,
        run_root=tmp_path / "watch",
        max_runs=1,
        auto_judge=False,
        result_prompt=False,
        clear_view=clear_view_flag,
    )
    stop.set()
    return home, moves, runs


def test_watch_parks_looks_then_returns_home_before_the_run(monkeypatch, tmp_path):
    home, moves, runs = _run_watch(
        monkeypatch, tmp_path, lambda joints: joints["shoulder_pan"] > 50, True, 8.0
    )
    assert len(moves) == 2
    assert moves[0][PAN_I] > 50
    assert np.allclose(moves[1], home)
    assert len(runs) == 1
    assert runs[0]["shoulder_pan"] == pytest.approx(home[PAN_I])


def test_watch_without_clear_view_never_moves(monkeypatch, tmp_path):
    _home, moves, runs = _run_watch(monkeypatch, tmp_path, lambda joints: False, False, 1.5)
    assert moves == [] and runs == []


def test_watch_tries_both_poses_then_goes_home_when_no_cube(monkeypatch, tmp_path):
    home, moves, runs = _run_watch(monkeypatch, tmp_path, lambda joints: False, True, 5.0)
    assert len(moves) == len(CLEAR_VIEW_OVERRIDES) + 1
    assert np.allclose(moves[-1], home)
    assert runs == []


def test_no_clear_view_flag_is_parsed(monkeypatch):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "so101_run_policy_cli", ROOT / "scripts/so101_run_policy.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["x", "--real", "--expert"])
    assert module.parse_args().no_clear_view is False
    monkeypatch.setattr(sys, "argv", ["x", "--real", "--expert", "--no-clear-view"])
    assert module.parse_args().no_clear_view is True
