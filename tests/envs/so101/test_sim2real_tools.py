import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.policy_runner import load_objects_yaml
from robotics.envs.so101.sim2real_log import (
    StopSession,
    TrialLogger,
    apply_status_reason,
    ask_result,
    average_tip_xyz,
    cube_yaw_deg_from_edge,
    judge_after_run,
    summarize_cam_vs_touch,
    summarize_records,
    write_objects_layout_yaml,
)
from robotics.envs.so101.task_scene import TaskLayout
from robotics.envs.so101.watch import watch_real

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"
CALIB = Path(__file__).resolve().parents[3] / "outputs/calib/top_intrinsics.yaml"


def _layout(**kw):
    base = TaskLayout()
    for k, v in kw.items():
        object.__setattr__(base, k, v)
    return base


def test_trial_logger_append_load_flush(tmp_path):
    logger = TrialLogger(root=tmp_path, date="2099-01-01")
    logger.append({"trial": 1, "success": True})
    logger.append({"trial": 2, "success": False})
    rows = logger.load()
    assert len(rows) == 2
    assert rows[0]["trial"] == 1 and "ts" in rows[0]
    text = logger.path.read_text()
    assert text.count("\n") == 2
    assert json.loads(text.splitlines()[0])["trial"] == 1


def test_judge_after_run_branches():
    before = _layout(
        cube_xy=(0.2, 0.1),
        cylinder_xy=(0.22, 0.12),
        x_xy=(0.15, 0.2),
        cylinder_present=True,
    )
    unknown = judge_after_run(before, None)
    assert unknown["success"] is None and unknown["reason"] == "unknown"
    drop = judge_after_run(
        before,
        _layout(cube_present=False, x_xy=before.x_xy),
    )
    assert drop["reason"] == "drop" and drop["success"] is False
    cyl_hit = judge_after_run(
        before,
        _layout(
            cube_xy=(0.15, 0.2),
            cylinder_present=False,
            x_xy=before.x_xy,
            cube_present=True,
        ),
    )
    assert cyl_hit["reason"] == "cylinder_hit"
    shifted = judge_after_run(
        before,
        _layout(
            cube_xy=(0.15, 0.2),
            cylinder_xy=(0.3, 0.3),
            x_xy=before.x_xy,
            cylinder_present=True,
            cube_present=True,
        ),
    )
    assert shifted["reason"] == "cylinder_hit"
    miss = judge_after_run(
        before,
        _layout(cube_xy=(0.2, 0.1), cylinder_xy=before.cylinder_xy, x_xy=before.x_xy),
    )
    assert miss["reason"] == "missed_x"
    ok = judge_after_run(
        before,
        _layout(cube_xy=(0.15, 0.2), cylinder_xy=before.cylinder_xy, x_xy=before.x_xy),
    )
    assert ok["reason"] == "success" and ok["success"] is True


def test_ask_result_enter_override_q():
    auto_ok = {"success": True, "reason": "success"}
    success, reason, source = ask_result(
        auto_ok, input_fn=lambda *_: "", print_fn=lambda *_a, **_k: None
    )
    assert (success, reason, source) == (True, "success", "auto")
    success, reason, source = ask_result(
        auto_ok,
        input_fn=lambda *_: "m",
        print_fn=lambda *_a, **_k: None,
    )
    assert (success, reason, source) == (False, "missed_x", "manual")
    unknown = {"success": None, "reason": "unknown"}
    calls = iter(["", "s"])
    success, reason, source = ask_result(
        unknown,
        input_fn=lambda *_: next(calls),
        print_fn=lambda *_a, **_k: None,
    )
    assert (success, reason, source) == (True, "success", "manual")
    with pytest.raises(StopSession):
        ask_result(auto_ok, input_fn=lambda *_: "q", print_fn=lambda *_a, **_k: None)


def test_summarize_records():
    records = [
        {"layout_name": "L1", "success": True, "reason": "success", "seconds": 10.0},
        {"layout_name": "L1", "success": False, "reason": "drop", "seconds": 12.0},
        {"layout_name": "L2", "success": True, "reason": "success", "seconds": 8.0},
    ]
    summary = summarize_records(records)
    assert summary["layouts"]["L1"]["n"] == 2
    assert summary["layouts"]["L1"]["successes"] == 1
    assert summary["layouts"]["L1"]["rate"] == 0.5
    assert summary["layouts"]["L1"]["reasons"]["drop"] == 1
    assert summary["overall"]["n"] == 3
    assert summary["overall"]["successes"] == 2


def test_cube_yaw_from_edge():
    assert cube_yaw_deg_from_edge((0.0, 0.0), (1.0, 0.0)) == 0.0
    assert cube_yaw_deg_from_edge((0.0, 0.0), (0.0, 1.0)) == 0.0
    assert cube_yaw_deg_from_edge((0.0, 0.0), (1.0, 1.0)) == 45.0


class FakeArm:
    def __init__(self, joints):
        self._joints = dict(joints)
        self.n = 0

    def read_positions_deg(self):
        self.n += 1
        return dict(self._joints)


class FakeTwin:
    pass


def test_average_tip_xyz_reject_and_ok():
    arm = FakeArm({j: 0.0 for j in JOINTS})

    def tip_xyz(joints):
        return [1.0, 2.0, 0.1]

    def sleep_free_read():
        return arm.read_positions_deg()

    result = average_tip_xyz(sleep_free_read, tip_xyz, duration_s=0.05, samples=3)
    assert result is not None
    mean, _ = result
    assert mean[0] == pytest.approx(1.0)

    class JumpyArm(FakeArm):
        def read_positions_deg(self):
            self.n += 1
            j = dict(self._joints)
            j[JOINTS[0]] = float(self.n)
            return j

    jumpy = JumpyArm({j: 0.0 for j in JOINTS})
    assert average_tip_xyz(jumpy.read_positions_deg, tip_xyz, duration_s=0.05, samples=3) is None


def test_write_objects_yaml_roundtrip(tmp_path):
    path = write_objects_layout_yaml(
        tmp_path / "layout.yaml",
        cube_xy=(0.2, 0.1),
        cube_yaw_deg=45.0,
        cylinder_xy=(0.22, 0.0),
        x_xy=(0.18, 0.2),
    )
    layout = load_objects_yaml(path)
    assert layout.cube_xy == (0.2, 0.1)
    assert layout.cube_yaw == pytest.approx(math.radians(45.0))
    assert layout.cylinder_xy == (0.22, 0.0)
    assert layout.x_xy == (0.18, 0.2)


def test_apply_status_reason():
    auto = {"success": True, "reason": "success"}
    assert apply_status_reason(auto, "unsafe", "auto") == (False, "unsafe_stop")
    assert apply_status_reason(auto, "timeout", "auto") == (False, "timeout")
    assert apply_status_reason(auto, "returned_home", "auto") == (True, "success")


@pytest.mark.skipif(
    not MODEL_PATH.exists() or not CALIB.exists(),
    reason="need model and top camera calibration",
)
def test_watch_real_logs_trial(tmp_path, monkeypatch):
    from robotics.envs.so101 import perception
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.twin import So101Twin

    cfg = load_config()
    inner = So101Twin(
        cfg["twin"]["model_path"],
        cfg["twin"].get("joint_map"),
        cfg["twin"]["table_z"],
    )

    class SafeTwinWrapper:
        def __getattr__(self, name):
            return getattr(inner, name)

        def is_pose_safe(self, joints_deg):
            return True

        def safety_margins(self, joints_deg):
            return {k: 1.0 for k in joints_deg}

    twin = SafeTwinWrapper()
    cam = perception.load_camera(cfg)
    layout = TaskLayout(cube_yaw=0.2, cylinder_present=False, x_xy=(0.21, -0.1))
    h, w = cam["size"][1], cam["size"][0]
    img = np.zeros((h, w, 3), np.uint8)

    def det():
        return {
            "cube": {"present": True, "xy": layout.cube_xy, "yaw": 0.0, "score": 1.0},
            "cylinder": {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0},
            "x": {"present": True, "xy": layout.x_xy, "yaw": 0.0, "score": 1.0},
        }

    class FakeStream:
        def latest(self):
            return img.copy(), time.time()

    class LagArm:
        def __init__(self):
            home_named = inner.to_real_deg(
                dict(zip(JOINTS, (0.0, -1.8, 1.07, 1.2, -1.57, 0.3), strict=True))
            )
            self.pose = {j: float(home_named[j]) for j in JOINTS}

        def read_positions_deg(self):
            return dict(self.pose)

        def calibrated_ranges_deg(self):
            return {j: (-180.0, 180.0) for j in JOINTS}

        def set_goal_deg(self, command):
            for j in JOINTS:
                self.pose[j] = float(command[j])

    class QuickPolicy:
        def reset(self):
            pass

        def act(self, obs, scene):
            return obs

    monkeypatch.setattr(perception, "detect_scene", lambda *a, **k: det())
    monkeypatch.setattr(perception, "detect_from_frames", lambda *a, **k: det())
    monkeypatch.setattr(perception, "to_layout", lambda d: layout)
    monkeypatch.setattr(perception, "overlay", lambda frame, *a, **k: frame)
    monkeypatch.setattr(perception, "layout_to_objects_yaml", lambda *a, **k: None)

    import robotics.envs.so101.policy_runner as pr
    import robotics.envs.so101.watch as watch_mod

    orig = pr.run_real_episode

    def short_episode(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["max_seconds"] = 0.3
        kwargs["send"] = False
        return orig(*args, **kwargs)

    monkeypatch.setattr(
        watch_mod,
        "after_layout_at_home",
        lambda *a, **k: _layout(cube_xy=(0.15, 0.2), x_xy=layout.x_xy, cylinder_present=False),
    )
    monkeypatch.setattr(watch_mod, "collect_frames", lambda *a, **k: [img])

    episode_done = threading.Event()

    def finish_episode(*args, **kwargs):
        out = short_episode(*args, **kwargs)
        episode_done.set()
        return out

    monkeypatch.setattr(pr, "run_real_episode", finish_episode)
    monkeypatch.setattr(watch_mod, "run_real_episode", finish_episode)

    logger = TrialLogger(root=tmp_path, date="2099-06-01")
    stop = threading.Event()
    threading.Timer(8.0, stop.set).start()
    watch_real(
        LagArm(),
        twin,
        cam,
        FakeStream(),
        QuickPolicy(),
        cfg,
        hz=200,
        speed_limit_deg_s=200,
        range_margin_deg=0,
        max_seconds=6,
        home_tol_deg=20,
        static_s=0.1,
        stop_event=stop,
        show=False,
        send=True,
        dry_run=False,
        max_runs=1,
        trial_logger=logger,
        layout_name="L_test",
        trial_index=3,
        policy_path="policy.pt",
        input_fn=lambda *_: "",
        print_fn=lambda *_a, **_k: None,
        run_root=tmp_path / "runs",
    )
    assert episode_done.wait(timeout=6.0)
    rows = logger.load()
    assert len(rows) == 1
    row = rows[0]
    assert row["layout_name"] == "L_test"
    assert row["trial"] == 3
    assert row["mode"] == "watch"
    assert row["policy"] == "policy.pt"
    assert "detected_layout" in row
    assert "auto" in row
    assert row["source"] == "auto"
    assert row["overlay_path"] and row["run_dir"]


def test_summarize_cam_vs_touch():
    def rec(cube_cam, cube_touch, present=True):
        det = {"present": present, "xy": cube_cam}
        touch = {"xy": cube_touch, "joints": {}}
        return {
            "detections": {"cube": det, "cylinder": {"present": False, "xy": [0, 0]}},
            "touches": {"cube": touch, "cylinder": None, "x": None},
        }

    records = [
        rec([0.18, 0.0], [0.17, 0.0]),
        rec([0.27, 0.0], [0.27, 0.02]),
        rec([0.0, 0.0], [0.32, 0.0], present=False),
    ]
    summary = summarize_cam_vs_touch(records)
    cube = summary["per_kind"]["cube"]
    assert cube["count"] == 2
    assert cube["mean_cm"] == pytest.approx(1.5)
    assert cube["max_cm"] == pytest.approx(2.0)
    assert cube["bias_cm"] == pytest.approx((0.5, -1.0))
    assert summary["by_distance"][(15, 20)]["count"] == 1
    assert summary["by_distance"][(25, 30)]["mean_cm"] == pytest.approx(2.0)
    assert summary["by_distance"][(30, 35)]["count"] == 0
    assert summary["misses"] == [(2, "cube")]
