import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from robotics.envs.so101.expert import Expert
from robotics.envs.so101.expert_policy import ExpertPolicy
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import scene_vector
from robotics.envs.so101.task_scene import TaskLayout
from robotics.envs.so101.wrist_refine import combine_views, cube_blob

X_XY = (0.24, 0.12)
MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml"
needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)


def _view(xy, yaw_deg, score=0.85, clipped=False):
    return {"xy": xy, "yaw": math.radians(yaw_deg), "score": score, "clipped": clipped}


def test_combine_views_median_and_circular_yaw():
    prior = (0.250, 0.150)
    views = [
        _view((0.262, 0.158), 88.0),
        _view((0.264, 0.160), 1.0),
        _view((0.263, 0.159), 89.5),
    ]
    est = combine_views(views, prior, math.radians(80.0))
    assert est is not None and est["views"] == 3
    assert math.dist(est["xy"], (0.263, 0.159)) < 1e-6
    assert abs(math.degrees(est["dyaw"]) - 9.5) < 1.0
    assert 0.012 < est["dxy"] < 0.020


def test_combine_views_rejects_clipped_low_score_and_far_views():
    prior = (0.250, 0.150)
    views = [
        _view((0.262, 0.158), 10.0, clipped=True),
        _view((0.262, 0.158), 10.0, score=0.4),
        _view((0.300, -0.040), 10.0),
        _view((0.262, 0.158), 10.0),
    ]
    assert combine_views(views, prior, 0.0) is None
    assert combine_views([*views, None], prior, 0.0) is None
    assert combine_views([*views, _view((0.263, 0.157), 12.0)], prior, 0.0)["views"] == 2


def test_cube_blob_prefers_blob_near_prior():
    bgr = np.full((240, 320, 3), 200, np.uint8)
    cv2.rectangle(bgr, (40, 60), (110, 130), (30, 30, 200), -1)
    cv2.rectangle(bgr, (200, 60), (290, 150), (30, 30, 200), -1)
    ignore = np.zeros(bgr.shape[:2], bool)
    right = cube_blob(bgr, ignore, prior_px=np.array([245.0, 105.0]))
    left = cube_blob(bgr, ignore, prior_px=np.array([75.0, 95.0]))
    assert right is not None and left is not None
    assert np.nonzero(right)[1].min() >= 190
    assert np.nonzero(left)[1].max() <= 120
    assert cube_blob(bgr, ignore, prior_px=np.array([160.0, 300.0])) is None


def _run_with_wrist(true_layout, perceived_layout, refiner, steps=700):
    env = TaskEnv()
    env.reset(true_layout)
    policy = ExpertPolicy(wrist_refiner=refiner, print_fn=lambda *_: None)
    policy.reset()
    scene = scene_vector(perceived_layout)
    for _ in range(steps):
        env.step(env.real_to_model(policy.act(env.joints_deg(), scene)))
    return env, policy


@needs_model
def test_wrist_refine_corrects_misperceived_cube_and_grasps():
    true = TaskLayout(cube_xy=(0.255, 0.150), cube_yaw=0.5, x_xy=X_XY, cylinder_present=False)
    seen = TaskLayout(cube_xy=(0.240, 0.140), cube_yaw=0.62, x_xy=X_XY, cylinder_present=False)
    calls = []

    def refiner(joints, prior_xy, prior_yaw):
        calls.append(np.asarray(prior_xy).copy())
        return {"xy": true.cube_xy, "yaw": true.cube_yaw, "views": 3, "score": 0.9}

    env, policy = _run_with_wrist(true, seen, refiner)
    assert len(calls) == 2
    assert np.allclose(calls[1], true.cube_xy)
    assert policy.expert.refine_log[0]["dxy_m"] > 0.015
    assert policy.expert.refine_log[1]["dxy_m"] < 0.003
    assert env.outcome()["success"]


@needs_model
def test_wrist_refine_falls_back_to_top_camera_when_cube_not_seen():
    layout = TaskLayout(cube_xy=(0.251, 0.005), cube_yaw=0.3, x_xy=X_XY, cylinder_present=False)
    env, policy = _run_with_wrist(layout, layout, lambda *_: None)
    assert policy.expert.refine_log == [
        {"applied": False, "reason": "wrist camera did not see the cube", "round": 0}
    ]
    assert env.outcome()["success"]


@needs_model
def test_wrist_refiner_exception_falls_back_to_top_camera():
    layout = TaskLayout(cube_xy=(0.251, 0.005), cube_yaw=0.3, x_xy=X_XY, cylinder_present=False)

    def broken(*_):
        raise RuntimeError("camera gone")

    env, policy = _run_with_wrist(layout, layout, broken)
    assert policy.expert.refine_log[0]["applied"] is False
    assert "camera gone" in policy.expert.refine_log[0]["reason"]
    assert env.outcome()["success"]


@needs_model
def test_big_shift_is_always_verified_by_another_hover():
    true = TaskLayout(cube_xy=(0.255, 0.150), cube_yaw=0.5, x_xy=X_XY, cylinder_present=False)
    seen = TaskLayout(cube_xy=(0.240, 0.140), cube_yaw=0.62, x_xy=X_XY, cylinder_present=False)
    calls = []

    def drifting(joints, prior_xy, prior_yaw):
        # every measurement still moves the cube 12 mm: the shift is never verified
        calls.append(1)
        xy = np.asarray(prior_xy) + [0.012, 0.0]
        return {"xy": tuple(xy), "yaw": prior_yaw, "views": 3, "score": 0.9}

    _, policy = _run_with_wrist(true, seen, drifting)
    assert len(calls) == 3
    assert policy.expert.status == "refused_unverified_shift"


@needs_model
def test_sim_expert_skips_the_cartesian_rise_home():
    layout = TaskLayout(cube_xy=(0.22, 0.05), x_xy=X_XY, cylinder_present=False)
    env = TaskEnv()
    env.reset(layout)
    expert = Expert(env)
    for _ in range(900):
        env.step(expert.act()[:6])
        if expert.status == "done":
            break
    assert expert.status == "done"
    assert not expert._home_risen


@needs_model
def test_wrist_refine_is_off_without_refiner():
    layout = TaskLayout(cube_xy=(0.251, 0.005), cube_yaw=0.3, x_xy=X_XY, cylinder_present=False)
    env, policy = _run_with_wrist(layout, layout, None)
    assert policy.expert.refine_log == []
    assert env.outcome()["success"]


def _yaw_view(yaw):
    return {"xy": (0.25, 0.1), "yaw": yaw, "clipped": False, "score": 0.9}


def test_combine_views_rejects_large_dyaw_and_spread():
    import math

    from robotics.envs.so101.wrist_refine import combine_views

    assert combine_views([_yaw_view(0.1), _yaw_view(0.11)], (0.25, 0.1), 0.0) is not None
    assert combine_views([_yaw_view(0.5), _yaw_view(0.5)], (0.25, 0.1), 0.0) is None
    assert combine_views([_yaw_view(0.0), _yaw_view(math.radians(20))], (0.25, 0.1), 0.0) is None


def test_fresh_frames_rejects_stale_first_frame_and_uses_wall_clock():
    import time

    import numpy as np

    from robotics.envs.so101.wrist_refine import WristRefiner

    class Stream:
        def __init__(self, ts):
            self.ts = ts

        def latest(self):
            return np.zeros((4, 4, 3), np.uint8), self.ts

    refiner = WristRefiner.__new__(WristRefiner)
    refiner.frames, refiner.timeout_s, refiner.min_gap_s, refiner.max_age_s = 1, 0.3, 0.1, 0.1
    refiner.stream = Stream(time.time() - 5.0)
    assert refiner._fresh_frames() == []
    refiner.stream = Stream(time.time() + 1.0)
    assert len(refiner._fresh_frames()) == 1
