import threading
import time
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.policy_runner import home_real_deg, run_real_episode
from robotics.envs.so101.rollout import run_episode
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import scene_vector
from robotics.envs.so101.task_scene import HOME_CTRL, TaskLayout
from robotics.envs.so101.watch import SceneTracker, watch_real

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"
CALIB = Path(__file__).resolve().parents[3] / "outputs/calib/top_intrinsics.yaml"


def _det(cube=True, cyl=False, x=True, cube_xy=(0.22, 0.08), x_xy=(0.22, -0.08)):
    empty = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
    return {
        "cube": (
            {"present": True, "xy": cube_xy, "yaw": 0.0, "score": 1.0} if cube else dict(empty)
        ),
        "cylinder": dict(empty)
        if not cyl
        else {"present": True, "xy": (0.3, 0.0), "yaw": 0.0, "score": 1.0},
        "x": ({"present": True, "xy": x_xy, "yaw": 0.0, "score": 1.0} if x else dict(empty)),
    }


def test_scene_tracker_stable():
    tr = SceneTracker(static_s=0.2, pos_tol_m=0.006)
    d = _det()
    t0 = 100.0
    for i in range(30):
        tr.update(t0 + i * 0.01, d)
    layout = tr.stable_layout(t0 + 0.29)
    assert layout is not None
    assert layout.cube_present and layout.x_xy == (0.22, -0.08)


def test_scene_tracker_latches_with_sparse_samples():
    tr = SceneTracker(static_s=2.0)
    d = _det()
    t0 = 10.0
    tr.update(t0, d)
    assert tr.stable_layout(t0) is None
    tr.update(t0 + 1.2, d)
    assert tr.stable_layout(t0 + 1.2) is None
    tr.update(t0 + 2.4, d)
    layout = tr.stable_layout(t0 + 2.4)
    assert layout is not None
    assert layout.cube_present and layout.x_xy == (0.22, -0.08)


def test_scene_tracker_rejects_moved_cube():
    tr = SceneTracker(static_s=0.2, pos_tol_m=0.006)
    t0 = 50.0
    for i in range(15):
        tr.update(t0 + i * 0.01, _det(cube_xy=(0.22, 0.08)))
    tr.update(t0 + 0.15, _det(cube_xy=(0.24, 0.08)))
    for i in range(16, 30):
        tr.update(t0 + i * 0.01, _det(cube_xy=(0.24, 0.08)))
    assert tr.stable_layout(t0 + 0.29) is None


def test_scene_tracker_requires_x():
    tr = SceneTracker(static_s=0.2, pos_tol_m=0.006)
    t0 = 0.0
    for i in range(30):
        tr.update(t0 + i * 0.01, _det(x=False))
    assert tr.stable_layout(t0 + 0.29) is None


def test_scene_tracker_latch_is_new():
    tr = SceneTracker()
    layout = TaskLayout(cube_xy=(0.2, 0.1), x_xy=(0.2, -0.1))
    assert tr.is_new(layout)
    tr.latch(layout)
    assert not tr.is_new(layout)
    moved = TaskLayout(cube_xy=(0.25, 0.1), x_xy=(0.2, -0.1))
    assert tr.is_new(moved)
    tr.reset_latch()
    assert tr.is_new(layout)


class LagArm:
    def __init__(self, twin, blend=0.35):
        home_named = twin.to_real_deg(dict(zip(JOINTS, HOME_CTRL, strict=True)))
        self.pose = {j: float(home_named[j]) for j in JOINTS}
        self.blend = blend
        self.goals = []

    def read_positions_deg(self):
        return dict(self.pose)

    def calibrated_ranges_deg(self):
        return {j: (-180.0, 180.0) for j in JOINTS}

    def set_goal_deg(self, command):
        self.goals.append(dict(command))
        for j in JOINTS:
            self.pose[j] += (float(command[j]) - self.pose[j]) * self.blend


class AwayHomePolicy:
    def __init__(self, twin, bump_deg=25.0):
        self.home = home_real_deg(twin)
        self.bump = bump_deg
        self.t = 0

    def reset(self):
        self.t = 0

    def act(self, joints_deg, scene):
        self.t += 1
        out = np.asarray(joints_deg, dtype=np.float32)
        if self.t < 120:
            out = out + np.array([self.bump, 0, 0, 0, 0, 0], dtype=np.float32)
        else:
            out = self.home.astype(np.float32)
        return out


class UnsafePolicy:
    def reset(self):
        pass

    def act(self, joints_deg, scene):
        out = np.asarray(joints_deg, dtype=np.float32)
        return out + 80.0


class SafeTwinWrapper:
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def is_pose_safe(self, joints_deg):
        return True

    def safety_margins(self, joints_deg):
        return {k: 1.0 for k in joints_deg}


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="missing model")
def test_run_real_episode_returned_home():
    from robotics.envs.so101.twin import So101Twin

    inner = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    twin = SafeTwinWrapper(inner)
    arm = LagArm(inner)
    policy = AwayHomePolicy(inner)
    stop = threading.Event()
    outcome = run_real_episode(
        arm,
        twin,
        policy,
        TaskLayout(),
        hz=200,
        speed_limit_deg_s=200,
        range_margin_deg=0,
        max_seconds=12,
        stop_event=stop,
        send=True,
    )
    assert outcome["status"] == "returned_home"


class UnsafeTwinWrapper(SafeTwinWrapper):
    def is_pose_safe(self, joints_deg):
        return False

    def safety_margins(self, joints_deg):
        return {k: -1.0 for k in joints_deg}


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="missing model")
def test_run_real_episode_unsafe_holds():
    from robotics.envs.so101.twin import So101Twin

    inner = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    twin = UnsafeTwinWrapper(inner)
    arm = LagArm(inner)
    policy = UnsafePolicy()
    stop = threading.Event()
    outcome = run_real_episode(
        arm,
        twin,
        policy,
        TaskLayout(),
        hz=50,
        speed_limit_deg_s=200,
        range_margin_deg=0,
        max_seconds=2,
        stop_event=stop,
        send=True,
        print_fn=lambda *_a, **_k: None,
    )
    assert outcome["status"] == "unsafe"
    assert arm.goals[-1] == arm.read_positions_deg()


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="missing model")
def test_run_real_episode_stop_event():
    from robotics.envs.so101.twin import So101Twin

    twin = So101Twin(MODEL_PATH, None, 0.0, 0.02)
    arm = LagArm(twin)
    policy = AwayHomePolicy(twin, bump_deg=2.0)
    stop = threading.Event()
    stop.set()
    outcome = run_real_episode(
        arm,
        twin,
        policy,
        TaskLayout(),
        hz=200,
        speed_limit_deg_s=30,
        range_margin_deg=0,
        max_seconds=5,
        stop_event=stop,
        send=False,
    )
    assert outcome["status"] == "stopped"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="missing model")
def test_rollout_scene_override():
    env = TaskEnv()
    layout = TaskLayout(cube_present=False)

    class ZeroPolicy:
        def reset(self):
            pass

        def act(self, obs, scene):
            assert scene[0] == 99.0
            return obs

    scene = scene_vector(layout)
    scene = scene.copy()
    scene[0] = 99.0
    out = run_episode(env, layout, policy=ZeroPolicy(), label=False, scene=scene, max_steps=5)
    assert out["scene"][0] == 99.0


@pytest.mark.skipif(
    not MODEL_PATH.exists() or not CALIB.exists(),
    reason="need model and top camera calibration",
)
def test_watch_real_one_episode(tmp_path):
    from robotics.envs.so101 import perception
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.twin import So101Twin

    cfg = load_config()
    inner = So101Twin(
        cfg["twin"]["model_path"],
        cfg["twin"].get("joint_map"),
        cfg["twin"]["table_z"],
    )
    twin = SafeTwinWrapper(inner)
    cam = perception.load_camera(cfg)
    layout = TaskLayout(cube_yaw=0.2, cylinder_present=False, x_xy=(0.21, -0.1))
    h, w = cam["size"][1], cam["size"][0]
    img = np.zeros((h, w, 3), np.uint8)
    fixed_det = _det(cube_xy=layout.cube_xy, x_xy=layout.x_xy)

    class FakeStream:
        def latest(self):
            return img.copy(), time.time()

        def stop(self):
            pass

    class QuickPolicy:
        def __init__(self):
            self.episodes = 0

        def reset(self):
            pass

        def act(self, obs, scene):
            return obs

    arm = LagArm(inner, blend=0.5)
    stop = threading.Event()
    policy = QuickPolicy()
    threading.Timer(6.0, stop.set).start()
    episode_done = threading.Event()
    orig_run = run_real_episode

    def wrapped_run(*args, **kwargs):
        policy.episodes += 1
        kwargs = dict(kwargs)
        kwargs["max_seconds"] = 0.4
        kwargs["send"] = False
        out = orig_run(*args, **kwargs)
        episode_done.set()
        stop.set()
        return out

    import robotics.envs.so101.policy_runner as policy_runner_mod
    import robotics.envs.so101.watch as watch_mod

    watch_mod.run_real_episode = wrapped_run
    policy_runner_mod.run_real_episode = wrapped_run
    watch_mod.perception.detect_scene = lambda *args, **kwargs: fixed_det
    watch_real(
        arm,
        twin,
        cam,
        FakeStream(),
        policy,
        cfg,
        hz=100,
        speed_limit_deg_s=200,
        range_margin_deg=0,
        max_seconds=6,
        home_tol_deg=20,
        static_s=0.1,
        stop_event=stop,
        show=False,
        send=False,
        run_root=tmp_path / "watch",
    )
    watch_mod.run_real_episode = orig_run
    policy_runner_mod.run_real_episode = orig_run
    stop.set()
    assert policy.episodes == 1
    assert episode_done.is_set()
