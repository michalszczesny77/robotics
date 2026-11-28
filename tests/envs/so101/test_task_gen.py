import math
from pathlib import Path

import numpy as np
import pytest

from robotics.envs.so101 import datagen, evaluation
from robotics.envs.so101.bc_policy import make_chunks
from robotics.envs.so101.rollout import run_episode
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import (
    BLOCKED,
    CUBE_X_DISTANCE,
    NO_CUBE,
    NO_CYLINDER,
    OBJECT_SPACING_M,
    OFF_PATH,
    R_RANGE,
    THETA_RANGE,
    LayoutSampler,
    is_blocked,
    layout_category,
    layout_from_dict,
    layout_to_dict,
    load_eval_layouts,
    scene_vector,
    segment_distance,
    x_bin,
)
from robotics.envs.so101.task_scene import TaskLayout, load_physics

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "data/models/so101/so101.xml"
SCENE_PATH = ROOT / "data/models/so101/scene.xml"

needs_sim = pytest.mark.skipif(
    not MODEL_PATH.exists() or not SCENE_PATH.exists(),
    reason="run scripts/so101_fetch_model.py to download the model",
)

BLOCKED_LAYOUT = TaskLayout(
    cube_xy=(0.21, 0.11),
    cube_yaw=0.3,
    cylinder_xy=(0.21, 0.0),
    x_xy=(0.21, -0.11),
)
CLEAR_LAYOUT = TaskLayout(
    cube_xy=(0.26, 0.05),
    cube_yaw=1.0,
    cylinder_xy=(0.27, -0.14),
    x_xy=(0.17, -0.09),
)
NO_CUBE_LAYOUT = TaskLayout(
    cube_present=False,
    cylinder_present=True,
    x_xy=(0.22, -0.07),
)


def _radius(xy):
    return float(math.hypot(*xy))


def _theta(xy):
    return math.atan2(xy[1], xy[0])


def _check_layout_constraints(layout):
    if layout.cube_present:
        r = _radius(layout.cube_xy)
        assert R_RANGE[0] <= r <= R_RANGE[1]
        assert abs(_theta(layout.cube_xy)) <= abs(THETA_RANGE[1]) + 1e-6
    if layout.cylinder_present:
        r = _radius(layout.cylinder_xy)
        assert 0.13 <= r <= 0.30
        assert abs(_theta(layout.cylinder_xy)) <= math.radians(65) + 1e-6
    r_x = _radius(layout.x_xy)
    assert R_RANGE[0] <= r_x <= R_RANGE[1]
    assert abs(_theta(layout.x_xy)) <= abs(THETA_RANGE[1]) + 1e-6
    if layout.cube_present:
        span = float(
            np.hypot(layout.cube_xy[0] - layout.x_xy[0], layout.cube_xy[1] - layout.x_xy[1])
        )
        assert CUBE_X_DISTANCE[0] <= span <= CUBE_X_DISTANCE[1]
    if layout.cylinder_present and layout.cube_present:
        c = np.array(layout.cylinder_xy)
        assert np.linalg.norm(c - layout.cube_xy) >= OBJECT_SPACING_M - 1e-5
        assert np.linalg.norm(c - layout.x_xy) >= OBJECT_SPACING_M - 1e-5


@pytest.fixture(scope="module")
def expert_episodes():
    physics = load_physics()
    env = TaskEnv()
    specs = [
        ("blocked", BLOCKED_LAYOUT),
        ("clear", CLEAR_LAYOUT),
        ("no_cube", NO_CUBE_LAYOUT),
    ]
    out = {}
    for name, layout in specs:
        ep = run_episode(env, layout, physics)
        ep["layout"] = layout
        out[name] = ep
    return out


def test_segment_distance_and_is_blocked():
    cube = (0.0, 0.0)
    target = (0.22, 0.0)
    on_path = (0.11, 0.0)
    lateral = (0.11, 0.10)
    past = (0.30, 0.0)
    assert segment_distance(on_path, cube, target) < 1e-6
    assert is_blocked(cube, target, on_path)
    assert segment_distance(lateral, cube, target) == pytest.approx(0.10, abs=1e-5)
    assert not is_blocked(cube, target, lateral)
    assert segment_distance(past, cube, target) == pytest.approx(0.08, abs=1e-5)
    assert not is_blocked(cube, target, past)


def test_layout_sampler_per_category():
    n = 25
    for category in (NO_CUBE, BLOCKED, OFF_PATH, NO_CYLINDER):
        sampler = LayoutSampler(1000 + category)
        for _ in range(n):
            layout = sampler.sample(category)
            assert layout_category(layout) == category
            if category == NO_CUBE:
                assert not layout.cube_present
            if category == NO_CYLINDER:
                assert layout.cube_present
                assert not layout.cylinder_present
            _check_layout_constraints(layout)


def test_layout_sampler_determinism_and_seed_variation():
    a = [layout_to_dict(LayoutSampler(7).sample(BLOCKED)) for _ in range(5)]
    b = [layout_to_dict(LayoutSampler(7).sample(BLOCKED)) for _ in range(5)]
    assert a == b
    c = layout_to_dict(LayoutSampler(8).sample(BLOCKED))
    assert c != a[0]


def test_layout_sampler_mixed_categories():
    seen = set()
    sampler = LayoutSampler(42)
    for _ in range(200):
        layout = sampler.sample()
        seen.add(layout_category(layout))
    assert seen == {NO_CUBE, BLOCKED, OFF_PATH, NO_CYLINDER}


def test_scene_vector():
    full = TaskLayout()
    vec = scene_vector(full)
    assert vec.shape == (9,)
    assert vec[0] == 1.0
    assert vec[4] == 1.0
    assert np.allclose(vec[1:3], full.cube_xy)
    assert np.allclose(vec[5:7], full.cylinder_xy)

    no_cyl = TaskLayout(cylinder_present=False)
    vec_nc = scene_vector(no_cyl)
    assert vec_nc[4] == 0.0
    assert np.allclose(vec_nc[5:7], 0.0)
    assert np.allclose(vec_nc[7:9], no_cyl.x_xy)

    no_cube = TaskLayout(cube_present=False)
    vec_nb = scene_vector(no_cube)
    assert vec_nb[0] == 0.0
    assert np.allclose(vec_nb[1:4], 0.0)


def test_layout_dict_round_trip():
    layout = TaskLayout(cube_yaw=0.42, cube_xy=(0.19, 0.08))
    restored = layout_from_dict(layout_to_dict(layout))
    assert restored.cube_yaw == pytest.approx(layout.cube_yaw)
    assert restored.cube_xy == layout.cube_xy
    assert restored.x_xy == layout.x_xy


def test_load_eval_layouts():
    items = load_eval_layouts()
    assert len(items) == 5
    cats = {layout_category(layout) for _, layout in items}
    assert BLOCKED in cats
    assert OFF_PATH in cats
    x_bins = {x_bin(layout) for _, layout in items}
    assert len(x_bins) >= 2
    blocked, clear = BLOCKED_LAYOUT, CLEAR_LAYOUT
    assert layout_category(blocked) == BLOCKED
    assert layout_category(clear) == OFF_PATH


@needs_sim
def test_expert_rollout_blocked_clear_no_cube(expert_episodes):
    blocked = expert_episodes["blocked"]
    clear = expert_episodes["clear"]
    idle = expert_episodes["no_cube"]
    assert blocked["info"]["success"]
    assert not blocked["info"]["cylinder_contact"]
    assert blocked["info"]["high_path"] is True
    assert blocked["labels"].shape == blocked["joints"].shape == (len(blocked["joints"]), 6)

    assert clear["info"]["success"]
    assert clear["info"]["high_path"] is False
    assert layout_category(CLEAR_LAYOUT) == OFF_PATH
    # The clear path now also travels at the safe transit height, so both carry about as high.
    assert blocked["info"]["max_carry_height_m"] > clear["info"]["max_carry_height_m"] - 0.003

    assert idle["info"]["success"]
    assert idle["info"]["max_motion_deg"] < 2.0


@needs_sim
def test_datagen_pack_shapes(expert_episodes):
    packed = datagen.pack(list(expert_episodes.values()), only_success=False)
    e = len(expert_episodes)
    assert packed["scene"].shape == (e, 9)
    assert packed["category"].shape == (e,)
    assert packed["colors"].shape == (e, 6)
    assert packed["ep_start"].shape == (e + 1,)
    assert packed["ep_start"][-1] == len(packed["joints"])
    assert packed["actions"].shape == packed["joints"].shape
    chunks = make_chunks(packed["joints"], packed["actions"], packed["ep_start"], chunk=4)
    assert chunks.shape[0] == len(packed["joints"])


def test_evaluation_summarize():
    records = [
        {
            "success": True,
            "reason": "ok",
            "category": BLOCKED,
            "x_bin": "mid",
            "name": "L1_blocked_mid",
            "max_carry_height_m": 0.11,
            "completion_s": 12.0,
            "max_motion_deg": 40.0,
        },
        {
            "success": False,
            "reason": "cylinder_hit",
            "category": BLOCKED,
            "x_bin": "far",
            "name": "L2_blocked_far",
            "max_carry_height_m": 0.05,
            "completion_s": float("nan"),
            "max_motion_deg": 50.0,
        },
        {
            "success": True,
            "reason": "ok",
            "category": OFF_PATH,
            "x_bin": "near",
            "name": "L3_clear_near",
            "max_carry_height_m": 0.04,
            "completion_s": 10.0,
            "max_motion_deg": 35.0,
        },
        {
            "success": True,
            "reason": "ok",
            "category": NO_CYLINDER,
            "x_bin": "mid",
            "name": "L4_no_cylinder",
            "max_carry_height_m": 0.03,
            "completion_s": 9.0,
            "max_motion_deg": 30.0,
        },
        {
            "success": False,
            "reason": "drop",
            "category": OFF_PATH,
            "x_bin": "far",
            "name": "L5_decoy_far",
            "max_carry_height_m": 0.02,
            "completion_s": float("nan"),
            "max_motion_deg": 45.0,
        },
    ]
    summary = evaluation.summarize(records)
    assert summary["n"] == 5
    assert summary["success"] == pytest.approx(0.6)
    assert summary["by_category"]["blocked"]["success"] == pytest.approx(0.5)
    assert summary["by_category"]["blocked"]["n"] == 2
    assert summary["by_category"]["off_path"]["success"] == pytest.approx(0.5)
    assert summary["by_category"]["no_cylinder"]["success"] == pytest.approx(1.0)
    assert summary["failures"]["cylinder_hit"] == 1
    assert summary["failures"]["drop"] == 1
    assert "L1_blocked_mid" in summary["by_layout"]
