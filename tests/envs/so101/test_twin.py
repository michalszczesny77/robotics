import math
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
import rerun as rr

from robotics.envs.so101.twin import JOINTS, So101Twin

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)

HOME = {name: 0.0 for name in JOINTS}


@pytest.fixture(scope="module")
def twin():
    return So101Twin(MODEL_PATH, None)


def body_pos(twin, name):
    return twin.data.xpos[mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()


def qpos(twin, joint):
    jid = mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
    return float(twin.data.qpos[twin.model.jnt_qposadr[jid]])


def test_model_loads_with_all_joints(twin):
    for name in JOINTS:
        assert mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
    lo, hi = twin.model_ranges_deg()["elbow_flex"]
    assert lo < 0 < hi


def test_fk_changes_when_joint_changes(twin):
    twin.set_joints_deg(HOME)
    before = body_pos(twin, "gripper")
    twin.set_joints_deg({**HOME, "elbow_flex": 30.0})
    after = body_pos(twin, "gripper")
    assert np.linalg.norm(after - before) > 0.01
    twin.set_joints_deg(HOME)
    assert np.allclose(body_pos(twin, "gripper"), before)


def test_joint_map_sign_and_offset():
    mapped = So101Twin(MODEL_PATH, {"elbow_flex": {"sign": -1, "offset_deg": 10}})
    mapped.set_joints_deg({"elbow_flex": 20.0})
    assert qpos(mapped, "elbow_flex") == pytest.approx(math.radians(-10.0))
    assert mapped.joints_deg()["elbow_flex"] == pytest.approx(20.0)


def test_unknown_joint_in_map_rejected():
    with pytest.raises(ValueError):
        So101Twin(MODEL_PATH, {"elbow": {"sign": 1, "offset_deg": 0}})


def test_set_joints_clamps_only_far_beyond_model_range(twin):
    jid = mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex")
    hi = twin.model.jnt_range[jid][1]
    twin.set_joints_deg({"elbow_flex": 1000.0})
    assert qpos(twin, "elbow_flex") == pytest.approx(hi + math.radians(20))
    slightly_over = math.degrees(hi) + 8.0
    twin.set_joints_deg({"elbow_flex": slightly_over})
    assert qpos(twin, "elbow_flex") == pytest.approx(math.radians(slightly_over))
    twin.set_joints_deg(HOME)


def test_home_pose_is_safe(twin):
    assert twin.table_clearance_m(HOME) > twin.table_margin_m
    assert twin.is_pose_safe(HOME)


def test_clearance_drops_when_arm_folds_toward_table(twin):
    home = twin.table_clearance_m(HOME)
    lifts = np.linspace(*twin.model_ranges_deg()["shoulder_lift"], 21)
    clearances = [twin.table_clearance_m({**HOME, "shoulder_lift": a}) for a in lifts]
    assert min(clearances) < home - 0.05
    folded = {**HOME, "shoulder_lift": float(lifts[int(np.argmin(clearances))])}
    assert twin.table_clearance_m(folded) < 0
    assert not twin.is_pose_safe(folded)


def test_out_of_range_pose_rejected(twin):
    assert not twin.is_pose_safe({**HOME, "shoulder_lift": 500.0})


def test_clearance_check_leaves_displayed_state_alone(twin):
    twin.set_joints_deg({**HOME, "wrist_flex": 15.0})
    qpos_before = twin.data.qpos.copy()
    xpos_before = twin.data.xpos.copy()
    twin.table_clearance_m({**HOME, "shoulder_lift": 60.0})
    assert np.array_equal(twin.data.qpos, qpos_before)
    assert np.array_equal(twin.data.xpos, xpos_before)
    twin.set_joints_deg(HOME)


def test_table_z_shifts_clearance():
    low = So101Twin(MODEL_PATH, None, table_z=0.0)
    high = So101Twin(MODEL_PATH, None, table_z=0.05)
    assert high.table_clearance_m(HOME) == pytest.approx(low.table_clearance_m(HOME) - 0.05)


def test_clearance_is_fast(twin):
    pose = {**HOME, "shoulder_lift": 20.0, "elbow_flex": -20.0}
    twin.table_clearance_m(pose)
    n = 500
    start = time.perf_counter()
    for _ in range(n):
        twin.table_clearance_m(pose)
    assert (time.perf_counter() - start) / n < 0.002


def test_rerun_logging_runs(twin, tmp_path):
    rr.init("so101_twin_test")
    rr.save(tmp_path / "twin.rrd")
    twin.log_static()
    twin.log_static("world/ghost", rgba=[0.3, 0.6, 1.0, 0.3])
    twin.set_joints_deg({**HOME, "elbow_flex": 20.0})
    twin.log_pose()
    twin.log_pose("world/ghost")
    rr.disconnect()
    assert (tmp_path / "twin.rrd").stat().st_size > 10_000


def test_safety_margins_match_is_pose_safe(twin):
    home = twin.safety_margins(HOME)
    assert set(home) == {"table", *JOINTS}
    assert home["table"] == pytest.approx(twin.table_clearance_m(HOME) - twin.table_margin_m)
    assert all(value >= 0 for value in home.values())

    lo, hi = twin.model_ranges_deg()["shoulder_lift"]
    outside = twin.safety_margins({**HOME, "shoulder_lift": hi + 10.0})
    assert outside["shoulder_lift"] == pytest.approx(-10.0, abs=1e-6)
    assert not twin.is_pose_safe({**HOME, "shoulder_lift": hi + 10.0})
    further = twin.safety_margins({**HOME, "shoulder_lift": hi + 20.0})
    assert further["shoulder_lift"] < outside["shoulder_lift"]


def test_safety_margins_follow_joint_map():
    mapped = So101Twin(MODEL_PATH, {"gripper": {"sign": 1, "offset_deg": 45}})
    lo, hi = mapped.model_ranges_deg()["gripper"]
    assert (lo + hi) / 2 == pytest.approx(0.0, abs=1e-4)
    assert mapped.safety_margins({**HOME, "gripper": 0.0})["gripper"] == pytest.approx(
        (hi - lo) / 2, abs=1e-4
    )


GRIPPER_SCALED = {"gripper": {"sign": 1, "scale": 0.846, "offset_deg": 45}}
REST_POSE = {
    "shoulder_pan": 4.2,
    "shoulder_lift": -98.7,
    "elbow_flex": 96.3,
    "wrist_flex": 35.0,
    "wrist_roll": -89.9,
    "gripper": -63.4,
}


def test_joint_map_scale_round_trip_and_range():
    mapped = So101Twin(MODEL_PATH, {"elbow_flex": {"sign": -1, "scale": 0.5, "offset_deg": 10}})
    assert mapped.to_model_rad({"elbow_flex": 40.0})["elbow_flex"] == pytest.approx(
        math.radians(-10.0)
    )
    for deg in (-60.0, 0.0, 33.3):
        model = mapped.to_model_rad({"elbow_flex": deg})
        assert mapped.to_real_deg(model)["elbow_flex"] == pytest.approx(deg)

    gripper = So101Twin(MODEL_PATH, GRIPPER_SCALED)
    lo, hi = gripper.model_ranges_deg()["gripper"]
    assert lo == pytest.approx(-65.0, abs=0.1) and hi == pytest.approx(65.0, abs=0.1)


def test_joint_map_scale_must_be_positive():
    with pytest.raises(ValueError):
        So101Twin(MODEL_PATH, {"gripper": {"scale": 0}})


def test_measured_rest_pose_is_within_all_margins():
    twin = So101Twin(MODEL_PATH, GRIPPER_SCALED)
    margins = twin.safety_margins(REST_POSE)
    assert all(value >= 0 for value in margins.values()), margins
    assert margins["gripper"] > 1.0
