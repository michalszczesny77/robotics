from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

from robotics.envs.so101.config import deep_merge
from robotics.envs.so101.kinematics_fit import (
    FIT_JOINTS,
    TipKinematics,
    current_offsets,
    fit_kinematics,
    group_touches,
)
from robotics.envs.so101.twin import TIP_SITE, So101Twin, tip_position

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)

JOINT_MAP = {
    "shoulder_pan": {"sign": 1, "offset_deg": -5.0},
    "shoulder_lift": {"sign": 1, "offset_deg": -4.6},
    "elbow_flex": {"sign": 1, "offset_deg": -6.4},
    "wrist_flex": {"sign": 1, "offset_deg": -2.4},
    "wrist_roll": {"sign": 1, "offset_deg": 2.8},
    "gripper": {"sign": 1, "scale": 0.846, "offset_deg": 45},
}
TIP = np.array([-0.0256, -0.0015, 0.0015])
TABLE_Z = 0.0091
POINTS = np.array([[0.24, 0.08, TABLE_Z], [0.20, -0.06, TABLE_Z], [0.30, 0.01, TABLE_Z]])
TRUE_DELTA = {"shoulder_lift": 1.0, "elbow_flex": 2.0, "wrist_flex": -1.5, "wrist_roll": 14.0}
ROLLS = (-90.0, 0.0, 90.0)
FAMILIES = ((-9.0, 62.0, 19.0), (29.0, 2.0, 76.0))  # lift, elbow, flex: elbow low / high


@pytest.fixture(scope="module")
def twin():
    return So101Twin(MODEL_PATH, JOINT_MAP)


@pytest.fixture(scope="module")
def kin(twin):
    return TipKinematics(twin, JOINT_MAP)


def shifted_map(delta_deg):
    shifts = {j: {"offset_deg": JOINT_MAP[j]["offset_deg"] + d} for j, d in delta_deg.items()}
    return deep_merge(JOINT_MAP, shifts)


def true_setup(kin):
    basis, _, _ = kin.tip_cylinder(TIP)
    tip = TIP + 3e-3 * (basis[0] + basis[2]) / np.sqrt(2)  # 3 mm, radial + axial
    return So101Twin(MODEL_PATH, shifted_map(TRUE_DELTA)), tip


def true_tip(true_twin, tip, joints):
    true_twin.set_joints_deg(joints)
    d = true_twin.data
    return d.site(TIP_SITE).xpos + d.body("gripper").xmat.reshape(3, 3) @ tip


def touch_posture(true_twin, tip, target, roll, family, rng):
    lo, hi = zip(*(true_twin.model_ranges_deg()[j] for j in FIT_JOINTS[:4]), strict=True)
    for _ in range(30):
        pan0 = -np.degrees(np.arctan2(target[1], target[0])) + rng.normal(0, 10)
        seed = np.clip([pan0, *(np.array(family) + rng.normal(0, 8, 3))], lo, hi)

        def joints(x, roll=roll):
            return {**dict(zip(FIT_JOINTS[:4], x, strict=True)), "wrist_roll": roll}

        def resid(x, seed=seed, joints=joints):
            err = (true_tip(true_twin, tip, joints(x)) - target) * 1e3
            return np.concatenate([err, 0.01 * (x - seed)])

        sol = least_squares(resid, seed, bounds=(lo, hi))
        if np.linalg.norm(resid(sol.x)[:3]) < 1.0:
            return {k: float(v) for k, v in joints(sol.x).items()}
    raise AssertionError(f"no posture for {target} roll {roll}")


def synth_touches(kin, noise_mm, seed):
    rng = np.random.default_rng(seed)
    true_twin, tip = true_setup(kin)
    touches = []
    for name, point in zip("abc", POINTS, strict=True):
        postures = [(r, f) for r in ROLLS for f in FAMILIES]
        for i, (roll, family) in enumerate(postures):
            target = point + rng.normal(0, noise_mm * 1e-3 / np.sqrt(3), 3)  # 3D RMS
            joints = touch_posture(true_twin, tip, target, roll, family, rng)
            touches.append({"label": f"{name}{i + 1}", "joints_deg": joints})
    return touches, tip


def test_tip_kinematics_matches_tip_position(twin, kin):
    joints = {"shoulder_pan": -16, "shoulder_lift": 29, "elbow_flex": 2, "wrist_flex": 76}
    joints["wrist_roll"] = -94
    qbase = kin.base_qpos([joints])
    fast = kin.tips(qbase, np.zeros(len(FIT_JOINTS)), TIP)[0]
    assert np.allclose(fast, tip_position(twin, joints, TIP), atol=6e-5)
    delta = np.array([0.0, 1.0, -2.0, 3.0, 14.0])
    moved = So101Twin(MODEL_PATH, shifted_map(dict(zip(FIT_JOINTS, delta, strict=True))))
    fast = kin.tips(qbase, delta, TIP)[0]
    assert np.allclose(fast, tip_position(moved, joints, TIP), atol=6e-5)


def test_roll_offset_equals_tip_rotation_about_roll_axis(kin):
    # Why the fit needs a gauge: touches cannot separate a roll offset from the tip azimuth.
    joints = {"shoulder_pan": 10, "shoulder_lift": -9, "elbow_flex": 62, "wrist_flex": 19}
    joints["wrist_roll"] = 37
    qbase = kin.base_qpos([joints])
    a = np.radians(14.0)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rotated_tip = rot @ (kin.site_local + TIP) - kin.site_local
    by_roll = kin.tips(qbase, np.array([0, 0, 0, 0, 14.0]), TIP)[0]
    by_tip = kin.tips(qbase, np.zeros(5), rotated_tip)[0]
    assert np.allclose(by_roll, by_tip, atol=1e-9)


def test_group_touches_by_leading_letters():
    touches = [{"label": "a1", "joints_deg": {}}, {"label": "b12", "joints_deg": {}}]
    touches.append({"label": "a2", "joints_deg": {}})
    touches.append({"label": "x1"})
    groups, skipped = group_touches(touches)
    assert {g: len(t) for g, t in groups.items()} == {"a": 2, "b": 1}
    assert skipped == ["x1"]


@pytest.mark.parametrize("noise_mm, tol", [(0.0, 0.1), (1.0, 1.0)])
def test_fit_recovers_perturbed_offsets_and_tip(kin, noise_mm, tol):
    # Noise free checks the estimator is unbiased (gauge, priors); 1 mm checks robustness.
    touches, tip_true = synth_touches(kin, noise_mm=noise_mm, seed=0)
    groups, _ = group_touches(touches)
    result = fit_kinematics(kin, groups, current_offsets(JOINT_MAP), TIP, TABLE_Z)
    assert result.success
    for j in FIT_JOINTS:
        expected = JOINT_MAP[j]["offset_deg"] + TRUE_DELTA.get(j, 0.0)
        assert result.offsets_deg[j] == pytest.approx(expected, abs=tol), j
    assert np.abs(result.tip_offset_m - tip_true).max() < tol * 1e-3
    for g, point in zip("abc", POINTS, strict=True):
        assert np.linalg.norm(result.points[g] - point) < tol * 1e-3
