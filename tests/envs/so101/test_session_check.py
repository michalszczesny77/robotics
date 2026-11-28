import math

import cv2
import numpy as np
import yaml

from robotics.envs.so101 import session_check as sc
from robotics.envs.so101.calibration import invert, load_extrinsics, make_T

BOARD = make_T(np.eye(3), [0.2, 0.05, 0.005])
T_WORLD_TOP = make_T(cv2.Rodrigues(np.array([math.pi, 0.0, 0.0]))[0], [0.1, 0.1, 0.4])


def shifted(T, dx_mm=0.0, dz_mm=0.0, rot_deg=0.0):
    R, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rot_deg)]))
    return make_T(R @ T[:3, :3], T[:3, 3] + np.array([dx_mm, 0.0, dz_mm]) / 1000)


def top_views(T_world_board, T_world_top=T_WORLD_TOP, n=3):
    return [invert(T_world_top) @ T_world_board for _ in range(n)]


def good_wrist(n=6):
    return [shifted(BOARD, dx_mm=d) for d in np.linspace(-1, 1, n)]


def codes(result):
    return [a["code"] for a in result["actions"]]


def test_verdict_thresholds():
    assert sc.verdict(4.9, 0.9) == "good"
    assert sc.verdict(5.1, 0.5) == "ok"
    assert sc.verdict(1.0, 2.1) == "bad"
    assert sc.verdict(mm=10.1) == "bad"


def test_all_good():
    result = sc.evaluate(good_wrist(), top_views(BOARD), T_WORLD_TOP, 0.005)
    assert result["wrist"]["verdict"] == "good"
    assert result["table"]["verdict"] == "good"
    assert result["top"]["verdict"] == "good"
    assert result["actions"] == []


def test_top_moved_offers_resolve():
    moved = shifted(T_WORLD_TOP, dx_mm=25)
    result = sc.evaluate(good_wrist(), top_views(BOARD, moved), T_WORLD_TOP, 0.005)
    assert result["top"]["verdict"] == "bad"
    assert codes(result) == [sc.RESOLVE_TOP]


def test_top_rotation_only_detected():
    moved = shifted(T_WORLD_TOP, rot_deg=3)
    result = sc.evaluate(good_wrist(), top_views(BOARD, moved), T_WORLD_TOP, 0.005)
    assert result["top"]["deg"] > 2
    assert sc.RESOLVE_TOP in codes(result)


def test_table_off_offers_table_z():
    result = sc.evaluate(good_wrist(), top_views(BOARD), T_WORLD_TOP, 0.020)
    assert result["table"]["height_mm"] < -10
    assert codes(result) == [sc.SET_TABLE_Z]


def test_wrist_spread_bad_asks_hand_eye_only():
    wrist = [shifted(BOARD, dx_mm=d, rot_deg=d / 4) for d in (-20, -10, 0, 10, 20, 30)]
    result = sc.evaluate(wrist, top_views(BOARD), T_WORLD_TOP, 0.020)
    assert result["wrist"]["verdict"] == "bad"
    assert codes(result) == [sc.REDO_HAND_EYE]


def test_no_top_frames():
    result = sc.evaluate(good_wrist(), [], T_WORLD_TOP, 0.005)
    assert "top" not in result
    assert "not checked" in sc.format_result(result)


def test_solve_top_pose_recovers_truth():
    T, spread = sc.solve_top_pose(BOARD, top_views(BOARD))
    assert np.allclose(T, T_WORLD_TOP, atol=1e-9)
    assert spread["origin_std_mm"] < 1e-6


def test_save_top_extrinsics_backs_up_old_file(tmp_path):
    path = tmp_path / "top_extrinsics.yaml"
    path.write_text(yaml.safe_dump({"old": True}))
    spread = {"n": 3, "origin_std_mm": 0.2, "rot_std_deg": 0.01}
    backup = sc.save_top_extrinsics(path, T_WORLD_TOP, spread, "gripper")
    assert yaml.safe_load(backup.read_text()) == {"old": True}
    saved = load_extrinsics(path)
    assert saved["mount"] == "static" and saved["parent"] == "world"
    assert np.allclose(saved["T_parent_camera"], T_WORLD_TOP)


def test_save_top_extrinsics_without_existing_file(tmp_path):
    path = tmp_path / "top_extrinsics.yaml"
    spread = {"n": 1, "origin_std_mm": 0.0, "rot_std_deg": 0.0}
    assert sc.save_top_extrinsics(path, T_WORLD_TOP, spread, "gripper") is None
    assert path.exists()
