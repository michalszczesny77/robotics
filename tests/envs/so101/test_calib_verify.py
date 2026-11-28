import math

import cv2
import numpy as np

from robotics.envs.so101 import calib_verify as cv
from robotics.envs.so101.calibration import BoardSpec, invert, make_T

SPEC = BoardSpec(cols=7, rows=5, square_mm=30)
CORNERS = cv.outer_corners_board(SPEC)
TABLE_Z = 0.02
BOARD_FLAT = make_T(np.eye(3), [0.2, 0.05, TABLE_Z])


def rot_z(deg):
    R, _ = cv2.Rodrigues(np.array([0.0, 0.0, math.radians(deg)]))
    return R


def tips_at_corners(T_world_board, offset=(0.0, 0.0, 0.0)):
    return cv.corners_in_world(T_world_board, CORNERS) + np.asarray(offset)


def test_outer_corners_charuco_and_chessboard():
    assert np.allclose(CORNERS[0], 0)
    assert np.allclose(CORNERS[2], [0.21, 0.15, 0])
    chess = cv.outer_corners_board(BoardSpec(pattern="chessboard", cols=7, rows=5, square_mm=30))
    assert np.allclose(chess[0], [-0.03, -0.03, 0])
    assert np.allclose(chess[2], [0.18, 0.12, 0])


def test_board_pose_chains():
    rng = np.random.default_rng(0)
    T_world_gripper = make_T(rot_z(30), rng.normal(size=3))
    T_gripper_camera = make_T(rot_z(-10), rng.normal(size=3))
    T_world_board = BOARD_FLAT
    T_camera_board = invert(T_world_gripper @ T_gripper_camera) @ T_world_board
    got = cv.board_pose_from_wrist(T_world_gripper, T_gripper_camera, T_camera_board)
    assert np.allclose(got, T_world_board)
    T_world_top = make_T(rot_z(90), [1.0, 0.0, 0.5])
    got = cv.board_pose_from_top(T_world_top, invert(T_world_top) @ T_world_board)
    assert np.allclose(got, T_world_board)


def test_perfect_data_gives_zero_errors():
    poses = [BOARD_FLAT.copy() for _ in range(5)]
    summary = cv.summarize(poses, poses, TABLE_Z, list(tips_at_corners(BOARD_FLAT)), CORNERS)
    for name in ("wrist", "top"):
        assert summary[name]["spread"]["origin_max_mm"] < 1e-6
        assert summary[name]["spread"]["rot_max_deg"] < 1e-6
        assert abs(summary[name]["plane"]["height_mm"]) < 1e-6
        for touch in summary[name]["touches"]:
            assert touch["dist_mm"] < 1e-6
            assert touch["verdict"] == "good"
    assert summary["top_vs_wrist"]["mm"] < 1e-6
    assert summary["top_vs_wrist"]["verdict"] == "good"


def test_known_offsets():
    shifted = make_T(np.eye(3), BOARD_FLAT[:3, 3] + [0.0, 0.0, 0.006])
    tilted = make_T(rot_z(3), BOARD_FLAT[:3, 3] + [0.004, 0.003, 0.0])
    summary = cv.summarize([shifted] * 3, [tilted] * 3, TABLE_Z, [], CORNERS)
    assert math.isclose(summary["wrist"]["plane"]["height_mm"], 6.0, abs_tol=1e-6)
    assert summary["wrist"]["plane"]["verdict"] == "ok"
    assert math.isclose(summary["top_vs_wrist"]["deg"], 3.0, abs_tol=1e-6)
    assert summary["top_vs_wrist"]["mm"] > 5.0
    assert summary["top_vs_wrist"]["verdict"] == "ok"
    assert "touches" not in summary["wrist"]


def test_touch_errors_split_xy_and_z():
    tip = tips_at_corners(BOARD_FLAT)[2] + [0.003, 0.004, -0.002]
    (err,) = cv.touch_errors([tip], BOARD_FLAT, CORNERS)
    assert err["corner"] == 2
    assert math.isclose(err["dxy_mm"], 5.0, abs_tol=1e-6)
    assert math.isclose(err["dz_mm"], -2.0, abs_tol=1e-6)
    assert math.isclose(err["dist_mm"], math.sqrt(29), abs_tol=1e-6)
    assert err["verdict"] == "ok"


def test_spread_detects_noisy_views():
    rng = np.random.default_rng(1)
    poses = [
        make_T(rot_z(rng.normal(scale=3.0)), BOARD_FLAT[:3, 3] + rng.normal(scale=0.006, size=3))
        for _ in range(10)
    ]
    spread = cv.pose_spread(poses)
    assert 2 < spread["origin_std_mm"] < 20
    assert spread["rot_std_deg"] > 1


def test_verdict_thresholds():
    assert cv.verdict(4.9, 1.9) == "good"
    assert cv.verdict(4.9, 2.1) == "ok"
    assert cv.verdict(9.9, 3.9) == "ok"
    assert cv.verdict(10.1, 0.0) == "bad"
    assert cv.verdict(mm=2.0) == "good"
    assert cv.verdict(deg=5.0) == "bad"


def test_format_summary_runs():
    poses = [BOARD_FLAT.copy() for _ in range(3)]
    summary = cv.summarize(poses, poses, TABLE_Z, list(tips_at_corners(BOARD_FLAT)), CORNERS)
    text = cv.format_summary(summary)
    assert "top vs wrist" in text and "touch 4" in text
