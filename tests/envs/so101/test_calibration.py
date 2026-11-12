import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import rerun as rr

from robotics.envs.so101 import calibration as cal
from robotics.envs.so101.twin import So101Twin

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/scene.xml"
needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)

K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
DIST = np.array([0.05, -0.1, 0.001, -0.001, 0.0])
IMAGE_SIZE = (640, 480)


def random_rotation(rng, max_deg=180.0):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R, _ = cv2.Rodrigues(axis * math.radians(rng.uniform(0, max_deg)))
    return R


def random_pose(rng, max_deg=180.0, scale=0.3):
    return cal.make_T(random_rotation(rng, max_deg), rng.normal(size=3) * scale)


def perturb(T, rng, rot_deg, trans_m):
    return T @ cal.make_T(random_rotation(rng, rot_deg), rng.normal(size=3) * trans_m)


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    # OpenCV camera at eye looking at target: returns T_world_camera.
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return cal.make_T(np.column_stack([x, y, z]), eye)


@pytest.fixture(scope="module")
def twin():
    return So101Twin(MODEL_PATH, None)


def random_joints(twin, rng, fraction=0.6):
    joints = {}
    for name, (lo, hi) in twin.model_ranges_deg().items():
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * fraction
        joints[name] = rng.uniform(mid - half, mid + half)
    return joints


def test_pose_helpers_roundtrip():
    rng = np.random.default_rng(0)
    T = random_pose(rng)
    assert np.allclose(cal.invert(T) @ T, np.eye(4))
    rvec, tvec = cal.T_to_rvec_tvec(T)
    assert np.allclose(cal.rvec_tvec_to_T(rvec, tvec), T)
    R = random_rotation(rng) + rng.normal(size=(3, 3)) * 0.01
    P = cal.project_to_so3(R)
    assert np.allclose(P @ P.T, np.eye(3)) and np.isclose(np.linalg.det(P), 1.0)
    trans_mm, rot_deg = cal.pose_error(T, T @ cal.make_T(np.eye(3), [0.003, 0, 0]))
    assert math.isclose(trans_mm, 3.0, rel_tol=1e-6) and rot_deg < 1e-6


@pytest.mark.parametrize("noise", [False, True])
def test_solve_ax_yb_recovers_x_and_y(noise):
    rng = np.random.default_rng(1)
    X, Y = random_pose(rng), random_pose(rng)
    A = [random_pose(rng) for _ in range(15)]
    B = [cal.invert(X) @ cal.invert(a) @ Y for a in A]
    if noise:
        B = [perturb(b, rng, 0.2, 0.001) for b in B]
    X_est, Y_est = cal.solve_ax_yb(A, B)
    tol_mm, tol_deg = (3.0, 0.3) if noise else (1e-6, 1e-6)
    for est, true in ((X_est, X), (Y_est, Y)):
        trans_mm, rot_deg = cal.pose_error(true, est)
        assert trans_mm < tol_mm and rot_deg < tol_deg


def test_solve_ax_yb_needs_three_pairs():
    with pytest.raises(ValueError):
        cal.solve_ax_yb([np.eye(4)] * 2, [np.eye(4)] * 2)


@needs_model
def test_eye_to_hand_recovers_static_camera_from_fk(twin):
    rng = np.random.default_rng(2)
    T_world_camera = look_at(np.array([0.35, 0.3, 0.6]), [0.15, 0.0, 0.1])
    T_gripper_board = cal.make_T(random_rotation(rng, 30), [0.02, -0.01, -0.06])
    T_world_gripper, T_camera_board = [], []
    for _ in range(14):
        T_wg = cal.gripper_pose(twin, random_joints(twin, rng))
        T_cb = cal.invert(T_world_camera) @ T_wg @ T_gripper_board
        T_world_gripper.append(T_wg)
        T_camera_board.append(perturb(T_cb, rng, 0.2, 0.001))
    assert cal.rotation_diversity(T_world_gripper) > 0.1
    X, Y, stats = cal.solve_extrinsics(cal.STATIC, T_world_gripper, T_camera_board)
    trans_mm, rot_deg = cal.pose_error(T_world_camera, X)
    assert trans_mm < 5.0 and rot_deg < 0.5
    trans_mm, rot_deg = cal.pose_error(T_gripper_board, Y)
    assert trans_mm < 5.0 and rot_deg < 0.5
    assert stats["trans_mm_mean"] < 5.0 and len(stats["per_sample_mm"]) == 14


@needs_model
def test_eye_in_hand_recovers_wrist_camera_through_pnp(twin):
    rng = np.random.default_rng(3)
    spec = cal.BoardSpec()
    obj = cal.board_object_points(spec).astype(float)
    T_gripper_camera = cal.model_camera_pose(twin, "wrist_cam")
    T_world_board = cal.make_T(np.eye(3), [0.1, -0.08, 0.0])
    T_world_gripper, T_camera_board = [], []
    for _ in range(40000):
        T_wg = cal.gripper_pose(twin, random_joints(twin, rng, fraction=0.9))
        T_cb = cal.invert(T_wg @ T_gripper_camera) @ T_world_board
        in_cam = obj @ T_cb[:3, :3].T + T_cb[:3, 3]
        if in_cam[:, 2].min() < 0.08 or (T_cb[:3, :3] @ [0, 0, 1])[2] > -0.3:
            continue
        ideal, _ = cv2.projectPoints(obj, *cal.T_to_rvec_tvec(T_cb), K, None)
        pix, _ = cv2.projectPoints(obj, *cal.T_to_rvec_tvec(T_cb), K, DIST)
        pix = pix.reshape(-1, 2)
        visible = ((ideal.reshape(-1, 2) > 0) & (ideal.reshape(-1, 2) < IMAGE_SIZE)).all(axis=1)
        if visible.sum() < 10:
            continue
        pix = pix[visible] + rng.normal(scale=0.3, size=(visible.sum(), 2))
        det = cal.Detection(
            np.flatnonzero(visible), obj[visible].astype(np.float32), pix.astype(np.float32)
        )
        T_est, rms = cal.estimate_board_pose(det, K, DIST)
        assert rms < 1.0
        T_world_gripper.append(T_wg)
        T_camera_board.append(T_est)
        if len(T_world_gripper) == 12:
            break
    assert len(T_world_gripper) == 12
    X, Y, stats = cal.solve_extrinsics(cal.GRIPPER, T_world_gripper, T_camera_board)
    trans_mm, rot_deg = cal.pose_error(T_gripper_camera, X)
    assert trans_mm < 5.0 and rot_deg < 1.0
    trans_mm, _ = cal.pose_error(T_world_board, Y)
    assert trans_mm < 5.0
    assert stats["trans_mm_max"] < 10.0


@needs_model
def test_model_camera_pose_is_on_gripper(twin):
    T = cal.model_camera_pose(twin, "wrist_cam")
    assert np.linalg.norm(T[:3, 3]) < 0.15
    assert cal.model_camera_pose(twin, "no_such_camera") is None
    chain = cal.kinematic_chain(twin)
    assert chain[0] == "base" and chain[-1] == "gripper"


def test_calibrate_intrinsics_recovers_k():
    rng = np.random.default_rng(4)
    obj = cal.board_object_points(cal.BoardSpec()).astype(np.float32)
    centre = obj.mean(axis=0)
    obj_list, img_list = [], []
    while len(obj_list) < 20:
        R = random_rotation(rng, 40)
        t = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.08, 0.08), rng.uniform(0.35, 0.6)])
        T = cal.make_T(R, t - R @ centre)
        pix, _ = cv2.projectPoints(obj, *cal.T_to_rvec_tvec(T), K, DIST)
        pix = pix.reshape(-1, 2)
        if not ((pix > 0).all() and (pix < IMAGE_SIZE).all()):
            continue
        obj_list.append(obj)
        img_list.append((pix + rng.normal(scale=0.2, size=pix.shape)).astype(np.float32))
    img_list[0] = img_list[0] + rng.normal(scale=8.0, size=img_list[0].shape).astype(np.float32)
    result = cal.calibrate_intrinsics(obj_list, img_list, IMAGE_SIZE)
    assert result["rms_px"] < 0.5
    assert result["dropped_views"] == 1 and 0 not in result["kept_views"]
    assert np.allclose(np.diag(result["K"])[:2], np.diag(K)[:2], rtol=0.01)
    assert np.allclose(result["K"][:2, 2], K[:2, 2], atol=10.0)


@pytest.mark.parametrize("pattern", ["charuco", "chessboard"])
def test_board_detector_finds_generated_board(pattern):
    spec = cal.BoardSpec(pattern=pattern)
    square_px = 60
    if pattern == "charuco":
        img = cal.make_charuco(spec).generateImage(
            (spec.cols * square_px, spec.rows * square_px), marginSize=0
        )
    else:
        cells = np.indices((spec.rows, spec.cols)).sum(axis=0) % 2
        img = np.kron(1 - cells, np.ones((square_px, square_px))).astype(np.uint8) * 255
    img = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    det = cal.BoardDetector(spec).detect(img)
    assert det is not None
    nx, ny = spec.inner_corners
    assert len(det.image_points) == nx * ny
    assert det.object_points.shape == (nx * ny, 3)
    assert cal.BoardDetector(spec).detect(np.full((200, 200), 255, np.uint8)) is None


def test_board_spec_validation_and_args():
    with pytest.raises(ValueError):
        cal.BoardSpec(pattern="dots")
    with pytest.raises(ValueError):
        cal.BoardSpec(marker_mm=40)
    import argparse

    defaults = cal.BoardSpec()
    parser = argparse.ArgumentParser()
    cal.add_board_args(parser, defaults)
    spec = cal.board_spec_from_args(parser.parse_args(["--square-mm", "29.4"]), defaults)
    assert math.isclose(spec.marker_mm, 29.4 * 22 / 30)
    assert cal.board_spec_from_config({"calibration": {"board": {"cols": 9}}}).cols == 9


def test_view_novelty_and_motion():
    pts = np.array([[100, 100], [150, 100], [200, 100], [100, 200], [150, 200], [200, 200]], float)
    d1 = cal.view_descriptor(pts, IMAGE_SIZE)
    d2 = cal.view_descriptor(pts + 150, IMAGE_SIZE)
    assert not cal.is_novel_view(d1, [d1])
    assert cal.is_novel_view(d2, [d1])
    obj = np.zeros((6, 3), np.float32)
    a = cal.Detection(np.arange(6), obj, pts.astype(np.float32))
    b = cal.Detection(np.arange(6), obj, (pts + [3, 4]).astype(np.float32))
    assert cal.mean_motion_px(None, a) == math.inf
    assert math.isclose(cal.mean_motion_px(a, b), 5.0, rel_tol=1e-6)


def test_stillness_detector():
    still = cal.StillnessDetector(window_s=1.0, tol_deg=0.3, move_deg=5.0)
    pose = {"a": 0.0, "b": 10.0}
    assert not still.update(0.0, pose)
    assert not still.update(0.5, {"a": 0.1, "b": 10.0})
    assert still.update(1.0, {"a": 0.2, "b": 10.1})
    assert not still.update(1.1, {"a": 2.0, "b": 10.0})
    assert still.armed(pose)
    still.captured(pose)
    assert not still.armed({"a": 4.0, "b": 10.0})
    assert still.armed({"a": 6.0, "b": 10.0})


def test_yaml_roundtrip_and_rerun_entries(tmp_path):
    cfg = {
        "calibration": {"dir": str(tmp_path)},
        "cameras": {"top": {"index": 1}, "wrist": {"index": 0}, "side": {"index": 2}},
    }
    spec = cal.BoardSpec()
    rng = np.random.default_rng(5)
    T_top, T_wrist = random_pose(rng), random_pose(rng)
    for name, mount, parent, T in (
        ("top", cal.STATIC, cal.WORLD_FRAME, T_top),
        ("wrist", cal.GRIPPER, "gripper", T_wrist),
    ):
        cal.save_intrinsics(
            cal.intrinsics_path(cfg, name), name, K, DIST, IMAGE_SIZE, 0.3, 20, spec
        )
        cal.save_extrinsics(
            cal.extrinsics_path(cfg, name), name, mount, parent, T, "x", np.eye(4), {"n": 1}
        )

    intr = cal.load_intrinsics(tmp_path / "top_intrinsics.yaml")
    assert np.allclose(intr["K"], K) and np.allclose(intr["dist"], DIST)
    assert intr["image_size"] == IMAGE_SIZE and intr["board"]["pattern"] == "charuco"
    extr = cal.load_extrinsics(tmp_path / "wrist_extrinsics.yaml")
    assert np.allclose(extr["T_parent_camera"], T_wrist, atol=1e-8)

    samples = [{"joints_deg": {"a": 1.0}, "T_camera_board": T_top, "pnp_rms_px": 0.2}]
    path = cal.save_samples(cal.samples_path(cfg, "top"), "top", cal.STATIC, samples)
    loaded = cal.load_samples(path)
    assert loaded["samples"][0]["joints_deg"] == {"a": 1.0}
    assert np.allclose(loaded["samples"][0]["T_camera_board"], T_top, atol=1e-8)

    entries = dict(cal.camera_poses_for_rerun(cfg))
    assert set(entries) == {"world/cameras/top", "world/robot/gripper/cameras/wrist"}
    transform, pinhole = entries["world/cameras/top"]
    assert isinstance(transform, rr.Transform3D) and isinstance(pinhole, rr.Pinhole)

    rr.init("test_calibration")
    rr.memory_recording()
    paths = cal.log_camera_poses(cfg)
    assert paths == {"top": "world/cameras/top", "wrist": "world/robot/gripper/cameras/wrist"}


def test_default_mount_and_paths():
    assert cal.default_mount("wrist") == cal.GRIPPER
    assert cal.default_mount("top") == cal.STATIC
    cfg = {"cameras": {"top": {"intrinsics": "/tmp/x.yaml"}}}
    assert cal.intrinsics_path(cfg, "top") == Path("/tmp/x.yaml")
    assert cal.extrinsics_path(cfg, "top").name == "top_extrinsics.yaml"


def test_project_points_flags_points_behind_camera():
    T_camera_world = np.eye(4)
    pix, front = cal.project_points([[0, 0, 1.0], [0, 0, -1.0]], T_camera_world, K, np.zeros(5))
    assert front.tolist() == [True, False]
    assert np.allclose(pix[0], [320, 240])
