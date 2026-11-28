import datetime
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml

from robotics.envs.so101.config import REPO_ROOT

DEFAULT_CALIB_DIR = "outputs/calib"
DEFAULT_GRIPPER_BODY = "gripper"
WORLD_FRAME = "world"
STATIC = "static"
GRIPPER = "gripper"
MIN_BOARD_POINTS = 6
RMS_TARGET_PX = 0.5
RMS_WARN_PX = 1.0
# MuJoCo cameras look along -z with y up; OpenCV cameras look along +z with y down.
MJ_TO_CV_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class BoardSpec:
    pattern: str = "charuco"
    cols: int = 7
    rows: int = 5
    square_mm: float = 30.0
    marker_mm: float = 22.0
    dictionary: str = "DICT_5X5_100"

    def __post_init__(self):
        if self.pattern not in ("charuco", "chessboard"):
            raise ValueError(f"unknown board pattern {self.pattern!r}")
        if self.cols < 3 or self.rows < 3:
            raise ValueError("board needs at least 3x3 squares")
        if self.pattern == "charuco" and not 0 < self.marker_mm < self.square_mm:
            raise ValueError("marker_mm must be between 0 and square_mm")

    @property
    def square_m(self) -> float:
        return self.square_mm / 1000.0

    @property
    def inner_corners(self) -> tuple[int, int]:
        return self.cols - 1, self.rows - 1


def board_spec_from_config(cfg: dict) -> BoardSpec:
    return BoardSpec(**((cfg.get("calibration") or {}).get("board") or {}))


def add_board_args(parser, defaults: BoardSpec) -> None:
    group = parser.add_argument_group("board (counts are SQUARES, not inner corners)")
    group.add_argument("--pattern", choices=["charuco", "chessboard"], default=defaults.pattern)
    group.add_argument("--cols", type=int, default=defaults.cols)
    group.add_argument("--rows", type=int, default=defaults.rows)
    group.add_argument("--square-mm", type=float, default=defaults.square_mm)
    group.add_argument(
        "--marker-mm",
        type=float,
        default=None,
        help="charuco marker side; default scales with --square-mm like the config board",
    )
    group.add_argument("--dictionary", default=defaults.dictionary)


def board_spec_from_args(args, defaults: BoardSpec) -> BoardSpec:
    marker_mm = args.marker_mm
    if marker_mm is None:
        marker_mm = args.square_mm * defaults.marker_mm / defaults.square_mm
    return BoardSpec(args.pattern, args.cols, args.rows, args.square_mm, marker_mm, args.dictionary)


def make_charuco(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard(
        (spec.cols, spec.rows), spec.square_m, spec.marker_mm / 1000.0, dictionary
    )


def chessboard_object_points(spec: BoardSpec) -> np.ndarray:
    nx, ny = spec.inner_corners
    grid = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)
    return np.hstack([grid, np.zeros((len(grid), 1))]).astype(np.float32) * spec.square_m


def board_object_points(spec: BoardSpec) -> np.ndarray:
    if spec.pattern == "charuco":
        return make_charuco(spec).getChessboardCorners().astype(np.float32)
    return chessboard_object_points(spec)


@dataclass
class Detection:
    ids: np.ndarray
    object_points: np.ndarray
    image_points: np.ndarray


class BoardDetector:
    def __init__(self, spec: BoardSpec):
        self.spec = spec
        if spec.pattern == "charuco":
            self.board = make_charuco(spec)
            self.detector = cv2.aruco.CharucoDetector(self.board)

    def detect(self, image: np.ndarray) -> Detection | None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if self.spec.pattern == "charuco":
            corners, ids, _, _ = self.detector.detectBoard(gray)
            if ids is None or len(ids) < MIN_BOARD_POINTS:
                return None
            obj, img = self.board.matchImagePoints(corners, ids)
            return Detection(
                ids.ravel().astype(int), obj.reshape(-1, 3), img.reshape(-1, 2).astype(np.float32)
            )
        found, corners = cv2.findChessboardCornersSB(
            gray, self.spec.inner_corners, flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            return None
        obj = chessboard_object_points(self.spec)
        return Detection(np.arange(len(obj)), obj, corners.reshape(-1, 2).astype(np.float32))


def draw_detection(bgr: np.ndarray, det: Detection) -> None:
    for x, y in det.image_points:
        cv2.circle(bgr, (round(float(x)), round(float(y))), 3, (0, 255, 0), -1, cv2.LINE_AA)


# Pose math. T_a_b maps points from frame b to frame a.


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rvec_tvec_to_T(rvec, tvec) -> np.ndarray:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return make_T(R, tvec)


def T_to_rvec_tvec(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(T[:3, :3]))
    return rvec.ravel(), T[:3, 3].copy()


def rotation_log(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(R, dtype=float))
    return rvec.ravel()


def rotation_angle_deg(R: np.ndarray) -> float:
    return math.degrees(np.linalg.norm(rotation_log(R)))


def project_to_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def pose_error(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    # (translation mm, rotation deg) between two poses of the same frame.
    delta = invert(T_a) @ T_b
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]) * 1000), rotation_angle_deg(delta[:3, :3])


# Hand-eye. Both setups reduce to A_i X B_i = Y with X, Y constant:
#   eye-in-hand:  T_world_gripper_i  T_gripper_camera  T_camera_board_i = T_world_board
#   eye-to-hand:  T_gripper_world_i  T_world_camera    T_camera_board_i = T_gripper_board


def _initial_rotation(A, B) -> np.ndarray:
    # Park-Martin on all pairs: (A_j^-1 A_i) X = X (B_j B_i^-1), log(R_a) = R_x log(R_b).
    H = np.zeros((3, 3))
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            alpha = rotation_log((invert(A[j]) @ A[i])[:3, :3])
            beta = rotation_log((B[j] @ invert(B[i]))[:3, :3])
            H += np.outer(beta, alpha)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def rotation_diversity(A) -> float:
    # Second singular value of the pairwise relative rotation axes (radians); near 0 means all
    # motions rotate about one axis and the hand-eye rotation is not observable.
    axes = [
        rotation_log((invert(A[j]) @ A[i])[:3, :3])
        for i in range(len(A))
        for j in range(i + 1, len(A))
    ]
    if len(axes) < 2:
        return 0.0
    s = np.linalg.svd(np.array(axes), compute_uv=False)
    return float(s[1] / math.sqrt(len(axes)))


def solve_ax_yb(A, B, iterations: int = 50) -> tuple[np.ndarray, np.ndarray]:
    if len(A) != len(B) or len(A) < 3:
        raise ValueError("hand-eye needs at least 3 pose pairs")
    A = [np.asarray(a, dtype=float) for a in A]
    B = [np.asarray(b, dtype=float) for b in B]
    R_x = _initial_rotation(A, B)
    for _ in range(iterations):
        R_y = project_to_so3(sum(a[:3, :3] @ R_x @ b[:3, :3] for a, b in zip(A, B, strict=True)))
        R_x = project_to_so3(
            sum(a[:3, :3].T @ R_y @ b[:3, :3].T for a, b in zip(A, B, strict=True))
        )
    R_y = project_to_so3(sum(a[:3, :3] @ R_x @ b[:3, :3] for a, b in zip(A, B, strict=True)))
    # Translation, linear in (t_x, t_y): R_a t_x - t_y = -(R_a R_x t_b + t_a).
    lhs = np.vstack([np.hstack([a[:3, :3], -np.eye(3)]) for a in A])
    rhs = np.concatenate(
        [-(a[:3, :3] @ R_x @ b[:3, 3] + a[:3, 3]) for a, b in zip(A, B, strict=True)]
    )
    t = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return make_T(R_x, t[:3]), make_T(R_y, t[3:])


def residuals(A, B, X, Y) -> dict:
    errors = [pose_error(Y, a @ X @ b) for a, b in zip(A, B, strict=True)]
    trans = np.array([e[0] for e in errors])
    rot = np.array([e[1] for e in errors])
    return {
        "trans_mm_mean": float(trans.mean()),
        "trans_mm_max": float(trans.max()),
        "rot_deg_mean": float(rot.mean()),
        "rot_deg_max": float(rot.max()),
        "per_sample_mm": trans.round(3).tolist(),
        "per_sample_deg": rot.round(3).tolist(),
    }


def solve_eye_in_hand(T_world_gripper, T_camera_board) -> tuple[np.ndarray, np.ndarray, dict]:
    X, Y = solve_ax_yb(T_world_gripper, T_camera_board)
    return X, Y, residuals(T_world_gripper, T_camera_board, X, Y)


def solve_eye_to_hand(T_world_gripper, T_camera_board) -> tuple[np.ndarray, np.ndarray, dict]:
    A = [invert(np.asarray(T, dtype=float)) for T in T_world_gripper]
    X, Y = solve_ax_yb(A, T_camera_board)
    return X, Y, residuals(A, T_camera_board, X, Y)


def solve_extrinsics(mount: str, T_world_gripper, T_camera_board):
    # Returns (T_parent_camera, T_other_board, residuals); parent = world (static) or gripper.
    if mount == STATIC:
        return solve_eye_to_hand(T_world_gripper, T_camera_board)
    if mount == GRIPPER:
        return solve_eye_in_hand(T_world_gripper, T_camera_board)
    raise ValueError(f"unknown mount {mount!r}")


# Camera geometry.


def estimate_board_pose(det: Detection, K, dist) -> tuple[np.ndarray, float] | None:
    # Returns (T_camera_board, reprojection rms px) or None.
    obj = det.object_points.astype(np.float64)
    img = det.image_points.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    return rvec_tvec_to_T(rvec, tvec), rms


def project_points(points_world, T_camera_world, K, dist) -> tuple[np.ndarray, np.ndarray]:
    # Returns (Nx2 pixels, N bool in front of the camera).
    pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
    in_cam = pts @ T_camera_world[:3, :3].T + T_camera_world[:3, 3]
    rvec, tvec = T_to_rvec_tvec(T_camera_world)
    pix, _ = cv2.projectPoints(pts, rvec, tvec, K, dist)
    return pix.reshape(-1, 2), in_cam[:, 2] > 1e-3


def calibrate_intrinsics(object_points, image_points, image_size, reject_factor: float = 3.0):
    # Calibrates, drops views with error > max(1 px, reject_factor * median) once, recalibrates.
    def run(obj, img):
        rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
            [o.astype(np.float32) for o in obj],
            [i.astype(np.float32) for i in img],
            tuple(int(v) for v in image_size),
            None,
            None,
        )
        return float(rms), K, dist.ravel(), per_view.ravel()

    rms, K, dist, per_view = run(object_points, image_points)
    limit = max(RMS_WARN_PX, reject_factor * float(np.median(per_view)))
    keep = [i for i, err in enumerate(per_view) if err <= limit]
    dropped = len(per_view) - len(keep)
    if dropped and len(keep) >= max(5, len(per_view) // 2):
        rms, K, dist, per_view = run(
            [object_points[i] for i in keep], [image_points[i] for i in keep]
        )
    else:
        keep, dropped = list(range(len(per_view))), 0
    return {
        "K": K,
        "dist": dist,
        "rms_px": rms,
        "per_view_px": per_view,
        "kept_views": keep,
        "dropped_views": dropped,
    }


def view_descriptor(image_points: np.ndarray, image_size) -> np.ndarray:
    # Position, size and shape of the detected board in normalised image coordinates.
    w, h = image_size
    pts = np.asarray(image_points, dtype=float) / [w, h]
    centre = pts.mean(axis=0)
    cov = np.cov((pts - centre).T)
    evals, evecs = np.linalg.eigh(cov)
    angle = math.atan2(evecs[1, 1], evecs[0, 1]) % math.pi
    return np.array(
        [
            centre[0],
            centre[1],
            math.sqrt(max(evals[1], 0.0)),
            math.sqrt(max(evals[0], 0.0)),
            0.1 * math.cos(2 * angle),
            0.1 * math.sin(2 * angle),
        ]
    )


def is_novel_view(descriptor, previous, min_distance: float = 0.08) -> bool:
    return all(np.linalg.norm(descriptor - p) >= min_distance for p in previous)


def mean_motion_px(prev: Detection | None, cur: Detection) -> float:
    if prev is None:
        return math.inf
    common, i_prev, i_cur = np.intersect1d(prev.ids, cur.ids, return_indices=True)
    if len(common) < MIN_BOARD_POINTS:
        return math.inf
    diff = prev.image_points[i_prev] - cur.image_points[i_cur]
    return float(np.linalg.norm(diff, axis=1).mean())


class StillnessDetector:
    # still() is True once all joints stayed within tol_deg for window_s; armed() is True after
    # the arm moved more than move_deg away from the pose of the last capture.
    def __init__(self, window_s: float = 1.0, tol_deg: float = 0.3, move_deg: float = 5.0):
        self.window_s = window_s
        self.tol_deg = tol_deg
        self.move_deg = move_deg
        self._anchor: dict | None = None
        self._anchor_t = 0.0
        self._last_capture: dict | None = None

    def update(self, t: float, joints_deg: dict) -> bool:
        if self._anchor is None or _max_delta(self._anchor, joints_deg) > self.tol_deg:
            self._anchor, self._anchor_t = dict(joints_deg), t
        return t - self._anchor_t >= self.window_s

    def armed(self, joints_deg: dict) -> bool:
        return self._last_capture is None or _max_delta(self._last_capture, joints_deg) > (
            self.move_deg
        )

    def captured(self, joints_deg: dict) -> None:
        self._last_capture = dict(joints_deg)


def _max_delta(a: dict, b: dict) -> float:
    return max(abs(a[k] - b[k]) for k in a)


# Twin forward kinematics.


def _body_id(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise ValueError(f"model has no body {name!r}")
    return bid


def body_pose(twin, name: str) -> np.ndarray:
    bid = _body_id(twin.model, name)
    return make_T(twin.data.xmat[bid].reshape(3, 3), twin.data.xpos[bid])


def gripper_pose(twin, joints_deg: dict, body: str = DEFAULT_GRIPPER_BODY) -> np.ndarray:
    twin.set_joints_deg(joints_deg)
    return body_pose(twin, body)


def kinematic_chain(twin, body: str = DEFAULT_GRIPPER_BODY) -> list[str]:
    m = twin.model
    chain, bid = [], _body_id(m, body)
    while bid > 0:
        chain.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid))
        bid = m.body_parentid[bid]
    return chain[::-1]


def site_pose(twin, name: str) -> np.ndarray | None:
    sid = mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        return None
    return make_T(twin.data.site_xmat[sid].reshape(3, 3), twin.data.site_xpos[sid])


def model_camera_pose(twin, camera: str, parent_body: str = DEFAULT_GRIPPER_BODY):
    # Model camera pose in the parent body frame, OpenCV convention; None if absent.
    cid = mujoco.mj_name2id(twin.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        return None
    mujoco.mj_kinematics(twin.model, twin.data)
    mujoco.mj_camlight(twin.model, twin.data)
    T_world_cam = make_T(twin.data.cam_xmat[cid].reshape(3, 3), twin.data.cam_xpos[cid])
    return invert(body_pose(twin, parent_body)) @ T_world_cam @ MJ_TO_CV_CAMERA


# Files.


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def calib_dir(cfg: dict) -> Path:
    return resolve_path((cfg.get("calibration") or {}).get("dir", DEFAULT_CALIB_DIR))


def intrinsics_path(cfg: dict, camera: str) -> Path:
    override = ((cfg.get("cameras") or {}).get(camera) or {}).get("intrinsics")
    return resolve_path(override) if override else calib_dir(cfg) / f"{camera}_intrinsics.yaml"


def extrinsics_path(cfg: dict, camera: str) -> Path:
    override = ((cfg.get("cameras") or {}).get(camera) or {}).get("extrinsics")
    return resolve_path(override) if override else calib_dir(cfg) / f"{camera}_extrinsics.yaml"


def samples_path(cfg: dict, camera: str) -> Path:
    return calib_dir(cfg) / f"{camera}_extrinsics_samples.yaml"


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    return path


def _mat(a) -> list:
    return np.asarray(a, dtype=float).round(9).tolist()


def save_intrinsics(path, camera, K, dist, image_size, rms_px, n_views, board: BoardSpec) -> Path:
    return _write_yaml(
        Path(path),
        {
            "camera": camera,
            "image_size": [int(v) for v in image_size],
            "K": _mat(K),
            "dist": _mat(np.ravel(dist)),
            "rms_px": float(rms_px),
            "n_views": int(n_views),
            "board": asdict(board),
            "date": _now(),
        },
    )


def load_intrinsics(path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    data["K"] = np.array(data["K"], dtype=float)
    data["dist"] = np.array(data["dist"], dtype=float)
    data["image_size"] = tuple(data["image_size"])
    return data


def save_extrinsics(
    path, camera, mount, parent, T_parent_camera, other_frame, T_other_board, stats, extra=None
) -> Path:
    data = {
        "camera": camera,
        "mount": mount,
        "parent": parent,
        "T_parent_camera": _mat(T_parent_camera),
        "board_frame_parent": other_frame,
        "T_parent_board": _mat(T_other_board),
        "residual": stats,
        "date": _now(),
    }
    data.update(extra or {})
    return _write_yaml(Path(path), data)


def load_extrinsics(path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    data["T_parent_camera"] = np.array(data["T_parent_camera"], dtype=float)
    data["T_parent_board"] = np.array(data["T_parent_board"], dtype=float)
    return data


def save_samples(path, camera, mount, samples: list[dict], extra=None) -> Path:
    data = {
        "camera": camera,
        "mount": mount,
        "date": _now(),
        "samples": [
            {
                "joints_deg": {k: float(v) for k, v in s["joints_deg"].items()},
                "T_camera_board": _mat(s["T_camera_board"]),
                "pnp_rms_px": float(s["pnp_rms_px"]),
            }
            for s in samples
        ],
    }
    data.update(extra or {})
    return _write_yaml(Path(path), data)


def load_samples(path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    for s in data["samples"]:
        s["T_camera_board"] = np.array(s["T_camera_board"], dtype=float)
    return data


def open_camera_stream(cfg: dict, name: str):
    from robotics.envs.so101.cameras import CameraStream, resolve_cameras

    cameras = cfg.get("cameras") or {}
    if name not in cameras:
        raise SystemExit(f"camera {name!r} not in config (have {sorted(cameras)})")
    resolved = resolve_cameras({name: cameras[name]})
    if name not in resolved:
        raise SystemExit(f"camera {name!r} is not connected")
    cam = resolved[name]
    return CameraStream(
        name, cam["index"], width=cam["width"], height=cam["height"], fps=cam["fps"]
    )


def default_mount(camera: str) -> str:
    return GRIPPER if camera == "wrist" else STATIC


# Rerun.


def camera_entity_path(name: str, mount: str, parent: str, robot_root: str = "world/robot") -> str:
    if mount == GRIPPER:
        return f"{robot_root}/{parent}/cameras/{name}"
    return f"{WORLD_FRAME}/cameras/{name}"


def camera_poses_for_rerun(
    cfg: dict, robot_root: str = "world/robot", image_plane_distance: float = 0.05
) -> list[tuple[str, list]]:
    # (entity path, [Transform3D, Pinhole]) per camera that has both calibration files. Log them
    # once with static=True; gripper-mounted cameras sit under the gripper body entity, which
    # So101Twin.log_pose moves every tick. Log camera images at the same path to see them in 3D.
    import rerun as rr

    entries = []
    for name in cfg.get("cameras") or {}:
        ipath, epath = intrinsics_path(cfg, name), extrinsics_path(cfg, name)
        if not (ipath.exists() and epath.exists()):
            continue
        intr, extr = load_intrinsics(ipath), load_extrinsics(epath)
        T = extr["T_parent_camera"]
        entries.append(
            (
                camera_entity_path(name, extr["mount"], extr["parent"], robot_root),
                [
                    rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]),
                    rr.Pinhole(
                        image_from_camera=intr["K"],
                        resolution=list(intr["image_size"]),
                        camera_xyz=rr.ViewCoordinates.RDF,
                        image_plane_distance=image_plane_distance,
                    ),
                ],
            )
        )
    return entries


def log_camera_poses(cfg: dict, robot_root: str = "world/robot") -> dict[str, str]:
    # Logs every calibrated camera; returns {camera name: entity path} for 3D image logging.
    import rerun as rr

    paths = {}
    for path, archetypes in camera_poses_for_rerun(cfg, robot_root):
        rr.log(path, *archetypes, static=True)
        paths[path.rsplit("/", 1)[-1]] = path
    return paths
