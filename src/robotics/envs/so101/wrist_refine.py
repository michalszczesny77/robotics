"""Refine the cube pose (xy, yaw mod 90) from one wrist-camera frame and the arm joints."""

import math
import time

import cv2
import numpy as np
from scipy.optimize import minimize

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.calibration import (
    body_pose,
    extrinsics_path,
    intrinsics_path,
    invert,
    load_extrinsics,
    load_intrinsics,
)
from robotics.envs.so101.perception import CUBE_SIDE, colour_foreground

JAW_ROW_FRAC = 0.78  # rows below this fraction of the height: jaws and gripper body
MIN_CUBE_PX = 300
RED_HUE_MAX = 12
RED_HUE_MIN = 165
ROI_PAD_PX = 30
CLIPPED_SCORE_FACTOR = 0.5  # cube cut by the image border or the jaw mask: yaw unreliable
YAW_GRID_DEG = 6.0
HALF_PI = math.pi / 2
PRIOR_RADIUS_PX = 160  # blobs farther than this from the expected cube pixel are not the cube
# Hover correction gates: a view must be unclipped with a clean silhouette fit, and the cube must
# not have moved more than a top-camera error from where the top camera put it.
MIN_REFINE_SCORE = 0.6
MAX_SHIFT_M = 0.02
MIN_VALID_VIEWS = 2
MAX_ABS_DYAW_RAD = math.radians(20.0)
MAX_YAW_SPREAD_RAD = math.radians(8.0)

_CAMERA_CACHE: dict = {}


def load_wrist_camera(cfg: dict) -> dict:
    key = (str(intrinsics_path(cfg, "wrist")), str(extrinsics_path(cfg, "wrist")))
    if key not in _CAMERA_CACHE:
        intr = load_intrinsics(key[0])
        extr = load_extrinsics(key[1])
        _CAMERA_CACHE[key] = {
            "K": intr["K"],
            "dist": intr["dist"],
            "size": tuple(intr["image_size"]),
            "T_parent_camera": extr["T_parent_camera"],
            "parent": extr.get("parent", "gripper"),
        }
    return _CAMERA_CACHE[key]


def wrist_camera_world(twin, joints_deg, cam) -> np.ndarray:
    if not isinstance(joints_deg, dict):
        joints_deg = dict(zip(JOINTS, (float(v) for v in joints_deg), strict=False))
    twin.set_joints_deg(joints_deg)
    return body_pose(twin, cam["parent"]) @ cam["T_parent_camera"]


def jaw_mask(shape, frac=JAW_ROW_FRAC) -> np.ndarray:
    mask = np.zeros(shape[:2], bool)
    mask[int(round(frac * shape[0])) :] = True
    return mask


def _redness(bgr, comp) -> float:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0][comp]
    return float(np.mean((hue <= RED_HUE_MAX) | (hue >= RED_HUE_MIN)))


def cube_blob(bgr, ignore, prior_px=None) -> np.ndarray | None:
    fg = colour_foreground(bgr, ignore)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg.astype(np.uint8), connectivity=8
    )
    best, best_score = None, 0.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_CUBE_PX:
            continue
        if prior_px is not None and np.hypot(*(centroids[i] - prior_px)) > PRIOR_RADIUS_PX:
            continue
        comp = labels == i
        score = area * (0.2 + _redness(bgr, comp))
        if score > best_score:
            best, best_score = comp, score
    if best is None:
        return None
    filled = np.zeros(best.shape, np.uint8)
    contours, _ = cv2.findContours(best.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def _backproject(pix, K, T_world_cam, plane_z) -> np.ndarray:
    rays = np.column_stack(
        [(pix[:, 0] - K[0, 2]) / K[0, 0], (pix[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(pix))]
    )
    dirs = np.einsum("ij,nj->ni", T_world_cam[:3, :3], rays)
    origin = T_world_cam[:3, 3]
    ok = dirs[:, 2] < -1e-6
    t = (plane_z - origin[2]) / dirs[ok, 2]
    return origin[:2] + t[:, None] * dirs[ok, :2]


def plane_rect_fit(blob, K, T_world_cam, plane_z) -> dict | None:
    contours, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pix = np.vstack([c.reshape(-1, 2) for c in contours]).astype(float)
    xy = _backproject(pix, K, T_world_cam, plane_z)
    if len(xy) < 5:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect((xy * 1000.0).astype(np.float32))
    return {
        "xy": (cx / 1000.0, cy / 1000.0),
        "yaw": math.radians(ang) % HALF_PI,
        "size_mm": (float(w), float(h)),
    }


def cube_corners(xy, yaw, table_z, side=CUBE_SIDE) -> np.ndarray:
    h = side / 2
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    world = local @ np.array([[c, s], [-s, c]]) + np.asarray(xy, float)
    zs = (table_z, table_z + side)
    return np.array([[x, y, z] for z in zs for x, y in world])


def project(points, K, T_cam_world) -> np.ndarray | None:
    pc = points @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    if np.any(pc[:, 2] <= 1e-4):
        return None
    return np.column_stack(
        [K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]]
    )


def silhouette_fit(blob, valid, K, T_world_cam, table_z, init_xy, init_yaw) -> dict:
    ys, xs = np.nonzero(blob)
    h, w = blob.shape
    x0, x1 = max(xs.min() - ROI_PAD_PX, 0), min(xs.max() + ROI_PAD_PX + 1, w)
    y0, y1 = max(ys.min() - ROI_PAD_PX, 0), min(ys.max() + ROI_PAD_PX + 1, h)
    target = blob[y0:y1, x0:x1]
    roi_valid = valid[y0:y1, x0:x1]
    T_cam_world = invert(T_world_cam)
    canvas = np.zeros(target.shape, np.uint8)
    offset = np.array([x0, y0], float)

    def iou(params):
        x, y, yaw_deg = params
        corners = cube_corners((x / 1000.0, y / 1000.0), math.radians(yaw_deg), table_z)
        pix = project(corners, K, T_cam_world)
        if pix is None:
            return 0.0
        canvas[:] = 0
        hull = cv2.convexHull(np.round((pix - offset) * 4).astype(np.int32))
        cv2.fillConvexPoly(canvas, hull, 1, lineType=cv2.LINE_8, shift=2)
        model = canvas.astype(bool) & roi_valid
        union = np.count_nonzero(model | target)
        return np.count_nonzero(model & target) / union if union else 0.0

    start = (init_xy[0] * 1000.0, init_xy[1] * 1000.0)
    grid = [(iou((*start, yaw)), yaw) for yaw in np.arange(0.0, 90.0, YAW_GRID_DEG)]
    grid.sort(reverse=True)
    best_val, best = -1.0, None
    steps = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 8]], float)
    for _, yaw in grid[:3]:
        x0 = np.array([*start, yaw])
        res = minimize(
            lambda p: -iou(p),
            x0,
            method="Nelder-Mead",
            options={"initial_simplex": x0 + steps, "xatol": 0.2, "fatol": 1e-4, "maxiter": 120},
        )
        if -res.fun > best_val:
            best_val, best = -res.fun, res.x
    return {
        "xy": (float(best[0]) / 1000.0, float(best[1]) / 1000.0),
        "yaw": math.radians(float(best[2])) % HALF_PI,
        "iou": float(best_val),
    }


def refine_cube(
    frame_rgb, joints_deg, cfg, twin, cam=None, undistort=True, prior_xy=None
) -> dict | None:
    """frame_rgb: wrist frame as CameraStream delivers it (RGB). Returns cube centre xy (base
    frame), yaw mod 90 deg (rad), score (silhouette IoU) and blob pixel count; None if no cube.
    prior_xy (base frame): only blobs near where that cube centre projects count as the cube."""
    cam = cam or load_wrist_camera(cfg)
    table_z = float(cfg["twin"].get("table_z", 0.0))
    K = cam["K"]
    bgr = cv2.cvtColor(np.asarray(frame_rgb), cv2.COLOR_RGB2BGR)
    if undistort and np.any(cam["dist"]):
        bgr = cv2.undistort(bgr, K, cam["dist"])
    ignore = jaw_mask(bgr.shape)
    T_world_cam = wrist_camera_world(twin, joints_deg, cam)
    prior_px = None
    if prior_xy is not None:
        centre = np.array([[prior_xy[0], prior_xy[1], table_z + CUBE_SIDE / 2]])
        pix = project(centre, K, invert(T_world_cam))
        prior_px = None if pix is None else pix[0]
    blob = cube_blob(bgr, ignore, prior_px)
    if blob is None:
        return None
    top = plane_rect_fit(blob, K, T_world_cam, table_z + CUBE_SIDE)
    bottom = plane_rect_fit(blob, K, T_world_cam, table_z)
    if top is None or bottom is None:
        return None
    init_xy = (np.asarray(top["xy"]) + np.asarray(bottom["xy"])) / 2
    sil = silhouette_fit(blob, ~ignore, K, T_world_cam, table_z, init_xy, top["yaw"])
    ys, xs = np.nonzero(blob)
    jaw_row = int(round(JAW_ROW_FRAC * blob.shape[0]))
    clipped = bool(
        ys.min() <= 1 or xs.min() <= 1 or xs.max() >= blob.shape[1] - 2 or ys.max() >= jaw_row - 2
    )
    return {
        "xy": sil["xy"],
        "yaw": sil["yaw"],
        "score": sil["iou"] * (CLIPPED_SCORE_FACTOR if clipped else 1.0),
        "clipped": clipped,
        "n_px": int(np.count_nonzero(blob)),
        "top_plane": top,
        "bottom_plane": bottom,
        "cam_xyz": tuple(float(v) for v in T_world_cam[:3, 3]),
    }


def wrap_half_pi(angle) -> float:
    return (float(angle) + HALF_PI / 2) % HALF_PI - HALF_PI / 2


def mean_yaw_mod_90(yaws) -> float:
    a = 4.0 * np.asarray(yaws, float)
    return (math.atan2(np.mean(np.sin(a)), np.mean(np.cos(a))) / 4.0) % HALF_PI


def combine_views(results, prior_xy, prior_yaw) -> dict | None:
    """Merge per-frame refine_cube results into one cube estimate; None if too few clean views.
    Returns xy, yaw (mod 90 deg), shift dxy (m) and dyaw (rad, wrapped to +-45 deg) vs the prior."""
    prior = np.asarray(prior_xy, float)
    good = [
        r
        for r in results
        if r is not None
        and not r["clipped"]
        and r["score"] >= MIN_REFINE_SCORE
        and np.linalg.norm(np.asarray(r["xy"]) - prior) <= MAX_SHIFT_M
    ]
    if len(good) < MIN_VALID_VIEWS:
        return None
    xy = np.median([r["xy"] for r in good], axis=0)
    yaws = [r["yaw"] for r in good]
    yaw = mean_yaw_mod_90(yaws)
    if max(abs(wrap_half_pi(y - yaw)) for y in yaws) > MAX_YAW_SPREAD_RAD:
        return None
    if abs(wrap_half_pi(yaw - prior_yaw)) > MAX_ABS_DYAW_RAD:
        return None
    return {
        "xy": (float(xy[0]), float(xy[1])),
        "yaw": yaw,
        "dxy": float(np.linalg.norm(xy - prior)),
        "dyaw": wrap_half_pi(yaw - prior_yaw),
        "views": len(good),
        "score": float(np.mean([r["score"] for r in good])),
    }


class WristRefiner:
    """Hover correction for the real expert: a few fresh wrist frames -> combined cube estimate.
    Called with the measured joints (real deg dict) while the arm stands still above the cube."""

    def __init__(self, cfg, twin, stream, frames=3, timeout_s=1.5, min_gap_s=0.1, max_age_s=0.1):
        self.cfg, self.twin, self.stream = cfg, twin, stream
        self.frames, self.timeout_s, self.min_gap_s = frames, timeout_s, min_gap_s
        self.max_age_s = max_age_s
        self.cam = load_wrist_camera(cfg)

    def _fresh_frames(self):
        start = time.time()
        deadline = start + self.timeout_s
        last_ts = start - self.max_age_s - self.min_gap_s
        out = []
        while len(out) < self.frames and time.time() < deadline:
            frame, ts = self.stream.latest()
            if frame is not None and ts >= last_ts + self.min_gap_s:
                out.append(np.asarray(frame).copy())
                last_ts = ts
            else:
                time.sleep(0.02)
        return out

    def __call__(self, joints_deg, prior_xy, prior_yaw) -> dict | None:
        results = [
            refine_cube(f, joints_deg, self.cfg, self.twin, cam=self.cam, prior_xy=prior_xy)
            for f in self._fresh_frames()
        ]
        return combine_views(results, prior_xy, prior_yaw)
