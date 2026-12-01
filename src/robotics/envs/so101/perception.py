import json
import math
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy import ndimage
from scipy.optimize import minimize

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.calibration import (
    MJ_TO_CV_CAMERA,
    extrinsics_path,
    intrinsics_path,
    invert,
    load_extrinsics,
    load_intrinsics,
    project_points,
    resolve_path,
)
from robotics.envs.so101.config import load_config
from robotics.envs.so101.task_scene import (
    HOME_CTRL,
    TaskLayout,
    build_task_scene_xml,
)

CUBE_SIDE = 0.03
CUBE_HALF = CUBE_SIDE / 2
CYLINDER_R = 0.015
CYLINDER_FOOT_H = 0.043  # blob centroid plane, tuned on synthetic renders
CYLINDER_H = 0.06
CYLINDER_HALF = CYLINDER_H / 2
DEFAULT_X_BAR_LENGTH = 0.048
DEFAULT_X_BAR_WIDTH = 0.013
X_SHAPE_SCALES = ((1.0, 1.0), (0.85, 0.5), (1.2, 1.4), (1.2, 0.6))
X_BAR_HALF_L = DEFAULT_X_BAR_LENGTH / 2
X_BAR_HALF_W = DEFAULT_X_BAR_WIDTH / 2
X_BAR_THICK = 0.0005
SENSOR_MM = (6.4, 4.8)
ARENA_X = (0.08, 0.42)
ARENA_Y = (-0.30, 0.30)
BASE_EXCLUSION_M = 0.10
MIN_OBJECT_RADIUS_M = 0.125
CUBE_RADIAL_BIAS_M = 0.0
CHROMA_THRESH = 7.5
FG_GROW_PX = 1
MIN_BLOB_AREA = 180
MIN_BLOB_AREA_ARM = 95
MIN_BLOB_FILL = 0.55  # blob area / visible model silhouette; lab objects 0.9-1.1, clutter < 0.4
ARM_MASK_GROW_X = 14
MIN_IOU = 0.26
TOP_IOU_WEIGHT = 0.45
MIN_X_AREA = 80
MAX_X_AREA = 4000
MIN_X_SCORE = 0.17
MIN_X_TEMPLATE_IOU = 0.16
MAX_X_ELONGATION = 2.3  # sqrt eigenvalue ratio; X tape 1.3-1.7 in lab, cables 2.1-5
X_ARM_CLEARANCE_PX = 4
X_DARK_RATIO = 0.65  # V / local table V; tape 0.35-0.45
X_MAX_CHROMA = 24.0
X_MAX_SOLIDITY = 0.85  # blob area / convex hull; a 48x15 mm X is about 0.7
X_GAP_PX = 3
CUBE_X_MIN_DIST_M = 0.035  # a cube never sits on the X tape; a hit there is the tape itself
X_LIKE_MAX_FRACTION = 0.4  # cube/cylinder blobs mostly made of X-like dark pixels are tape
WEAK_KIND_SCORE = 0.52
ZERO_DIST = np.zeros(5)
_FAST = os.environ.get("SO101_PERCEPTION_FAST") == "1"
_GRID_N = 3 if _FAST else 4
_YAW_N = 3 if _FAST else 4
_CUBE_MAXITER = 28 if _FAST else 50
_CYL_MAXITER = 22 if _FAST else 40


def configure(cfg) -> None:
    global X_BAR_HALF_L, X_BAR_HALF_W
    section = (cfg.get("perception") or {}) if isinstance(cfg, dict) else {}
    X_BAR_HALF_L = float(section.get("x_bar_length_m", DEFAULT_X_BAR_LENGTH)) / 2
    X_BAR_HALF_W = float(section.get("x_bar_width_m", DEFAULT_X_BAR_WIDTH)) / 2


def load_camera(cfg_or_dir) -> dict:
    if isinstance(cfg_or_dir, dict):
        cfg = cfg_or_dir
        configure(cfg)
    else:
        cfg = {"calibration": {"dir": str(cfg_or_dir)}}
    name = "top"
    intr = load_intrinsics(intrinsics_path(cfg, name))
    extr = load_extrinsics(extrinsics_path(cfg, name))
    # perception.xy_correction_m: table-plane shift fitted from gripper-tip touches
    # (scripts/so101_eval_perception_real.py). Moving the camera by (dx, dy) shifts every
    # ray-plane hit, flat or elevated, by the same (dx, dy).
    section = (cfg.get("perception") or {}) if isinstance(cfg, dict) else {}
    T = np.array(extr["T_parent_camera"], dtype=float)
    T[:2, 3] += np.asarray(section.get("xy_correction_m", (0.0, 0.0)), dtype=float)
    return {
        "K": intr["K"],
        "dist": intr["dist"],
        "size": tuple(intr["image_size"]),
        "T_world_cam": T,
    }


def _quat_to_mat(quat_wxyz):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat_wxyz, dtype=float))
    return mat.reshape(3, 3)


def _T_to_body_pose(T):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3].flatten(), dtype=float))
    return T[:3, 3], quat


def undistort_image(bgr, cam):
    return cv2.undistort(bgr, cam["K"], cam["dist"])


def live_frame_to_bgr(rgb, cam):
    # CameraStream delivers RGB; perception works on undistorted BGR (like cv2.imread).
    return undistort_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cam)


def pixel_to_world_xy(u, v, K, T_world_cam, plane_z: float):
    ray_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
    origin = T_world_cam[:3, 3]
    direction = T_world_cam[:3, :3] @ ray_cam
    if abs(direction[2]) < 1e-9:
        return None
    t = (plane_z - origin[2]) / direction[2]
    if t <= 0:
        return None
    hit = origin + t * direction
    return hit[0], hit[1]


def world_to_pixel(xy, z, K, T_world_cam):
    pt = np.array([[xy[0], xy[1], z]], dtype=float)
    pix, front = project_points(pt, invert(T_world_cam), K, ZERO_DIST)
    if not front[0]:
        return None
    return float(pix[0, 0]), float(pix[0, 1])


def _world_support_points(twin, gid):
    m, d = twin.model, twin.data
    local = twin._geom_local_points(gid)
    if local is None or len(local) == 0:
        return np.zeros((0, 3))
    body_id = m.geom_bodyid[gid]
    in_body = local @ _quat_to_mat(m.geom_quat[gid]).T + m.geom_pos[gid]
    Rb = d.xmat[body_id].reshape(3, 3)
    return in_body @ Rb.T + d.xpos[body_id]


def arm_mask(twin, joints_deg, cam, grow_px=8):
    h, w = cam["size"][1], cam["size"][0]
    mask = np.zeros((h, w), np.uint8)
    twin.set_joints_deg(joints_deg)
    T_cam = invert(cam["T_world_cam"])
    K = cam["K"]
    for gid in twin._visual_geoms():
        pts = _world_support_points(twin, gid)
        if len(pts) < 3:
            continue
        pix, front = project_points(pts, T_cam, K, ZERO_DIST)
        vis = pix[front]
        if len(vis) < 3:
            continue
        hull = cv2.convexHull(np.round(vis).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
    if grow_px:
        k = 2 * grow_px + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask.astype(bool)


def arena_mask(cam, table_z, shape):
    h, w = shape
    K, T = cam["K"], cam["T_world_cam"]
    out = np.zeros((h, w), bool)
    stride = 4
    for v in range(0, h, stride):
        for u in range(0, w, stride):
            xy = pixel_to_world_xy(u, v, K, T, table_z)
            if xy is None:
                continue
            x, y = xy
            ok = ARENA_X[0] <= x <= ARENA_X[1] and ARENA_Y[0] <= y <= ARENA_Y[1]
            if ok and math.hypot(x, y) < BASE_EXCLUSION_M:
                ok = False
            out[v : v + stride, u : u + stride] = ok
    if stride > 1:
        out = cv2.resize(out.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def ignore_mask(twin, joints_deg, cam, table_z):
    return arm_mask(twin, joints_deg, cam) | ~arena_mask(cam, table_z, cam["size"][::-1])


def colour_foreground(bgr, ignore):
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(np.float32)
    valid = ~ignore
    ab = lab[..., 1:] - 128.0
    ref = np.median(ab[valid], axis=0)
    nominal = cv2.cvtColor(np.uint8([[[191, 204, 204]]]), cv2.COLOR_BGR2LAB)[0, 0, 1:].astype(float)
    ref = 0.6 * ref + 0.4 * (nominal - 128.0)
    chroma_dist = np.hypot(ab[..., 0] - ref[0], ab[..., 1] - ref[1])
    sat = hsv[..., 1]
    sat_thr = max(38.0, 1.25 * float(np.median(sat[valid])))
    fg = ((chroma_dist > CHROMA_THRESH) | (sat > sat_thr)) & valid
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if FG_GROW_PX:
        k = 2 * FG_GROW_PX + 1
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dark = lab[..., 0] < 0.25 * np.median(lab[..., 0][valid])
    return fg.astype(bool) & ~dark & valid


def _yaw_rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _box_corners_xy(xy, yaw, half=CUBE_HALF):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * half
    rotated = corners @ _yaw_rot(yaw).T + xy
    return rotated


def _model_points_cube(xy, yaw, table_z):
    z0, z1 = table_z, table_z + CUBE_SIDE
    corners = _box_corners_xy(xy, yaw)
    pts = [[*p, z] for p in corners for z in (z0, z1)]
    for p in corners:
        for z in np.linspace(z0, z1, 5)[1:-1]:
            pts.append([*p, float(z)])
    return np.array(pts)


def _model_points_cylinder(xy, table_z, n=24):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.array(xy) + CYLINDER_R * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    top = np.array([[*p, table_z + CYLINDER_H] for p in ring])
    bot = np.array([[*p, table_z] for p in ring])
    mid = np.array([[*p, table_z + CYLINDER_HALF] for p in ring])
    return np.vstack([top, bot, mid])


def _top_face_points_cube(xy, yaw, table_z):
    z = table_z + CUBE_SIDE
    corners = _box_corners_xy(xy, yaw)
    return np.array([[*p, z] for p in corners])


def _top_face_points_cylinder(xy, table_z, n=32):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.array(xy) + CYLINDER_R * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    z = table_z + CYLINDER_H
    return np.array([[*p, z] for p in ring])


def _shape_score(blob, cube_iou, cyl_iou):
    ys, xs = np.where(blob)
    if len(xs) < 20:
        return cube_iou, cyl_iou
    h = float(ys.max() - ys.min() + 1)
    w = float(xs.max() - xs.min() + 1)
    aspect = h / max(w, 1.0)
    y_hi = ys.min() + int(0.22 * h)
    top = blob.copy()
    top[y_hi + 1 :, :] = False
    top_ys, top_xs = np.where(top)
    if len(top_xs) < 8:
        return cube_iou, cyl_iou
    th, tw = float(top_ys.max() - top_ys.min() + 1), float(top_xs.max() - top_xs.min() + 1)
    top_aspect = th / max(tw, 1.0)
    if aspect > 1.22:
        cube_iou *= 0.76
        cyl_iou *= 1.08
    elif aspect < 0.88:
        cyl_iou *= 0.88
        cube_iou *= 1.04
    elif 0.9 <= aspect <= 1.15 and 0.85 <= top_aspect <= 1.2:
        cube_iou *= 1.05
    return cube_iou, cyl_iou


def _combined_match_iou(full_mask, top_mask, blob, valid=None):
    w = TOP_IOU_WEIGHT
    return (1.0 - w) * _iou(full_mask, blob, valid) + w * _iou(top_mask, blob, valid)


def _silhouette_mask(points, K, T_world_cam, shape):
    T_cam = invert(T_world_cam)
    rvec, tvec = cv2.Rodrigues(T_cam[:3, :3])[0].ravel(), T_cam[:3, 3]
    uv, _ = cv2.projectPoints(points.reshape(-1, 1, 3), rvec, tvec, K, ZERO_DIST)
    uv = uv.reshape(-1, 2)
    h, w = shape
    hull = cv2.convexHull(np.clip(np.round(uv), 0, [w - 1, h - 1]).astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def _iou(a, b, valid=None):
    if valid is not None:
        a = np.logical_and(a, valid)
        b = np.logical_and(b, valid)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union < 1:
        return 0.0
    return float(inter / union)


def _split_wide_blob(blob):
    ys, xs = np.where(blob)
    if len(xs) < 2 * MIN_BLOB_AREA:
        return [blob]
    pts = np.stack([xs, ys], axis=1).astype(float)
    c0, c1 = np.median(pts, axis=0), np.percentile(pts, 75, axis=0)
    for _ in range(10):
        d0 = np.linalg.norm(pts - c0, axis=1)
        d1 = np.linalg.norm(pts - c1, axis=1)
        m0, m1 = pts[d0 <= d1], pts[d0 > d1]
        if len(m0) < 8 or len(m1) < 8:
            return [blob]
        c0, c1 = m0.mean(axis=0), m1.mean(axis=0)
    b0 = np.zeros_like(blob)
    b1 = np.zeros_like(blob)
    d0 = np.linalg.norm(pts - c0, axis=1)
    d1 = np.linalg.norm(pts - c1, axis=1)
    for (x, y), s0 in zip(pts, d0 <= d1, strict=True):
        if s0:
            b0[int(y), int(x)] = True
        else:
            b1[int(y), int(x)] = True
    parts = [p for p in (b0, b1) if p.sum() >= MIN_BLOB_AREA]
    return parts if len(parts) == 2 else [blob]


def _blob_table_xy(blob, K, T_world_cam, plane_z, limit=400):
    ys, xs = np.where(blob)
    if len(xs) > limit:
        pick = np.linspace(0, len(xs) - 1, limit).astype(int)
        xs, ys = xs[pick], ys[pick]
    pts = []
    for u, v in zip(xs, ys, strict=True):
        xy = pixel_to_world_xy(float(u), float(v), K, T_world_cam, plane_z)
        if xy is not None:
            pts.append(xy)
    if len(pts) < 8:
        return None
    arr = np.array(pts)
    return float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))


def _fit_blob_both(blob, K, T_world_cam, table_z, shape, mid_z, valid=None, touches_arm=False):
    ys, xs = np.where(blob)
    if len(xs) < MIN_BLOB_AREA_ARM:
        return {"cube": None, "cylinder": None}
    min_iou = max(0.19, MIN_IOU - 0.06) if touches_arm else MIN_IOU
    u0, v0 = float(xs.mean()), float(ys.mean())
    xy0 = pixel_to_world_xy(u0, v0, K, T_world_cam, mid_z)
    if xy0 is None:
        return {"cube": None, "cylinder": None}
    x0, y0 = xy0

    def _cube_iou(x, y, yaw):
        full = _silhouette_mask(_model_points_cube((x, y), yaw, table_z), K, T_world_cam, shape)
        top = _silhouette_mask(_top_face_points_cube((x, y), yaw, table_z), K, T_world_cam, shape)
        return _combined_match_iou(full, top, blob, valid)

    def _cyl_iou(x, y):
        full = _silhouette_mask(_model_points_cylinder((x, y), table_z), K, T_world_cam, shape)
        top = _silhouette_mask(_top_face_points_cylinder((x, y), table_z), K, T_world_cam, shape)
        return _combined_match_iou(full, top, blob, valid)

    def score_cube(params):
        return -_cube_iou(params[0], params[1], params[2])

    def score_cyl(params):
        return -_cyl_iou(params[0], params[1])

    cube_best = (-1.0, x0, y0, 0.0)
    gx_lin = np.linspace(x0 - 0.035, x0 + 0.035, _GRID_N)
    gy_lin = np.linspace(y0 - 0.035, y0 + 0.035, _GRID_N)
    for yaw0 in np.linspace(0, math.pi / 2, _YAW_N, endpoint=False):
        for gx in gx_lin:
            for gy in gy_lin:
                iou = _cube_iou(gx, gy, yaw0)
                if iou > cube_best[0]:
                    cube_best = (iou, gx, gy, yaw0)
    res_cube = minimize(
        score_cube,
        (cube_best[1], cube_best[2], cube_best[3]),
        method="Powell",
        options={"maxiter": _CUBE_MAXITER},
    )
    cube_iou = -float(res_cube.fun)

    # Position from the full 3D silhouette only: the top-weighted fit and the blob median on the
    # top plane both pull the cube toward the camera nadir (lab 2026-11-27: about 1 cm).
    def score_cube_full(p):
        pts = _model_points_cube((p[0], p[1]), p[2], table_z)
        return -_iou(_silhouette_mask(pts, K, T_world_cam, shape), blob, valid)

    res_full = minimize(
        score_cube_full, res_cube.x, method="Powell", options={"maxiter": _CUBE_MAXITER}
    )
    cube_xy = (float(res_full.x[0]), float(res_full.x[1]))

    cyl_best = (-1.0, x0, y0)
    for gx in gx_lin:
        for gy in gy_lin:
            iou = _cyl_iou(gx, gy)
            if iou > cyl_best[0]:
                cyl_best = (iou, gx, gy)
    res_cyl = minimize(
        score_cyl, (cyl_best[1], cyl_best[2]), method="Powell", options={"maxiter": _CYL_MAXITER}
    )
    cyl_iou = -float(res_cyl.fun)
    cyl_xy = (float(res_cyl.x[0]), float(res_cyl.x[1]))
    cube_iou, cyl_iou = _shape_score(blob, cube_iou, cyl_iou)
    aspect = float(ys.max() - ys.min() + 1) / max(float(xs.max() - xs.min() + 1), 1.0)

    yaw = float(res_cube.x[2]) % (math.pi / 2)
    foot_cyl = _blob_table_xy(blob, K, T_world_cam, table_z + CYLINDER_FOOT_H) or cyl_xy
    base = {"raw_cube": float(cube_iou), "raw_cyl": float(cyl_iou), "aspect": aspect}
    cube_mask = _silhouette_mask(
        _model_points_cube((res_cube.x[0], res_cube.x[1]), res_cube.x[2], table_z),
        K,
        T_world_cam,
        shape,
    )
    cyl_mask = _silhouette_mask(_model_points_cylinder(cyl_xy, table_z), K, T_world_cam, shape)
    cube_aspect_err = abs(aspect - _mask_aspect(cube_mask))
    cyl_aspect_err = abs(aspect - _mask_aspect(cyl_mask))
    vis = valid if valid is not None else np.ones(shape, bool)
    area = float(len(xs))
    out = {"cube": None, "cylinder": None}
    if cube_iou > 0.05:
        out["cube"] = {
            **base,
            "fill": area / max(float((cube_mask & vis).sum()), 1.0),
            "aspect_err": cube_aspect_err,
            "kind": "cube",
            "xy": cube_xy,
            "yaw": yaw,
            "score": float(cube_iou),
            "min_iou": min_iou,
        }
    if cyl_iou > 0.05:
        out["cylinder"] = {
            **base,
            "fill": area / max(float((cyl_mask & vis).sum()), 1.0),
            "aspect_err": cyl_aspect_err,
            "kind": "cylinder",
            "xy": foot_cyl,
            "yaw": 0.0,
            "score": float(cyl_iou),
            "min_iou": min_iou,
        }
    return out


def _mask_aspect(mask) -> float:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 1.0
    return float(ys.max() - ys.min() + 1) / max(float(xs.max() - xs.min() + 1), 1.0)


ASPECT_WEIGHT = 0.8
SINGLE_CUBE_MARGIN = 0.05


def _pick_single_blob(dual):
    cube, cyl = dual.get("cube"), dual.get("cylinder")
    if cube is None and cyl is None:
        return None, None

    def ok(ent):
        return ent is not None and ent["score"] >= ent.get("min_iou", MIN_IOU)

    if cube is None:
        return None, cyl if ok(cyl) else None
    if cyl is None:
        return cube if ok(cube) else None, None
    cube_total = cube["raw_cube"] - ASPECT_WEIGHT * cube.get("aspect_err", 0.0)
    cyl_total = cyl["raw_cyl"] - ASPECT_WEIGHT * cyl.get("aspect_err", 0.0)
    # A lone object is a cube unless the cylinder fit is clearly better: far cubes look tall.
    if cube_total + SINGLE_CUBE_MARGIN >= cyl_total:
        return (cube if ok(cube) else None), None
    return None, (cyl if ok(cyl) else None)


def _assign_kind_score(d, kind):
    if d.get(kind) is None:
        return -1.0
    ent = d[kind]
    if kind == "cube":
        base = float(ent.get("raw_cube", ent.get("score", 0.0)))
    else:
        base = float(ent.get("raw_cyl", ent.get("score", 0.0)))
    base -= ASPECT_WEIGHT * float(ent.get("aspect_err", 0.0))
    return base


def _assign_two_blobs(dual_a, dual_b):
    s1 = _assign_kind_score(dual_a, "cube") + _assign_kind_score(dual_b, "cylinder")
    s2 = _assign_kind_score(dual_a, "cylinder") + _assign_kind_score(dual_b, "cube")
    if s1 < 0 and s2 < 0:
        return None, None
    if s2 > s1:
        cube = dual_b.get("cube")
        cyl = dual_a.get("cylinder")
    else:
        cube = dual_a.get("cube")
        cyl = dual_b.get("cylinder")
    out_cube = None
    out_cyl = None

    def fit_ok(ent):
        return ent is not None and ent["score"] >= ent.get("min_iou", MIN_IOU)

    if fit_ok(cube):
        out_cube = {k: cube[k] for k in ("kind", "xy", "yaw", "score")}
    if fit_ok(cyl):
        out_cyl = {k: cyl[k] for k in ("kind", "xy", "yaw", "score")}
    return out_cube, out_cyl


def _best_pair_assignment(blob_duals):
    n = len(blob_duals)
    best_cube, best_cyl = None, None
    best_sum = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            cube, cyl = _assign_two_blobs(blob_duals[i], blob_duals[j])
            if cube is None and cyl is None:
                continue
            s = (cube["score"] if cube else 0.0) + (cyl["score"] if cyl else 0.0)
            if s > best_sum:
                best_sum = s
                best_cube, best_cyl = cube, cyl
    return best_cube, best_cyl


def _reject_weak_pair(cube_fit, cyl_fit):
    if cube_fit is None or cyl_fit is None:
        return cube_fit, cyl_fit
    hi = max(cube_fit["score"], cyl_fit["score"])
    lo = min(cube_fit["score"], cyl_fit["score"])
    if lo < WEAK_KIND_SCORE or lo < hi - 0.11:
        if cube_fit["score"] >= cyl_fit["score"]:
            return cube_fit, None
        return None, cyl_fit
    return cube_fit, cyl_fit


def detect_cube_cylinder(img, cam, table_z, ignore_mask):
    h, w = img.shape[:2]
    shape = (h, w)
    valid = ~ignore_mask
    fg = colour_foreground(img, ignore_mask)
    x_like = x_like_dark(img)
    labels = ndimage.label(fg.astype(np.uint8))[0]
    blobs = []
    for label in range(1, labels.max() + 1):
        blob = labels == label
        touches_arm = bool(np.any(blob & ignore_mask))
        min_a = MIN_BLOB_AREA_ARM if touches_arm else MIN_BLOB_AREA
        if blob.sum() < min_a:
            continue
        ys0, xs0 = np.where(blob)
        wide = float(xs0.max() - xs0.min() + 1) > 80
        split = blob.sum() > 3200 and wide
        parts = _split_wide_blob(blob) if split else [blob]
        for part in parts:
            t_arm = bool(np.any(part & ignore_mask))
            min_p = MIN_BLOB_AREA_ARM if t_arm else MIN_BLOB_AREA
            if part.sum() < min_p:
                continue
            # Tinted X tape passes the colour test; it must never take the cube slot.
            if float(x_like[part].mean()) > X_LIKE_MAX_FRACTION:
                continue
            cy, cx = ndimage.center_of_mass(part)
            xy = pixel_to_world_xy(cx, cy, cam["K"], cam["T_world_cam"], table_z + CUBE_HALF)
            if xy is None or not (
                ARENA_X[0] <= xy[0] <= ARENA_X[1] and ARENA_Y[0] <= xy[1] <= ARENA_Y[1]
            ):
                continue
            if math.hypot(xy[0], xy[1]) < BASE_EXCLUSION_M:
                continue
            blobs.append(part)
    duals = [
        _fit_blob_both(
            blob,
            cam["K"],
            cam["T_world_cam"],
            table_z,
            shape,
            table_z + CUBE_HALF,
            valid=valid,
            touches_arm=bool(np.any(blob & ignore_mask)),
        )
        for blob in blobs
    ]
    # Cables and the blue base clamp next to the base read as objects; real task objects are
    # never closer than 13 cm to the base (task_gen sampling). Drop them before the cube/cylinder
    # assignment, otherwise a cable can take the cube slot and push the real cube to "cylinder".
    # Same for blobs far smaller than the visible model silhouette (cable bits, tinted X edges).
    for d in duals:
        for kind in ("cube", "cylinder"):
            ent = d.get(kind)
            if ent is None:
                continue
            if math.hypot(*ent["xy"]) < MIN_OBJECT_RADIUS_M or ent["fill"] < MIN_BLOB_FILL:
                d[kind] = None
    usable_idx = [
        i for i, d in enumerate(duals) if d.get("cube") is not None or d.get("cylinder") is not None
    ]

    cube_fit, cyl_fit = None, None
    if len(usable_idx) >= 2:
        cube_fit, cyl_fit = _best_pair_assignment([duals[i] for i in usable_idx])
    elif len(usable_idx) == 1:
        cube_fit, cyl_fit = _pick_single_blob(duals[usable_idx[0]])
    cube_fit, cyl_fit = _reject_weak_pair(cube_fit, cyl_fit)
    empty = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
    out_cube = empty.copy()
    out_cyl = empty.copy()
    if cube_fit:
        out_cube = {
            "present": True,
            "xy": cube_fit["xy"],
            "yaw": cube_fit["yaw"],
            "score": cube_fit["score"],
        }
    if cyl_fit:
        out_cyl = {"present": True, "xy": cyl_fit["xy"], "yaw": 0.0, "score": cyl_fit["score"]}
    return out_cube, out_cyl


def _x_bar_corners(xy, table_z, angle: float, hl=None, hw=None):
    z = table_z + 2.0 * X_BAR_THICK
    hl = X_BAR_HALF_L if hl is None else hl
    hw = X_BAR_HALF_W if hw is None else hw
    c, s = math.cos(angle), math.sin(angle)
    along = np.array([c, s]) * hl
    perp = np.array([-s, c]) * hw
    center = np.array(xy, float)
    pts = []
    for ax in (-1.0, 1.0):
        for py in (-1.0, 1.0):
            p = center + ax * along + py * perp
            pts.append([p[0], p[1], z])
    return pts


def _dilate_bool(mask, px=2):
    if px < 1:
        return mask
    k = 2 * px + 1
    return cv2.dilate(
        mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ).astype(bool)


def _x_template_mask(xy, table_z, K, T_world_cam, shape, dilate_px=3, hl=None, hw=None, yaw=0.0):
    # Two separate bars at yaw +-45 deg (yaw 0 = the sim marker), not their convex hull.
    mask = np.zeros(shape, bool)
    for angle in (yaw + math.pi / 4, yaw - math.pi / 4):
        pts = np.array(_x_bar_corners(xy, table_z, angle, hl, hw))
        mask |= _silhouette_mask(pts, K, T_world_cam, shape)
    return _dilate_bool(mask, dilate_px)


def _elongation(xs, ys) -> float:
    ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)))
    return math.sqrt(ev[1] / max(ev[0], 1e-6))


def _local_background(v):
    small = cv2.resize(v, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, 15)
    return cv2.resize(bg, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)


def x_like_dark(img):
    # Dark relative to the local table, any tint up to X_MAX_CHROMA: the black tape reads navy
    # at long range (lab2: chroma 10-12, table 3), coloured objects stay above 25.
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
    ratio = v.astype(float) / np.maximum(_local_background(v).astype(float), 1.0)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    return (ratio < X_DARK_RATIO) & (chroma < X_MAX_CHROMA)


def _fit_x_template(blob, valid, xy0, cam, table_z):
    # Fit position, yaw and bar size in a window around the blob (cheap masks).
    h, w = blob.shape
    ys, xs = np.where(blob)
    x0, y0 = max(0, int(xs.min()) - 30), max(0, int(ys.min()) - 30)
    x1, y1 = min(w, int(xs.max()) + 31), min(h, int(ys.max()) + 31)
    K = cam["K"].copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    T = cam["T_world_cam"]
    wshape = (y1 - y0, x1 - x0)
    ref, vref = blob[y0:y1, x0:x1], valid[y0:y1, x0:x1]

    def tmpl(p, hl=None, hw=None):
        return _x_template_mask((p[0], p[1]), table_z, K, T, wshape, hl=hl, hw=hw, yaw=p[2])

    yaws = np.linspace(-math.pi / 4, math.pi / 4, 6, endpoint=False)
    yaw0 = max(yaws, key=lambda a: _iou(tmpl((xy0[0], xy0[1], a)), ref, vref))
    best = None
    for scale_l, scale_w in X_SHAPE_SCALES:
        hl, hw = X_BAR_HALF_L * scale_l, X_BAR_HALF_W * scale_w
        start = np.array([xy0[0], xy0[1], yaw0])
        simplex = np.array([start, start + [0.008, 0, 0], start + [0, 0.008, 0], start])
        simplex[3, 2] += 0.2
        res = minimize(
            lambda p, hl=hl, hw=hw: -_iou(tmpl(p, hl, hw), ref, vref),
            start,
            method="Nelder-Mead",
            options={"maxiter": 90, "initial_simplex": simplex},
        )
        if best is None or res.fun < best[0].fun:
            best = (res, hl, hw)
    res, hl, hw = best
    area = int(tmpl(res.x, hl, hw).sum())
    return -float(res.fun), (float(res.x[0]), float(res.x[1])), float(res.x[2]), area


def detect_x(img, cam, table_z, ignore_mask, arm=None):
    valid = ~ignore_mask
    dark = x_like_dark(img) & valid
    # Group pieces split by the glare where the two tape strips overlap.
    labels = ndimage.label(_dilate_bool(dark, X_GAP_PX).astype(np.uint8))[0]
    arm_near = _dilate_bool(arm, X_ARM_CLEARANCE_PX) if arm is not None else None
    best = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
    for label in range(1, labels.max() + 1):
        blob = (labels == label) & dark
        area = int(blob.sum())
        if area < MIN_X_AREA or area > MAX_X_AREA:
            continue
        if arm_near is not None and np.any(blob & arm_near):
            continue
        ys, xs = np.where(blob)
        if _elongation(xs, ys) > MAX_X_ELONGATION:
            continue
        bh = float(ys.max() - ys.min() + 1)
        bw = float(xs.max() - xs.min() + 1)
        if bh < 6 or bw < 6:
            continue
        aspect = bh / max(bw, 1.0)
        if aspect < 0.55 or aspect > 1.9:
            continue
        # Two crossing bars leave empty corners; a shaded cube face or the PCB is solid.
        hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
        if area / max(cv2.contourArea(hull), 1.0) > X_MAX_SOLIDITY:
            continue
        cy, cx = float(ys.mean()), float(xs.mean())
        xy0 = pixel_to_world_xy(cx, cy, cam["K"], cam["T_world_cam"], table_z)
        if xy0 is None:
            continue
        if not (ARENA_X[0] <= xy0[0] <= ARENA_X[1] and ARENA_Y[0] <= xy0[1] <= ARENA_Y[1]):
            continue
        score, (fx, fy), yaw, tmpl_area = _fit_x_template(blob, valid, xy0, cam, table_z)
        if score < MIN_X_SCORE or score < MIN_X_TEMPLATE_IOU:
            continue
        if tmpl_area < 40 or tmpl_area > 3000:
            continue
        if abs(area - tmpl_area) > 0.5 * max(tmpl_area, area) + 100:
            continue
        if math.hypot(fx, fy) < BASE_EXCLUSION_M:
            continue
        if math.hypot(fx - xy0[0], fy - xy0[1]) > 0.09:
            continue
        if score > best["score"]:
            best = {"present": True, "xy": (fx, fy), "yaw": yaw, "score": score}
    return best


def drop_cube_on_x(cube, x_xy, min_dist=None) -> bool:
    # Lab 2026-12-01 run 20261201_181010 try 2: the re-detect put the cube 5 mm from the X tape.
    min_dist = CUBE_X_MIN_DIST_M if min_dist is None else min_dist
    if not cube["present"]:
        return False
    if math.hypot(cube["xy"][0] - x_xy[0], cube["xy"][1] - x_xy[1]) >= min_dist:
        return False
    cube["present"] = False
    cube["xy"] = (0.0, 0.0)
    cube["yaw"] = 0.0
    cube["score"] = 0.0
    return True


def detect_scene(img, cam, twin, joints_deg, table_z):
    if img.shape[1] != cam["size"][0] or img.shape[0] != cam["size"][1]:
        img = cv2.resize(img, cam["size"])
    ignore = ignore_mask(twin, joints_deg, cam, table_z)
    cube, cylinder = detect_cube_cylinder(img, cam, table_z, ignore)
    x_arm = arm_mask(twin, joints_deg, cam, grow_px=ARM_MASK_GROW_X)
    x_ignore = x_arm | ~arena_mask(cam, table_z, (img.shape[0], img.shape[1]))
    x = detect_x(img, cam, table_z, x_ignore, arm=x_arm)
    # Cables and the blue base clamp next to the base read as a cylinder; real task objects
    # are never closer than 13 cm to the base (task_gen sampling).
    for item in (cube, cylinder):
        if item["present"] and math.hypot(*item["xy"]) < MIN_OBJECT_RADIUS_M:
            item["present"] = False
    # Lab 2026-11-27: gripper-tip touches put the cube about 1 cm further from the camera
    # nadir than the silhouette fit (2 positions, 0.9 and 1.25 cm); the flat X agrees to 0.2 cm.
    if cube["present"] and CUBE_RADIAL_BIAS_M:
        nadir = cam["T_world_cam"][:2, 3]
        d = np.asarray(cube["xy"], float) - nadir
        n = float(np.hypot(*d))
        if n > 1e-6:
            cube["xy"] = tuple(float(v) for v in cube["xy"] + d / n * CUBE_RADIAL_BIAS_M)
    return {"cube": cube, "cylinder": cylinder, "x": x}


def to_layout(det) -> TaskLayout | None:
    if not det["x"]["present"]:
        return None
    return TaskLayout(
        cube_xy=det["cube"]["xy"],
        cube_yaw=det["cube"]["yaw"] if det["cube"]["present"] else 0.0,
        cylinder_xy=det["cylinder"]["xy"],
        x_xy=det["x"]["xy"],
        cube_present=bool(det["cube"]["present"]),
        cylinder_present=bool(det["cylinder"]["present"]),
    )


def overlay(img, det, cam, table_z=0.0091):
    out = img.copy()
    h, w = out.shape[:2]
    K, T = cam["K"], cam["T_world_cam"]
    for name, colour in (("cube", (0, 0, 255)), ("cylinder", (255, 128, 0)), ("x", (0, 255, 0))):
        item = det[name]
        if not item.get("present"):
            continue
        if name == "cube":
            pts3 = _model_points_cube(item["xy"], item["yaw"], table_z)
        elif name == "cylinder":
            pts3 = _model_points_cylinder(item["xy"], table_z)
        else:
            pts3 = None
            mask = _x_template_mask(item["xy"], table_z, K, T, (h, w), yaw=item.get("yaw", 0.0))
            ys, xs = np.where(mask)
            if len(xs):
                pts3 = np.array([[item["xy"][0], item["xy"][1], table_z]])
        if pts3 is not None and name != "x":
            mask = _silhouette_mask(pts3, K, T, (h, w))
            out[mask] = (0.6 * out[mask] + 0.4 * np.array(colour)).astype(np.uint8)
        elif name == "x":
            out[mask] = (0.5 * out[mask] + 0.5 * np.array(colour)).astype(np.uint8)
        pix = world_to_pixel(item["xy"], table_z, K, T)
        if pix:
            cv2.circle(out, (int(pix[0]), int(pix[1])), 4, colour, -1, cv2.LINE_AA)
            cv2.putText(
                out,
                name,
                (int(pix[0]) + 6, int(pix[1]) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colour,
                1,
                cv2.LINE_AA,
            )
    return out


def detect_from_frames(images, cam, twin, joints_deg, table_z):
    dets = [detect_scene(im, cam, twin, joints_deg, table_z) for im in images]
    return _median_detections(dets)


def _median_detections(dets):
    out = {}
    for key in ("cube", "cylinder", "x"):
        present = sum(1 for d in dets if d[key]["present"]) > len(dets) // 2
        xs = [d[key]["xy"][0] for d in dets if d[key]["present"]]
        ys = [d[key]["xy"][1] for d in dets if d[key]["present"]]
        scores = [d[key]["score"] for d in dets if d[key]["present"]]
        yaw = [d[key].get("yaw", 0.0) for d in dets if d[key]["present"]]
        if present and xs:
            entry = {
                "present": True,
                "xy": (float(np.median(xs)), float(np.median(ys))),
                "score": float(np.median(scores)),
            }
            if key in ("cube", "x"):
                entry["yaw"] = float(np.median(yaw))
            else:
                entry["yaw"] = 0.0
        else:
            entry = {"present": False, "xy": (0.0, 0.0), "yaw": 0.0, "score": 0.0}
        out[key] = entry
    return out


def layout_to_objects_yaml(layout: TaskLayout, path):
    data = {"x": {"xy": [round(layout.x_xy[0], 4), round(layout.x_xy[1], 4)]}}
    if layout.cube_present:
        data["cube"] = {
            "xy": [round(layout.cube_xy[0], 4), round(layout.cube_xy[1], 4)],
            "yaw_deg": round(math.degrees(layout.cube_yaw) % 90.0, 2),
        }
    if layout.cylinder_present:
        data["cylinder"] = {
            "xy": [round(layout.cylinder_xy[0], 4), round(layout.cylinder_xy[1], 4)],
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def home_joints_dict(twin) -> dict:
    named = dict(zip(JOINTS, HOME_CTRL, strict=True))
    return twin.to_real_deg(named)


def pinhole_camera_attrs(cam):
    w, h = cam["size"]
    fx, fy = float(cam["K"][0, 0]), float(cam["K"][1, 1])
    cx, cy = float(cam["K"][0, 2]), float(cam["K"][1, 2])
    ppx, ppy = w * 0.5 - cx, h * 0.5 - cy + 3.0
    return {
        "resolution": f"{w} {h}",
        "sensorsize": f"{SENSOR_MM[0]} {SENSOR_MM[1]}",
        "focalpixel": f"{fx:.6f} {fy:.6f}",
        "principalpixel": f"{ppx:.6f} {ppy:.6f}",
    }


def mujoco_top_cam_pose(cam):
    T_body = cam["T_world_cam"] @ invert(MJ_TO_CV_CAMERA)
    pos = T_body[:3, 3]
    R = T_body[:3, :3]
    xax, yax = R[:, 0], R[:, 1]
    return pos, xax, yax


def _render_extras_xml(cam, rng):
    pos, xax, yax = mujoco_top_cam_pose(cam)
    attrs = pinhole_camera_attrs(cam)
    az = float(rng.uniform(0.0, 2 * math.pi))
    el = float(rng.uniform(0.35, 0.9))
    lp = np.array(
        [
            0.55 * math.cos(az) * math.cos(el),
            0.55 * math.sin(az) * math.cos(el),
            0.55 * math.sin(el),
        ]
    )
    ld = -lp / max(np.linalg.norm(lp), 1e-6)
    kd = float(rng.uniform(0.2, 0.4))
    return (
        f'    <light name="key" pos="{lp[0]:.4f} {lp[1]:.4f} {lp[2]:.4f}" '
        f'dir="{ld[0]:.4f} {ld[1]:.4f} {ld[2]:.4f}" directional="true" '
        f'diffuse="{kd:.3f} {kd:.3f} {kd:.3f}" castshadow="false"/>\n'
        f'    <light name="fill" pos="0.35 -0.15 0.9" dir="-0.35 0.15 -0.9" '
        f'directional="true" diffuse="0.1 0.1 0.1" castshadow="false"/>\n'
        f'    <body name="top_cam_body" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
        f'xyaxes="{xax[0]:.6f} {xax[1]:.6f} {xax[2]:.6f} '
        f'{yax[0]:.6f} {yax[1]:.6f} {yax[2]:.6f}">\n'
        f'      <camera name="top_render" mode="fixed" resolution="{attrs["resolution"]}" '
        f'sensorsize="{attrs["sensorsize"]}" focalpixel="{attrs["focalpixel"]}" '
        f'principalpixel="{attrs["principalpixel"]}"/>\n'
        f"    </body>"
    )


def load_render_model(layout: TaskLayout, cam, rng, table_z=None):
    robot_xml = resolve_path(load_config()["twin"]["model_path"])
    tmp = robot_xml.parent / f"_perception_render_{os.getpid()}.xml"
    scene = build_task_scene_xml(layout)
    if table_z is not None:
        scene = scene.replace(f'pos="0 0 {layout.table_z:.4f}"', f'pos="0 0 {table_z:.4f}"', 1)
    scene = scene.replace(
        '<light pos="0 0 2" dir="0 0 -1" directional="true"/>',
        '<light name="head" pos="0 0 2" dir="0 0 -1" directional="true" '
        'diffuse="0.2 0.2 0.2" castshadow="false"/>',
    )
    scene = scene.replace(
        "<worldbody>",
        '<visual><headlight ambient="0.5 0.5 0.5" diffuse="0.15 0.15 0.15" specular="0 0 0"/>'
        "</visual>\n  <worldbody>",
        1,
    )
    extras = _render_extras_xml(cam, rng)
    scene = scene.replace("</worldbody>", extras + "\n  </worldbody>")
    tmp.write_text(scene)
    model = mujoco.MjModel.from_xml_path(str(tmp))
    data = mujoco.MjData(model)
    return model, data, tmp


def render_layout_image(layout: TaskLayout, cam, table_z, seed=0, noise=True):
    rng = np.random.default_rng(seed)
    h, w = cam["size"][1], cam["size"][0]
    model, data, _ = load_render_model(layout, cam, rng, table_z=table_z)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top_render")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=h, width=w)
    renderer.update_scene(data, camera=cid)
    bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    renderer.close()
    if noise:
        bright = float(rng.uniform(0.85, 1.15))
        bgr = np.clip(bgr.astype(float) * bright, 0, 255)
        bgr += rng.normal(0, 3.0, bgr.shape)
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return bgr


def _green_blob_centroid(bgr):
    g = bgr[..., 1].astype(np.float32)
    r = bgr[..., 2].astype(np.float32)
    b = bgr[..., 0].astype(np.float32)
    mask = (g > 105) & (g > r + 22) & (g > b + 22)
    ys, xs = np.where(mask)
    if len(xs) < 12:
        return None
    return float(np.median(xs)), float(np.median(ys))


def verify_camera_projection(cam, table_z, seed=99):
    layout = TaskLayout(
        cube_present=True,
        cylinder_present=False,
        cube_xy=(0.32, 0.14),
        cube_rgb=(0.12, 0.92, 0.18),
    )
    img = render_layout_image(layout, cam, table_z, seed=seed, noise=False)
    g = img[..., 1].astype(np.float32)
    r = img[..., 2].astype(np.float32)
    b = img[..., 0].astype(np.float32)
    mask = (g > 105) & (g > r + 22) & (g > b + 22)
    if mask.sum() < 40:
        return float("inf")
    errs = []
    h, w = img.shape[:2]
    for p in _box_corners_xy(layout.cube_xy, 0.0):
        pix = world_to_pixel(tuple(p), table_z + CUBE_SIDE, cam["K"], cam["T_world_cam"])
        if pix is None:
            return float("inf")
        u, v = int(round(pix[0])), int(round(pix[1]))
        patch = mask[max(0, v - 10) : v + 11, max(0, u - 10) : u + 11]
        ys, xs = np.where(patch)
        if len(xs) < 4:
            return float("inf")
        gx = max(0, u - 10) + float(np.median(xs))
        gy = max(0, v - 10) + float(np.median(ys))
        errs.append(math.hypot(gx - pix[0], gy - pix[1]))
    return float(max(errs))


def load_scan_top_frames(scan_dir, n=15):
    scan_dir = Path(scan_dir)
    lines = scan_dir.joinpath("frames.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines if "top" in json.loads(line).get("images", {})]
    if not entries:
        return []
    idx = np.linspace(0, len(entries) - 1, min(n, len(entries))).astype(int)
    out = []
    for i in idx:
        e = entries[int(i)]
        path = scan_dir / e["images"]["top"]["path"]
        out.append((cv2.imread(str(path)), e["joints_deg"]))
    return out


LABEL_TO_KIND = {
    "zielony": "cube",
    "czerwony": "cube",
    "drewniany": "cube",
    "niebieski": "cylinder",
}


def touch_xy(entry):
    return float(entry["xyz_m"][0]), float(entry["xyz_m"][1])


_VISIBLE_RAY_CACHE = None


def _visible_ray_model():
    global _VISIBLE_RAY_CACHE
    if _VISIBLE_RAY_CACHE is None:
        from robotics.envs.so101.task_env import TaskEnv

        env = TaskEnv()
        env.reset(TaskLayout(cube_present=False, cylinder_present=False))
        _VISIBLE_RAY_CACHE = (env.model, env.data)
    return _VISIBLE_RAY_CACHE


def layout_visible(layout: TaskLayout, cam, table_z, margin_m=0.012) -> bool:
    model, data = _visible_ray_model()
    cam_pos = cam["T_world_cam"][:3, 3]
    t_cw = np.linalg.inv(cam["T_world_cam"])
    K = cam["K"]
    geom_id = np.zeros(1, dtype=np.int32)

    def visible(x, y, z):
        for dx, dy in ((0, 0), (margin_m, 0), (-margin_m, 0), (0, margin_m), (0, -margin_m)):
            point = np.array([x + dx, y + dy, z])
            pc = t_cw[:3, :3] @ point + t_cw[:3, 3]
            u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
            v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
            if not (15 < u < cam["size"][0] - 15 and 15 < v < cam["size"][1] - 15):
                return False
            vec = point - cam_pos
            dist = float(np.linalg.norm(vec))
            hit = mujoco.mj_ray(model, data, cam_pos, vec / dist, None, 1, -1, geom_id)
            if 0 <= hit <= dist - 0.004:
                return False
        return True

    ok = visible(*layout.x_xy, table_z + 0.0005)
    if layout.cube_present:
        ok = ok and visible(*layout.cube_xy, table_z + 0.03)
    if layout.cylinder_present:
        ok = ok and visible(*layout.cylinder_xy, table_z + 0.069)
    return bool(ok)
