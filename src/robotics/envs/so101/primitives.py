"""Hull objects -> primitives: table plane from touches, shape (box or cylinder) by silhouette
fit, colour from the wrist images, snapping to the known ruler-measured primitives."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from robotics.envs.so101.recon import Box

MIN_DEPTH_M = 0.08
SHAPE_VIEWS = 80
MIN_SHAPE_VIEWS = 5  # fewer usable frames: no verdict, stays a box
SHIFT_PX = 6
ROI_MARGIN_PX = 10
MAX_UNKNOWN_FRAC = 0.05
BOX_SIDES_M = (0.024, 0.028, 0.032, 0.036, 0.040)
BOX_YAWS_DEG = (0, 15, 30, 45, 60, 75)
CYLINDER_RADII_M = (0.011, 0.013, 0.015, 0.017, 0.019)
CYLINDER_PREFERENCE = 0.005  # box family has more free parameters, so a cylinder wins on a tie


def load_known(path) -> list[dict]:
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else None
    known = []
    if data and "cube" in data:
        side = data["cube"]["size_cm"][0] / 100
        known.append({"name": "cube", "shape": "box", "side_m": side, "height_m": side})
    if data and "cylinder" in data:
        cyl = data["cylinder"]
        known.append(
            {
                "name": "cylinder",
                "shape": "cylinder",
                "side_m": cyl["diameter_cm"] / 100,
                "height_m": cyl["height_cm"] / 100,
            }
        )
    return known


def plane_from_touches(truth: list[dict], known_height_m: dict, min_touches: int = 2):
    # Tip z on top of an object of known height = table plane + that height.
    planes = [
        t["xyz_m"][2] - known_height_m[t["label"]] for t in truth if t["label"] in known_height_m
    ]
    return float(np.median(planes)) if len(planes) >= min_touches else None


def _project(points, view):
    T = np.linalg.inv(view.T_world_cam)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    pts, _ = cv2.projectPoints(
        points.reshape(-1, 1, 3), rvec, T[:3, 3], view.intr["K"], view.intr["dist"]
    )
    depth = points @ T[2, :3] + T[2, 3]
    return pts.reshape(-1, 2), depth


def _yaw_rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _box_points(center_xy, sides, yaw, z0, z1):
    half = np.array([[x, y] for x in (-1, 1) for y in (-1, 1)]) * np.asarray(sides) / 2
    xy = half @ _yaw_rot(yaw).T + center_xy
    return np.array([[*p, z] for p in xy for z in (z0, z1)])


def _cylinder_points(center_xy, radius, z0, z1, n=16):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = center_xy + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return np.array([[*p, z] for p in xy for z in (z0, z1)])


def _mask(points, view, origin, size):
    uv, _ = _project(points, view)
    hull = cv2.convexHull(np.round(uv - origin).astype(np.int32))
    mask = np.zeros(size, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(bool)


def _roi(box, view):
    # Window around the object, from a generous cylinder; None when unusable in this view.
    c = box.center
    pts = _cylinder_points(c[:2], 0.03, c[2] - box.half_size[2], c[2] + box.half_size[2])
    uv, depth = _project(pts, view)
    if depth.min() < MIN_DEPTH_M:
        return None
    w, h = view.intr["image_size"]
    lo = np.floor(uv.min(axis=0)).astype(int) - ROI_MARGIN_PX
    hi = np.ceil(uv.max(axis=0)).astype(int) + ROI_MARGIN_PX
    inner_lo, inner_hi = lo + ROI_MARGIN_PX, hi - ROI_MARGIN_PX
    if (inner_lo < 0).any() or inner_hi[0] >= w or inner_hi[1] >= h:
        return None  # the object itself must be fully in the image
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [w - 1, h - 1])
    if view.unknown[lo[1] : hi[1], lo[0] : hi[0]].mean() > MAX_UNKNOWN_FRAC:
        return None
    return lo, hi


def _wrist_views(views, count):
    wrist = [v for v in views if v.camera == "wrist"]
    pick = np.linspace(0, len(wrist) - 1, min(count, len(wrist))).astype(int)
    return [wrist[i] for i in dict.fromkeys(pick)] if wrist else []


def fit_shape(box: Box, views) -> dict:
    # Best box (side, side, yaw) and best cylinder (radius) by mean silhouette IoU on the wrist
    # frames, centre and height from the hull.
    z0, z1 = box.center[2] - box.half_size[2], box.center[2] + box.half_size[2]
    candidates = {"box": [], "cylinder": []}
    for w in BOX_SIDES_M:
        for h in BOX_SIDES_M:
            for yaw in BOX_YAWS_DEG:
                candidates["box"].append(
                    ((w, h, yaw), _box_points(box.center[:2], (w, h), np.radians(yaw), z0, z1))
                )
    for r in CYLINDER_RADII_M:
        candidates["cylinder"].append((r, _cylinder_points(box.center[:2], r, z0, z1)))
    scores = {k: np.zeros(len(v)) for k, v in candidates.items()}
    used = 0
    for view in _wrist_views(views, SHAPE_VIEWS):
        roi = _roi(box, view)
        if roi is None:
            continue
        (x0, y0), (x1, y1) = roi
        fg = view.fg[y0:y1, x0:x1]
        fg_area = float(fg.sum())
        padded = cv2.copyMakeBorder(
            fg.astype(np.float32), SHIFT_PX, SHIFT_PX, SHIFT_PX, SHIFT_PX, cv2.BORDER_CONSTANT
        )
        for kind, items in candidates.items():
            for k, (_, pts) in enumerate(items):
                mask = _mask(pts, view, np.array([x0, y0]), fg.shape).astype(np.float32)
                # Best IoU over small image shifts: pose error should not decide the shape.
                inter = cv2.matchTemplate(padded, mask, cv2.TM_CCORR)
                union = mask.sum() + fg_area - inter
                scores[kind][k] += float((inter / np.maximum(union, 1)).max())
        used += 1
    if used < MIN_SHAPE_VIEWS:
        return {"shape": "box", "views": used}
    best = {k: int(np.argmax(s)) for k, s in scores.items()}
    iou = {k: float(scores[k][best[k]] / used) for k in scores}
    shape = "cylinder" if iou["cylinder"] + CYLINDER_PREFERENCE >= iou["box"] else "box"
    return {
        "shape": shape,
        "radius_m": candidates["cylinder"][best["cylinder"]][0],
        "iou_box": round(iou["box"], 3),
        "iou_cylinder": round(iou["cylinder"], 3),
        "views": used,
    }


def classify_shapes(boxes: list[Box], info: list[dict], views) -> list[Box]:
    out = []
    for box, extra in zip(boxes, info, strict=True):
        fit = fit_shape(box, views)
        extra.update({k: v for k, v in fit.items() if k.startswith("iou") or k == "views"})
        extra["round"] = fit["shape"] == "cylinder"
        if fit["shape"] == "cylinder":
            r = fit["radius_m"]
            box = replace(box, shape="cylinder", half_size=np.array([r, r, box.half_size[2]]))
        out.append(box)
    return out


def estimate_colors(boxes: list[Box], views) -> list[Box]:
    # Median colour of foreground wrist pixels on the object's top face (3x3 samples).
    samples = []
    for box in boxes:
        radius = 0.3 * 2 * min(box.half_size[:2])
        offsets = np.array([[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]) * radius / 2
        xy = box.center[:2] + offsets @ _yaw_rot(box.yaw).T
        z = box.center[2] + box.half_size[2] - 0.003
        samples.append(np.column_stack([xy, np.full(len(xy), z)]))
    pixels = [[] for _ in boxes]
    for view in views:
        if view.camera != "wrist" or view.path is None:
            continue
        image = None
        for k, pts in enumerate(samples):
            uv, depth = _project(pts, view)
            h, w = view.fg.shape
            if depth.min() < MIN_DEPTH_M:
                continue
            for u, v in np.round(uv).astype(int):
                if not (0 <= u < w and 0 <= v < h):
                    continue
                if view.fg[v, u] and not view.unknown[v, u]:
                    image = cv2.imread(str(view.path)) if image is None else image
                    pixels[k].append(image[v, u])
    out = []
    for box, px in zip(boxes, pixels, strict=True):
        if px:
            bgr = np.median(np.array(px, float), axis=0)
            box = replace(box, rgb=tuple(round(float(c) / 255, 3) for c in bgr[::-1]))
        out.append(box)
    return out


def snap_to_known(boxes: list[Box], info: list[dict], known: list[dict], table_z: float, tol=0.3):
    # Nearest known primitive by the mean footprint side and the height; keeps the measured
    # centre xy and yaw, the object stands on the table plane. The raw size stays in info.
    out = []
    for box, extra in zip(boxes, info, strict=True):
        w, h, height = (float(2 * v) for v in box.half_size)
        extra["raw_size_m"] = [round(w, 4), round(h, 4), round(height, 4)]
        side = float(np.sqrt(w * h))
        costs = [
            max(abs(side - k["side_m"]) / k["side_m"], abs(height - k["height_m"]) / k["height_m"])
            for k in known
        ]
        best = int(np.argmin(costs)) if costs else None
        if best is None or costs[best] > tol:
            extra["snapped"] = None
            out.append(box)
            continue
        k = known[best]
        half = np.array([k["side_m"] / 2, k["side_m"] / 2, k["height_m"] / 2])
        center = np.array([box.center[0], box.center[1], table_z + k["height_m"] / 2])
        extra["snapped"] = k["name"]
        extra["round"] = k["shape"] == "cylinder"
        out.append(replace(box, shape=k["shape"], half_size=half, center=center))
    return out
