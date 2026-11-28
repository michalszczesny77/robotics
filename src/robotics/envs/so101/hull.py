"""Silhouette visual hull: foreground masks (colour vs table) from every view, known camera poses,
voxels above the table kept by robust voting (tolerant to pose and timing errors). Output boxes
follow recon.Box. Views from one side leave depth ambiguity: footprints come out elongated along
the viewing direction, heights and positions stay good.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from robotics.envs.so101.calibration import load_extrinsics
from robotics.envs.so101.recon import Box, load_scan, match_report

# Fixed polygon of the gripper jaws in every wrist image (the gripper joint is constant).
JAW_POLYGON = [
    (40, 480), (80, 405), (140, 355), (215, 300), (285, 215), (305, 205), (330, 215), (350, 228),
    (410, 285), (480, 345), (545, 350), (610, 400), (640, 440), (640, 480),
]  # fmt: skip
GRID_X = (0.12, 0.50)
GRID_Y = (-0.25, 0.25)
GRID_Z_M = 0.15
VOXEL_M = 0.004
BASE_EXCLUSION_M = 0.12
MIN_RANGE_M = 0.08
MAX_RANGE_M = 0.6
MIN_WRIST_VIEWS = 10  # objects at the edge of the scan are seen by few wrist frames
MAX_OBJECT_HEIGHT_M = 0.12  # taller blobs are clutter at the image edge, not scene objects
KNOWN_HEIGHT_M = {  # ruler measurements, by touch label (outputs/scans/objects_dimensions.yaml)
    "zielony": 0.03, "czerwony": 0.03, "drewniany": 0.03, "niebieski": 0.06, "wieza": 0.09,
}  # fmt: skip


@dataclass
class View:
    camera: str
    T_world_cam: np.ndarray
    intr: dict
    fg: np.ndarray
    unknown: np.ndarray
    weight: float
    to_fg: np.ndarray
    path: Path | None = None


def jaw_mask(size: tuple[int, int], pad_px: int = 8) -> np.ndarray:
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, [np.array(JAW_POLYGON, np.int32)], 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
    return cv2.dilate(mask, kernel).astype(bool)


def to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)


def table_mask(bgr: np.ndarray, unknown: np.ndarray, chroma_thresh: float, fg_grow_px: int):
    # Foreground = chroma far from the image's own table chroma. Shadows keep the table chroma
    # (only darker), so they stay background. Returns (foreground, unknown_or_dark).
    lab = to_lab(bgr)
    valid = ~unknown
    ab = lab[..., 1:] - 128.0
    ref = np.median(ab[valid], axis=0)
    dist = np.hypot(ab[..., 0] - ref[0], ab[..., 1] - ref[1])
    fg = ((dist > chroma_thresh) & valid).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if fg_grow_px:
        k = 2 * fg_grow_px + 1
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dark = lab[..., 0] < 0.25 * np.median(lab[..., 0][valid])
    return fg.astype(bool), unknown | dark


def static_camera_unknown(paths: list, thresh: float = 14.0):
    # Static camera: pixels where the arm or a hand moved differ from the temporal median.
    labs = np.stack([to_lab(cv2.imread(str(p))) for p in paths])
    diffs = np.linalg.norm(labs - np.median(labs, axis=0), axis=-1) > thresh
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return [cv2.dilate(d.astype(np.uint8), kernel).astype(bool) for d in diffs]


def steadiest(frames: list, keep_frac: float, lever_m: float = 0.15):
    # Motion blur and camera/pose time offset both grow with speed: keep the slowest frames.
    if len(frames) < 5 or keep_frac >= 1:
        return frames
    T = np.stack([f["T_world_cam"] for f in frames])
    step = np.zeros(len(T))
    dp = np.linalg.norm(T[2:, :3, 3] - T[:-2, :3, 3], axis=1)
    R = np.einsum("nij,nik->njk", T[:-2, :3, :3], T[2:, :3, :3])
    angle = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1))
    step[1:-1] = dp + lever_m * angle
    step[0], step[-1] = step[1], step[-2]
    keep = step <= np.quantile(step, keep_frac)
    return [f for f, k in zip(frames, keep, strict=True) if k]


def load_views(
    scan_dir,
    cameras=("wrist", "top"),
    every: int = 1,
    max_views: int = 150,
    top_views: int = 40,
    still_frac: float = 0.4,
    chroma_thresh: float = 9.0,
    fg_grow_px: int = 1,
    top_weight: float = 1.0,
    debug=None,
):
    views = []
    for camera in cameras:
        intr, frames = load_scan(scan_dir, camera)
        extr = load_extrinsics(Path(scan_dir) / "calib" / f"{camera}_extrinsics.yaml")
        if extr["parent"] == "world":
            for frame in frames:
                frame["T_world_cam"] = extr["T_parent_camera"]
        frames = [f for f in frames[::every] if np.isfinite(f["T_world_cam"]).all()]
        if camera == "wrist":
            frames = steadiest(frames, still_frac)
        limit = max_views if camera == "wrist" else top_views
        if len(frames) > limit:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, limit).astype(int)]
        if not frames:
            continue
        if camera == "wrist":
            unknowns = [jaw_mask(intr["image_size"])] * len(frames)
            weight = 1.0
        else:
            unknowns = static_camera_unknown([f["path"] for f in frames])
            weight = top_weight * max_views / len(frames) / 2
        for k, (frame, unknown) in enumerate(zip(frames, unknowns, strict=True)):
            bgr = cv2.imread(str(frame["path"]))
            fg, unknown = table_mask(bgr, unknown, chroma_thresh, fg_grow_px)
            to_fg = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 3)
            views.append(
                View(camera, frame["T_world_cam"], intr, fg, unknown, weight, to_fg, frame["path"])
            )
            if debug is not None:
                debug(camera, k, bgr, fg, unknown)
    return views


def make_grid(table_z: float, voxel_m: float = VOXEL_M):
    xs = np.arange(GRID_X[0], GRID_X[1], voxel_m) + voxel_m / 2
    ys = np.arange(GRID_Y[0], GRID_Y[1], voxel_m) + voxel_m / 2
    zs = table_z + np.arange(1.5 * voxel_m, GRID_Z_M, voxel_m)
    return xs, ys, zs


def grid_points(table_z: float):
    xs, ys, zs = make_grid(table_z)
    points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    return points.reshape(-1, 3), points.shape[:3]


def project(points_world: np.ndarray, view: View):
    T = np.linalg.inv(view.T_world_cam)
    with np.errstate(all="ignore"):  # macOS Accelerate sets spurious flags on valid input
        pts = points_world @ T[:3, :3].T + T[:3, 3]
    depth = np.linalg.norm(pts, axis=1)
    ok = (pts[:, 2] > MIN_RANGE_M) & (depth < MAX_RANGE_M) & (pts[:, 2] > 0.35 * depth)
    uv = np.full((len(pts), 2), -1, np.int32)
    if ok.any():
        proj, _ = cv2.projectPoints(
            pts[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), view.intr["K"], view.intr["dist"]
        )
        uv[ok] = np.round(proj.reshape(-1, 2)).astype(np.int32)
    w, h = view.intr["image_size"]
    inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv, inside, pts[:, 2]


def vote(views: list[View], grid: np.ndarray, tol_m: float = 0.004):
    seen = np.zeros(len(grid))
    bg = np.zeros(len(grid))
    fg = np.zeros(len(grid))
    wrist_seen = np.zeros(len(grid))
    for view in views:
        uv, inside, depth = project(grid, view)
        idx = np.flatnonzero(inside)
        u, v = uv[idx, 0], uv[idx, 1]
        known = ~view.unknown[v, u]
        idx, u, v = idx[known], u[known], v[known]
        seen[idx] += view.weight
        if view.camera == "wrist":
            wrist_seen[idx] += 1
        # Background only if farther than the pose tolerance from any foreground pixel.
        far = view.to_fg[v, u] > tol_m * view.intr["K"][0, 0] / depth[idx]
        bg[idx[far]] += view.weight
        fg[idx[view.fg[v, u]]] += view.weight
    return {"seen": seen, "bg": bg, "fg": fg, "wrist_seen": wrist_seen}


def occupancy(
    votes: dict, shape, max_bg_frac=0.15, min_fg_frac=0.8, min_views: float = MIN_WRIST_VIEWS
):
    seen = np.maximum(votes["seen"], 1e-9)
    keep = (votes["wrist_seen"] >= min_views) & (votes["bg"] / seen <= max_bg_frac)
    keep &= votes["fg"] / seen >= min_fg_frac
    return keep.reshape(shape)


def components_to_boxes(
    occ, table_z: float, voxel_m: float = VOXEL_M, min_voxels: int = 30, shrink_m: float = 0.004
):
    xs, ys, zs = make_grid(table_z, voxel_m)
    # The pose tolerance inflates every footprint by about shrink_m; take it back (not the top).
    r = int(round(shrink_m / voxel_m))
    if r:
        cross = ndimage.generate_binary_structure(3, 1)
        cross[0], cross[2] = False, False
        occ = ndimage.binary_erosion(occ, cross, r, border_value=1)
    # Closing keeps a stacked object (tower) in one piece.
    merged = ndimage.binary_dilation(occ, ndimage.generate_binary_structure(3, 1), 2)
    labels, n = ndimage.label(merged, structure=np.ones((3, 3, 3)))
    labels = labels * occ
    boxes, info = [], []
    for label in range(1, n + 1):
        ix, iy, iz = np.nonzero(labels == label)
        if len(ix) < min_voxels:
            continue
        xy = np.stack([xs[ix], ys[iy]], axis=1).astype(np.float32)
        if np.hypot(xy[:, 0], xy[:, 1]).min() < BASE_EXCLUSION_M:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(xy)
        w, h = w + voxel_m, h + voxel_m
        footprint = len(np.unique(ix * 10000 + iy)) * voxel_m**2
        layer = np.bincount(iz, minlength=len(zs))
        top = float(zs[np.flatnonzero(layer >= 0.4 * layer.max()).max()] + voxel_m / 2)
        height = top - table_z
        if height > MAX_OBJECT_HEIGHT_M:
            continue
        boxes.append(
            Box(
                center=np.array([cx, cy, table_z + height / 2]),
                half_size=np.array([w / 2, h / 2, height / 2]),
                yaw=float(np.radians(angle)),
                n_points=len(ix),
            )
        )
        info.append({"top_z_m": round(top, 4), "round": bool(footprint / (w * h) < 0.86)})
    return boxes, info


def hull_report(
    boxes: list[Box], info: list[dict], truth: list[dict], table_z: float
) -> list[dict]:
    # Per touched object: xy error to the nearest box, top z vs the touch z and vs the ruler height.
    rows = match_report(boxes, truth)
    for row, t in zip(rows, truth, strict=True):
        if row.get("box") is None:
            continue
        box, extra = boxes[row["box"]], info[row["box"]]
        row["size_cm"] = [round(float(2 * v) * 100, 1) for v in box.half_size[:2]]
        row["round"] = extra["round"]
        if "raw_size_m" in extra:
            row["raw_size_cm"] = [round(v * 100, 1) for v in extra["raw_size_m"]]
            row["snapped"] = extra["snapped"]
        row["height_cm"] = round((extra["top_z_m"] - table_z) * 100, 1)
        row["top_vs_touch_cm"] = round((extra["top_z_m"] - t["xyz_m"][2]) * 100, 1)
        known = KNOWN_HEIGHT_M.get(t["label"])
        if known:
            row["height_vs_ruler_cm"] = round((extra["top_z_m"] - table_z - known) * 100, 1)
    # A common offset between camera frame and touch frame shows as a constant xy bias.
    matched = [(r, t) for r, t in zip(rows, truth, strict=True) if r.get("box") is not None]
    if len(matched) > 1:
        diff = np.array([boxes[r["box"]].center[:2] - np.array(t["xyz_m"][:2]) for r, t in matched])
        bias = diff.mean(axis=0)
        for (row, _), d in zip(matched, diff, strict=True):
            row["error_minus_bias_cm"] = round(float(np.linalg.norm(d - bias)) * 100, 1)
            row["bias_cm"] = [round(float(v) * 100, 1) for v in bias]
    return rows


def reconstruct(scan_dir, table_z: float, tol_m: float = 0.004, occ_kwargs=None, **view_kwargs):
    views = load_views(scan_dir, **view_kwargs)
    grid, shape = grid_points(table_z)
    n_wrist = sum(v.camera == "wrist" for v in views)
    occ_kwargs = {"min_views": min(MIN_WRIST_VIEWS, 0.4 * n_wrist), **(occ_kwargs or {})}
    occ = occupancy(vote(views, grid, tol_m), shape, **occ_kwargs)
    boxes, info = components_to_boxes(occ, table_z)
    return boxes, info, occ, views
