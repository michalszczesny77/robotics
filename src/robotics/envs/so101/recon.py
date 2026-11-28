"""Scan -> point cloud -> objects on the table -> MuJoCo scene. Frames follow so101_scan.py output.

Convention: T_world_gripper from forward kinematics, T_gripper_camera from the wrist extrinsics
(OpenCV camera: x right, y down, z forward), world = robot base frame, table plane z = table_z.
"""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from robotics.envs.so101.calibration import load_extrinsics, load_intrinsics

MIN_HEIGHT_M = 0.006
VOXEL_M = 0.004
MIN_CLUSTER_POINTS = 150
MATCH_MAX_M = 0.03


@dataclass
class Box:
    center: np.ndarray  # x, y, z of the box centre (m, world)
    half_size: (
        np.ndarray
    )  # half extents along the box axes (m); cylinder: radius, radius, half height
    yaw: float  # rotation about world z (rad)
    n_points: int
    shape: str = "box"  # "box" or "cylinder"
    rgb: tuple | None = None  # 0..1


def load_scan(scan_dir: Path, camera: str = "wrist"):
    scan_dir = Path(scan_dir)
    intr = load_intrinsics(scan_dir / "calib" / f"{camera}_intrinsics.yaml")
    extr = load_extrinsics(scan_dir / "calib" / f"{camera}_extrinsics.yaml")
    frames = []
    for line in (scan_dir / "frames.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if camera not in entry["images"]:
            continue
        T_world_cam = np.array(entry["T_world_gripper"]) @ extr["T_parent_camera"]
        frames.append(
            {
                "i": entry["i"],
                "path": scan_dir / entry["images"][camera]["path"],
                "T_world_cam": T_world_cam,
            }
        )
    return intr, frames


def pixel_rays(K: np.ndarray, size: tuple[int, int], stride: int):
    w, h = size
    us, vs = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us, float)])
    return us, vs, rays.reshape(3, -1).T  # rays have z = 1 in the camera frame


def plane_depth(rays_cam: np.ndarray, T_world_cam: np.ndarray, table_z: float) -> np.ndarray:
    # Depth (camera z) at which each ray hits the table plane, nan when it does not.
    dirs = rays_cam @ T_world_cam[:3, :3].T
    origin_z = T_world_cam[2, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (table_z - origin_z) / dirs[:, 2]
    t[(t <= 0) | ~np.isfinite(t)] = np.nan
    return t


def table_fit(pred_depth: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    # Monocular depth is off by scale and shift per frame; the table plane (most pixels, known
    # from the arm) fixes both: depth = a * pred + b, fitted on table pixels only.
    ok = np.isfinite(expected) & (pred_depth > 1e-3)
    if ok.sum() < 50:
        return 1.0, 0.0
    ratios = expected[ok] / pred_depth[ok]
    a, b = float(np.median(ratios)), 0.0
    for _ in range(3):
        table = ok & (np.abs(a * pred_depth + b - expected) < 0.08 * np.nan_to_num(expected))
        if table.sum() < 50:
            break
        A = np.stack([pred_depth[table], np.ones(table.sum())], axis=1)
        a, b = (float(v) for v in np.linalg.lstsq(A, expected[table], rcond=None)[0])
    return a, b


def backproject(depth: np.ndarray, rays_cam: np.ndarray, T_world_cam: np.ndarray):
    pts_cam = rays_cam * depth[:, None]
    return pts_cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def fuse(
    intr,
    frames,
    depth_fn,
    table_z: float,
    stride: int = 4,
    max_range_m: float = 0.6,
    min_range_m: float = 0.08,
    base_exclusion_m: float = 0.11,
    workspace_xy=((0.05, 0.45), (-0.3, 0.3)),
    rescale: bool = True,
):
    us, vs, rays = pixel_rays(intr["K"], intr["image_size"], stride)
    clouds, frame_ids = [], []
    for k, frame in enumerate(frames):
        depth = depth_fn(frame)[vs, us].reshape(-1).astype(np.float64)
        expected = plane_depth(rays, frame["T_world_cam"], table_z)
        if rescale:
            a, b = table_fit(depth, expected)
            depth = a * depth + b
        ok = np.isfinite(depth) & (depth > min_range_m) & (depth < max_range_m)  # min: gripper jaw
        pts = backproject(depth[ok], rays[ok], frame["T_world_cam"])
        (x0, x1), (y0, y1) = workspace_xy
        inside = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)
        inside &= np.hypot(pts[:, 0], pts[:, 1]) > base_exclusion_m  # robot's own base and links
        clouds.append(pts[inside])
        frame_ids.append(np.full(int(inside.sum()), k))
    if not clouds:
        return np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(clouds), np.concatenate(frame_ids)


def segment_objects(
    points: np.ndarray,
    frame_ids: np.ndarray,
    table_z: float,
    voxel_m: float = VOXEL_M,
    min_height_m: float = MIN_HEIGHT_M,
    min_view_frac: float = 0.05,
):
    keep = points[:, 2] > table_z + min_height_m
    above, ids = points[keep], frame_ids[keep]
    if len(above) == 0:
        return []
    origin = above.min(axis=0)
    idx = np.floor((above - origin) / voxel_m).astype(int)
    shape = idx.max(axis=0) + 1
    flat = np.ravel_multi_index(tuple(idx.T), shape)
    pairs = np.unique(np.stack([flat, ids], axis=1), axis=0)  # one vote per frame per voxel
    votes = np.bincount(pairs[:, 0], minlength=int(np.prod(shape))).reshape(shape)
    min_votes = max(3, int(min_view_frac * (frame_ids.max() + 1)))
    occupied = votes >= min_votes  # several views agree, single-view noise drops out
    labels, n = ndimage.label(occupied, structure=np.ones((3, 3, 3)))
    point_labels = labels[tuple(idx.T)]
    boxes = []
    for label in range(1, n + 1):
        pts = above[(point_labels == label)]
        if len(pts) >= MIN_CLUSTER_POINTS:
            boxes.append(fit_box(pts, table_z))
    return boxes


def fit_box(pts: np.ndarray, table_z: float) -> Box:
    pts = pts.astype(np.float64)
    xy = pts[:, :2]
    centered = xy - xy.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(centered.T))
    axis = vecs[:, -1]
    yaw = float(np.arctan2(axis[1], axis[0]))
    rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = centered @ rot.T
    lo, hi = np.percentile(local, [2, 98], axis=0)
    mid_local = (lo + hi) / 2
    center_xy = xy.mean(axis=0) + mid_local @ rot
    top = float(np.percentile(pts[:, 2], 98))
    height = max(top - table_z, 0.005)
    return Box(
        center=np.array([center_xy[0], center_xy[1], table_z + height / 2]),
        half_size=np.array([(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, height / 2]),
        yaw=yaw,
        n_points=len(pts),
    )


def _geom_xml(box: Box) -> str:
    s = box.half_size
    rgb = box.rgb or (0.9, 0.5, 0.2)
    rgba = f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} 1"
    if box.shape == "cylinder":
        size, kind = f"{s[0]:.4f} {s[2]:.4f}", "cylinder"
    else:
        size, kind = f"{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}", "box"
    return f'      <geom type="{kind}" size="{size}" rgba="{rgba}" mass="0.05"/>\n'


def _keyframe_xml(scene_path: Path, joint_rad: dict) -> str:
    # Robot joints at the given model angles (qpos and actuator targets), objects where written.
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    qpos, ctrl = model.qpos0.copy(), np.zeros(model.nu)
    for name, rad in joint_rad.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            continue
        qpos[model.jnt_qposadr[jid]] = rad
        for act in np.flatnonzero(model.actuator_trnid[:, 0] == jid):
            ctrl[act] = rad
    qpos_text = " ".join(f"{v:.5f}" for v in qpos)
    ctrl_text = " ".join(f"{v:.5f}" for v in ctrl)
    return (
        f'  <keyframe>\n    <key name="scan_rest" qpos="{qpos_text}" ctrl="{ctrl_text}"/>\n'
        f"  </keyframe>\n"
    )


def write_scene(
    boxes: list[Box], robot_xml: Path, name: str, table_z: float, joint_rad: dict | None = None
) -> Path:
    # Written next to so101.xml: MuJoCo resolves meshdir relative to the main model file.
    robot_xml = Path(robot_xml)
    out_path = robot_xml.parent / f"scan_{name}.xml"
    robot_rel = robot_xml.name
    bodies = []
    for i, box in enumerate(boxes):
        c = box.center
        quat = (np.cos(box.yaw / 2), 0.0, 0.0, np.sin(box.yaw / 2))
        bodies.append(
            f'    <body name="obj{i}" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
            f'quat="{quat[0]:.4f} 0 0 {quat[3]:.4f}">\n'
            f"      <freejoint/>\n"
            f"{_geom_xml(box)}"
            f"    </body>"
        )
    xml = f"""<mujoco model="scan_scene">
  <include file="{robot_rel}"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="1 1 0.05" pos="0 0 {table_z:.4f}" rgba="0.8 0.8 0.75 1"/>
{chr(10).join(bodies)}
  </worldbody>
</mujoco>
"""
    out_path.write_text(xml)
    if joint_rad:
        keyframe = _keyframe_xml(out_path, joint_rad)
        out_path.write_text(xml.replace("</mujoco>", f"{keyframe}</mujoco>"))
    return out_path


def boxes_to_yaml(boxes: list[Box]) -> list[dict]:
    rows = []
    for b in boxes:
        size = [round(float(2 * v), 4) for v in b.half_size]
        row = {
            "shape": b.shape,
            "center_m": [round(float(v), 4) for v in b.center],
            "size_m": [size[0], size[0], size[2]] if b.shape == "cylinder" else size,
            "yaw_deg": round(float(np.degrees(b.yaw)), 1),
            "n_points": b.n_points,
        }
        if b.rgb is not None:
            row["rgb"] = [round(float(c), 3) for c in b.rgb]
        rows.append(row)
    return rows


def match_report(boxes: list[Box], truth: list[dict]) -> list[dict]:
    # truth: [{"label", "xyz_m"}] from so101_object_touch.py. One box per touch (Hungarian on xy
    # distance); a touch with no box within MATCH_MAX_M is "not found".
    rows = [
        {"label": t["label"], "box": None, "error_cm": None, "status": "not found"} for t in truth
    ]
    if boxes and truth:
        touch_xy = np.array([t["xyz_m"][:2] for t in truth])
        box_xy = np.array([b.center[:2] for b in boxes])
        dist = np.linalg.norm(touch_xy[:, None] - box_xy[None], axis=2)
        for i, j in zip(*linear_sum_assignment(dist), strict=True):
            if dist[i, j] <= MATCH_MAX_M:
                rows[i].update(
                    box=int(j), error_cm=round(float(dist[i, j]) * 100, 1), status="found"
                )
    n_found = sum(r["box"] is not None for r in rows)
    if n_found < len(truth):
        missing = [r["label"] for r in rows if r["box"] is None]
        message = f"found {n_found} of {len(truth)} touched objects, not found: {missing}"
        warnings.warn(message, stacklevel=2)
    return rows


def save_yaml(path: Path, data) -> Path:
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False))
    return Path(path)
