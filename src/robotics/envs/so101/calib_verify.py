import numpy as np

from robotics.envs.so101.calibration import (
    BoardSpec,
    make_T,
    pose_error,
    project_to_so3,
)

GOOD_MM, OK_MM = 5.0, 10.0
GOOD_DEG, OK_DEG = 2.0, 4.0
CORNER_NAMES = ("origin (0,0)", "+x end", "+x+y far corner", "+y end")


def board_pose_from_wrist(T_world_gripper, T_gripper_camera, T_camera_board) -> np.ndarray:
    return T_world_gripper @ T_gripper_camera @ T_camera_board


def board_pose_from_top(T_world_camera, T_camera_board) -> np.ndarray:
    return T_world_camera @ T_camera_board


def outer_corners_board(spec: BoardSpec) -> np.ndarray:
    # 4x3 outer corners of the square grid in the board frame, z = 0. The charuco origin is the
    # outer corner of the first square; chessboard points start at the first INNER corner, so the
    # outer edge lies one square before it. Order matches CORNER_NAMES.
    s = spec.square_m
    x0 = y0 = 0.0 if spec.pattern == "charuco" else -s
    x1, y1 = x0 + spec.cols * s, y0 + spec.rows * s
    return np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])


def corners_in_world(T_world_board, corners_board) -> np.ndarray:
    return corners_board @ T_world_board[:3, :3].T + T_world_board[:3, 3]


def median_pose(poses) -> np.ndarray:
    # Per-axis median translation; rotation is the SO(3) projection of the mean rotation matrix.
    poses = np.asarray(poses, dtype=float)
    R = project_to_so3(poses[:, :3, :3].mean(axis=0))
    return make_T(R, np.median(poses[:, :3, 3], axis=0))


def pose_spread(poses) -> dict:
    ref = median_pose(poses)
    mm, deg = zip(*(pose_error(ref, T) for T in poses), strict=True)
    return {
        "n": len(poses),
        "origin_std_mm": float(np.sqrt(np.mean(np.square(mm)))),
        "origin_max_mm": float(np.max(mm)),
        "rot_std_deg": float(np.sqrt(np.mean(np.square(deg)))),
        "rot_max_deg": float(np.max(deg)),
    }


def verdict(mm=None, deg=None) -> str:
    # Worst of the given checks: good < 5 mm / 2 deg, ok < 10 mm / 4 deg, else bad.
    levels = []
    if mm is not None:
        levels.append(0 if mm < GOOD_MM else 1 if mm < OK_MM else 2)
    if deg is not None:
        levels.append(0 if deg < GOOD_DEG else 1 if deg < OK_DEG else 2)
    return ("good", "ok", "bad")[max(levels)]


def touch_errors(touches, T_world_board, corners_board) -> list[dict]:
    corners = corners_in_world(T_world_board, corners_board)
    results = []
    for tip in np.asarray(touches, dtype=float).reshape(-1, 3):
        delta = tip - corners
        nearest = int(np.argmin(np.linalg.norm(delta, axis=1)))
        dx, dy, dz = delta[nearest] * 1000
        dist = float(np.linalg.norm(delta[nearest]) * 1000)
        results.append(
            {
                "corner": nearest,
                "dxy_mm": float(np.hypot(dx, dy)),
                "dz_mm": float(dz),
                "dist_mm": dist,
                "verdict": verdict(mm=dist),
            }
        )
    return results


def plane_height(T_world_board, corners_board, table_z) -> dict:
    mm = float((corners_in_world(T_world_board, corners_board)[:, 2].mean() - table_z) * 1000)
    return {"height_mm": mm, "verdict": verdict(mm=abs(mm))}


def summarize(wrist_poses, top_poses, table_z, touches, corners_board) -> dict:
    # wrist_poses / top_poses: lists of T_world_board; touches: list of gripper tip xyz in world.
    summary = {}
    medians = {}
    for name, poses in (("wrist", wrist_poses), ("top", top_poses)):
        poses = [p for p in poses if np.isfinite(p).all()]
        if len(poses) == 0:
            continue
        medians[name] = median_pose(poses)
        spread = pose_spread(poses)
        spread["verdict"] = verdict(spread["origin_std_mm"], spread["rot_std_deg"])
        summary[name] = {
            "spread": spread,
            "plane": plane_height(medians[name], corners_board, table_z),
        }
        if len(touches):
            summary[name]["touches"] = touch_errors(touches, medians[name], corners_board)
    if len(medians) == 2:
        mm, deg = pose_error(medians["wrist"], medians["top"])
        summary["top_vs_wrist"] = {"mm": mm, "deg": deg, "verdict": verdict(mm, deg)}
    return summary


def format_summary(summary) -> str:
    lines = []
    for name in ("wrist", "top"):
        if name not in summary:
            continue
        s, p = summary[name]["spread"], summary[name]["plane"]
        lines.append(
            f"{name:5s} spread  n={s['n']:2d}  origin std {s['origin_std_mm']:.1f} / max "
            f"{s['origin_max_mm']:.1f} mm  rot std {s['rot_std_deg']:.2f} / max "
            f"{s['rot_max_deg']:.2f} deg  [{s['verdict']}]"
        )
        lines.append(
            f"{name:5s} plane   board corners {p['height_mm']:+.1f} mm above table_z  "
            f"[{p['verdict']}]"
        )
    if "top_vs_wrist" in summary:
        c = summary["top_vs_wrist"]
        lines.append(
            f"top vs wrist  origin {c['mm']:.1f} mm  rot {c['deg']:.2f} deg  [{c['verdict']}]"
        )
    for name in ("wrist", "top"):
        for i, t in enumerate(summary.get(name, {}).get("touches", [])):
            lines.append(
                f"{name:5s} touch {i + 1}  nearest {CORNER_NAMES[t['corner']]}"
                f"  xy {t['dxy_mm']:.1f}  z {t['dz_mm']:+.1f}  total {t['dist_mm']:.1f} mm"
                f"  [{t['verdict']}]"
            )
    return "\n".join(lines)
