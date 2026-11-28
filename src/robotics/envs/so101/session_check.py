import datetime
import shutil
from pathlib import Path

import numpy as np

from robotics.envs.so101.calib_verify import board_pose_from_top, median_pose, pose_spread
from robotics.envs.so101.calibration import (
    STATIC,
    WORLD_FRAME,
    invert,
    make_T,
    pose_error,
    save_extrinsics,
)

GOOD_MM, OK_MM = 5.0, 10.0
GOOD_DEG, OK_DEG = 1.0, 2.0

RESOLVE_TOP = "resolve_top"
SET_TABLE_Z = "set_table_z"
REDO_HAND_EYE = "redo_hand_eye"


def verdict(mm=None, deg=None) -> str:
    levels = []
    if mm is not None:
        levels.append(0 if mm < GOOD_MM else 1 if mm < OK_MM else 2)
    if deg is not None:
        levels.append(0 if deg < GOOD_DEG else 1 if deg < OK_DEG else 2)
    return ("good", "ok", "bad")[max(levels)]


def board_height_m(T_world_board) -> float:
    return float(T_world_board[2, 3])


def solve_top_pose(T_world_board, T_top_board_list, inlier_mm=15.0, inlier_deg=3.0):
    # A far, small board gives an occasional flipped planar PnP; one flip corrupts the mean
    # rotation (seen 2026-11-27: 219 mm / 27 deg spread). Keep the largest consistent set.
    poses = [T_world_board @ invert(T) for T in T_top_board_list]
    best = []
    for ref in poses:
        inliers = [
            T
            for T in poses
            if (lambda e: e[0] <= inlier_mm and e[1] <= inlier_deg)(pose_error(ref, T))
        ]
        if len(inliers) > len(best):
            best = inliers
    spread = pose_spread(best)
    spread["rejected"] = len(poses) - len(best)
    return median_pose(best), spread


def evaluate(wrist_poses, T_top_board_list, T_world_top, table_z) -> dict:
    # wrist_poses: T_world_board per still wrist view; T_top_board_list: T_top_board per top frame.
    wrist_median = median_pose(wrist_poses)
    spread = pose_spread(wrist_poses)
    result = {
        "wrist": {
            "n": spread["n"],
            "origin_std_mm": spread["origin_std_mm"],
            "rot_std_deg": spread["rot_std_deg"],
            "verdict": verdict(spread["origin_std_mm"], spread["rot_std_deg"]),
        },
        "table": {},
        "actions": [],
    }
    height_mm = (board_height_m(wrist_median) - table_z) * 1000
    result["table"] = {
        "board_z_m": board_height_m(wrist_median),
        "height_mm": float(height_mm),
        "verdict": verdict(mm=abs(height_mm)),
    }
    top_median = None
    if len(T_top_board_list):
        top_poses = [board_pose_from_top(T_world_top, T) for T in T_top_board_list]
        top_median = median_pose(top_poses)
        mm, deg = pose_error(wrist_median, top_median)
        result["top"] = {
            "n": len(top_poses),
            "mm": float(mm),
            "deg": float(deg),
            "verdict": verdict(mm, deg),
        }

    actions = result["actions"]
    wrist_bad = result["wrist"]["verdict"] == "bad"
    if wrist_bad:
        actions.append(
            {
                "code": REDO_HAND_EYE,
                "text": "Wrist chain bad: redo hand-eye (uv run python "
                "scripts/so101_calib_extrinsics.py --camera wrist --samples 20) and table touches.",
            }
        )
    elif result["table"]["verdict"] != "good":
        actions.append(
            {
                "code": SET_TABLE_Z,
                "text": f"Table height off by {height_mm:+.1f} mm: set table_z to the board "
                f"height {board_height_m(wrist_median):.4f} m.",
            }
        )
    if not wrist_bad and "top" in result and result["top"]["verdict"] != "good":
        actions.append(
            {
                "code": RESOLVE_TOP,
                "text": f"Top camera (or arm base) moved: top vs wrist {result['top']['mm']:.1f} "
                f"mm / {result['top']['deg']:.2f} deg. Re-solve top extrinsics from this data.",
            }
        )
    return result


def format_result(result) -> str:
    w, t = result["wrist"], result["table"]
    lines = [
        f"wrist chain  n={w['n']}  origin std {w['origin_std_mm']:.1f} mm  "
        f"rot std {w['rot_std_deg']:.2f} deg  [{w['verdict']}]",
        f"table height board is {t['height_mm']:+.1f} mm above table_z  [{t['verdict']}]",
    ]
    if "top" in result:
        c = result["top"]
        lines.append(
            f"top camera   n={c['n']}  vs wrist {c['mm']:.1f} mm  {c['deg']:.2f} deg  "
            f"[{c['verdict']}]"
        )
    else:
        lines.append("top camera   not checked")
    if result["actions"]:
        lines.append("")
        lines.extend(f"-> {a['text']}" for a in result["actions"])
    else:
        lines.append("\nAll good, ready to work.")
    return "\n".join(lines)


def save_top_extrinsics(path, T_world_top, spread, gripper_body) -> Path:
    path = Path(path)
    backup = None
    if path.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.stem}_backup_{stamp}{path.suffix}")
        shutil.copy2(path, backup)
    stats = {
        "method": "session check: T_world_board from wrist hand-eye, board flat on table",
        "n_frames": spread["n"],
        "origin_std_mm": round(spread["origin_std_mm"], 2),
        "rot_std_deg": round(spread["rot_std_deg"], 3),
    }
    identity = make_T(np.eye(3), [0, 0, 0])
    save_extrinsics(path, "top", STATIC, WORLD_FRAME, T_world_top, gripper_body, identity, stats)
    return backup
