"""Offline check of wrist-camera cube refinement (no hardware).

--views DIR: ground truth set (samples.jsonl with wrist PNGs, joints, touched top-face centre and
top-edge midpoint per cube); reports xy error to the centre touch and yaw error to the edge yaw.

--run DIR: recorded policy run; reports the spread over frames and the top-camera layout. Frames
are matched to arm_log.npz by time: wrist/times.txt holds time.monotonic() per frame and the
recorder starts right before the episode, so log time = frame time - first frame time.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.config import load_config
from robotics.envs.so101.twin import So101Twin
from robotics.envs.so101.wrist_refine import (
    cube_corners,
    invert,
    load_wrist_camera,
    project,
    refine_cube,
    wrist_camera_world,
)

METHODS = ("silhouette", "top_plane", "bottom_plane")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views", default=None, help="ground truth folder with samples.jsonl")
    p.add_argument("--run", default="outputs/runs/20261127_195813/run_1")
    p.add_argument("--frames", default="60-85", help="inclusive range a-b")
    p.add_argument("--time-offset", type=float, default=0.0, help="s added to frame times")
    p.add_argument("--out", default=None, help="folder for overlay images")
    return p.parse_args()


def wrap45(deg):
    return (np.asarray(deg) + 45.0) % 90.0 - 45.0


def mean_mod90(deg):
    a = np.radians(np.asarray(deg) * 4)
    return math.degrees(math.atan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) / 4 % 90.0


def estimate(res, method):
    if method == "silhouette":
        return res["xy"], res["yaw"]
    return res[method]["xy"], res[method]["yaw"]


def overlay(bgr_raw, res, cfg, twin, cam):
    bgr = cv2.undistort(bgr_raw, cam["K"], cam["dist"])
    T_cam_world = invert(wrist_camera_world(twin, res["joints"], cam))
    table_z = float(cfg["twin"]["table_z"])
    pix = project(cube_corners(res["xy"], res["yaw"], table_z), cam["K"], T_cam_world)
    if pix is not None:
        pts = np.round(pix).astype(np.int32)
        cv2.polylines(bgr, [pts[:4]], True, (255, 0, 0), 1)
        cv2.polylines(bgr, [pts[4:]], True, (0, 255, 0), 2)
    text = f"iou {res['score']:.2f} yaw {math.degrees(res['yaw']):.1f}"
    cv2.putText(bgr, text, (8, 24), 0, 0.7, (0, 0, 255), 2)
    return bgr


def run_views(args, cfg, twin, cam, out):
    folder = Path(args.views)
    cubes = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
    errs = {m: {"xy": {}, "yaw": {}} for m in METHODS}
    scores = {}
    print("cube view  iou   n_px | xy err mm sil top bot | yaw err deg sil top")
    for cube in cubes:
        c = int(cube["cube"])
        centre = np.asarray(cube["centre_xyz"][:2])
        d = np.asarray(cube["edge_xyz"][:2]) - centre
        yaw_gt = math.degrees(math.atan2(d[1], d[0])) % 90.0
        for m in METHODS:
            errs[m]["xy"][c], errs[m]["yaw"][c] = [], []
        scores[c] = []
        for view in cube["views"]:
            bgr = cv2.imread(str(folder / view["image"]))
            res = refine_cube(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), view["joints_deg"], cfg, twin, cam=cam
            )
            if res is None:
                print(f"{c:4d} {view['image']}  no cube")
                continue
            res["joints"] = view["joints_deg"]
            row = []
            for m in METHODS:
                xy, yaw = estimate(res, m)
                errs[m]["xy"][c].append(1000 * math.dist(xy, centre))
                errs[m]["yaw"][c].append(float(wrap45(math.degrees(yaw) - yaw_gt)))
                row.append((errs[m]["xy"][c][-1], errs[m]["yaw"][c][-1]))
            scores[c].append(res["score"])
            print(
                f"{c:4d} {view['image']} {res['score']:.2f} {res['n_px']:6d} | "
                f"{row[0][0]:5.1f} {row[1][0]:5.1f} {row[2][0]:5.1f} | "
                f"{row[0][1]:+5.1f} {row[1][1]:+5.1f}  (gt yaw {yaw_gt:.1f})"
            )
            if out:
                cv2.imwrite(str(out / view["image"]), overlay(bgr, res, cfg, twin, cam))
    for label, ids in (("cubes 0-1", (0, 1)), ("cubes 2-3", (2, 3)), ("all", (0, 1, 2, 3))):
        for m in METHODS:
            xy = np.concatenate([errs[m]["xy"].get(i, []) for i in ids])
            yaw = np.abs(np.concatenate([errs[m]["yaw"].get(i, []) for i in ids]))
            if len(xy):
                print(
                    f"{label:9s} {m:12s} n {len(xy):2d} "
                    f"xy mean {xy.mean():5.1f} max {xy.max():5.1f} mm | "
                    f"|yaw| mean {yaw.mean():4.1f} median {np.median(yaw):4.1f} "
                    f"max {yaw.max():4.1f} deg"
                )


def spread(name, xs, ys, yaws_deg, ref_xy, ref_yaw_deg):
    xs, ys = np.asarray(xs) * 1000, np.asarray(ys) * 1000
    m = mean_mod90(yaws_deg)
    dev = wrap45(np.asarray(yaws_deg) - m)
    dx, dy = xs.mean() - ref_xy[0] * 1000, ys.mean() - ref_xy[1] * 1000
    dyaw = float(wrap45(m - ref_yaw_deg))
    print(
        f"{name:12s} x {xs.mean():6.1f} sd {xs.std():4.1f} | "
        f"y {ys.mean():6.1f} sd {ys.std():4.1f} mm | "
        f"yaw {m:5.1f} sd {dev.std():4.1f} mad {np.median(np.abs(dev)):4.1f} deg | "
        f"vs top cam dxy ({dx:+.1f}, {dy:+.1f}) mm dyaw {dyaw:+.1f} deg"
    )


def run_recorded(args, cfg, twin, cam, out):
    run = Path(args.run)
    log = np.load(run / "arm_log.npz")
    times = np.loadtxt(run / "wrist" / "times.txt")
    log_t = times - times[0] + args.time_offset
    layout = yaml.safe_load((run / "objects.yaml").read_text())["cube"]
    ref_xy, ref_yaw = layout["xy"], float(layout["yaw_deg"]) % 90.0
    a, b = (int(v) for v in args.frames.split("-"))
    rows = []
    print("frame  t_s   x_mm   y_mm  yaw   iou   n_px | top-plane x y yaw | bottom-plane x y")
    for i in range(a, b + 1):
        joints = {
            j: float(np.interp(log_t[i], log["time"], log["measured"][:, k]))
            for k, j in enumerate(JOINTS)
        }
        bgr = cv2.imread(str(run / "wrist" / f"{i:05d}.jpg"))
        res = refine_cube(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), joints, cfg, twin, cam=cam)
        if res is None:
            print(f"{i:5d} {log_t[i]:5.2f}  no cube")
            continue
        res["joints"] = joints
        tp, bp = res["top_plane"], res["bottom_plane"]
        print(
            f"{i:5d} {log_t[i]:5.2f} {res['xy'][0] * 1000:6.1f} {res['xy'][1] * 1000:6.1f} "
            f"{math.degrees(res['yaw']):5.1f} {res['score']:.2f} {res['n_px']:6d} | "
            f"{tp['xy'][0] * 1000:6.1f} {tp['xy'][1] * 1000:6.1f} {math.degrees(tp['yaw']):5.1f} | "
            f"{bp['xy'][0] * 1000:6.1f} {bp['xy'][1] * 1000:6.1f}"
        )
        rows.append(res)
        if out:
            cv2.imwrite(str(out / f"{i:05d}.jpg"), overlay(bgr, res, cfg, twin, cam))
    if not rows:
        return
    print(f"top camera: xy ({ref_xy[0] * 1000:.1f}, {ref_xy[1] * 1000:.1f}) mm  yaw {ref_yaw:.1f}")
    for m in METHODS:
        est = [estimate(r, m) for r in rows]
        xs, ys = [e[0][0] for e in est], [e[0][1] for e in est]
        spread(m, xs, ys, [math.degrees(e[1]) for e in est], ref_xy, ref_yaw)


def main():
    args = parse_args()
    cfg = load_config()
    t = cfg["twin"]
    twin = So101Twin(t["model_path"], t.get("joint_map"), t.get("table_z", 0.0))
    cam = load_wrist_camera(cfg)
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if args.views:
        run_views(args, cfg, twin, cam, out)
    else:
        run_recorded(args, cfg, twin, cam, out)


if __name__ == "__main__":
    main()
