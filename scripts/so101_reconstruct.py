"""Scan -> MuJoCo scene. Default method hull: silhouette visual hull from known camera poses
(wrist + top), no depth model. Method depth: per-frame depth (monocular model, or ground truth for
sim scans), table plane fixes scale, objects = clusters above the table. Run:
uv run python scripts/so101_reconstruct.py --name scene01 [--cameras wrist,top] [--view]
uv run python scripts/so101_reconstruct.py --name scene01 --method depth [--depth model|gt]
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import yaml

from robotics.envs.so101.calibration import resolve_path
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.hull import KNOWN_HEIGHT_M, hull_report, reconstruct
from robotics.envs.so101.primitives import (
    classify_shapes,
    estimate_colors,
    load_known,
    plane_from_touches,
    snap_to_known,
)
from robotics.envs.so101.recon import (
    boxes_to_yaml,
    fuse,
    load_scan,
    match_report,
    save_yaml,
    segment_objects,
    write_scene,
)
from robotics.envs.so101.twin import So101Twin

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
# Spurious Accelerate matmul warnings on macOS (results are finite and checked).
warnings.filterwarnings("ignore", message=".*encountered in matmul")


def parse_args():
    parser = argparse.ArgumentParser(description="Build a MuJoCo scene from a scan")
    parser.add_argument("--name", required=True)
    parser.add_argument("--method", choices=["hull", "depth"], default="hull")
    parser.add_argument("--depth", choices=["model", "gt"], default="model", help="method depth")
    parser.add_argument("--cameras", default="wrist,top", help="method hull, comma separated")
    parser.add_argument("--stride", type=int, default=4, help="pixel subsampling")
    parser.add_argument("--every", type=int, default=1, help="use every n-th frame")
    parser.add_argument("--still-frac", type=float, default=0.4, help="hull: keep slowest frames")
    parser.add_argument("--truth", help="touch objects.yaml (default: in the scan dir)")
    parser.add_argument("--save-debug", help="hull: directory for mask overlays and occupancy")
    parser.add_argument(
        "--table-z",
        default="auto",
        help="table plane z (m); auto = from touches on objects of known height, else config",
    )
    parser.add_argument(
        "--snap-known",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="hull: snap objects to the primitives in --dims (default on when the file has them)",
    )
    parser.add_argument("--dims", default=str(SCANS_DIR / "objects_dimensions.yaml"))
    parser.add_argument("--view", action="store_true", help="open the scene in the MuJoCo viewer")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    return parser.parse_args()


def model_depth_fn():
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    net = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device)
    net.train(False)

    def depth(frame):
        rgb = cv2.cvtColor(cv2.imread(str(frame["path"])), cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.no_grad():
            pred = net(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            pred[:, None], size=rgb.shape[:2], mode="bicubic", align_corners=False
        )
        return pred[0, 0].float().cpu().numpy()

    return depth


def gt_depth_fn(scan_dir):
    def depth(frame):
        path = scan_dir / "depth" / f"{frame['i']:05d}.npy"
        if not path.exists():
            sys.exit("No ground-truth depth: --depth gt only works for sim scans.")
        return np.load(path)

    return depth


def debug_writer(out_dir: Path, every: int = 12):
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(camera, k, bgr, fg, unknown):
        if k % every:
            return
        shown = bgr.copy()
        shown[fg] = (0.5 * shown[fg] + [0, 0, 127]).astype(np.uint8)
        shown[unknown & ~fg] = (0.5 * shown[unknown & ~fg] + [127, 0, 0]).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"mask_{camera}_{k:03d}.jpg"), shown)

    return write


def first_frame_joint_rad(scan_dir, cfg):
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    first = json.loads((scan_dir / "frames.jsonl").read_text().splitlines()[0])
    return twin.to_model_rad(first["joints_deg"])


def launch_viewer(scene):
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "scan_rest")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
        mujoco.mj_forward(model, data)
    mujoco.viewer.launch(model, data)


def resolve_table_z(args, cfg, truth):
    if args.table_z != "auto":
        return float(args.table_z)
    from_touches = plane_from_touches(truth, KNOWN_HEIGHT_M)
    if from_touches is not None:
        print(f"table_z from touches: {from_touches:.4f} m")
        return from_touches
    return float(cfg["twin"].get("table_z", 0.0))


def run_hull(args, cfg, scan_dir):
    out_dir = Path(args.save_debug) if args.save_debug else None
    truth_path = Path(args.truth) if args.truth else scan_dir / "objects.yaml"
    truth = yaml.safe_load(truth_path.read_text()) if truth_path.exists() else []
    table_z = resolve_table_z(args, cfg, truth)
    boxes, info, occ, views = reconstruct(
        scan_dir,
        table_z,
        cameras=tuple(args.cameras.split(",")),
        every=args.every,
        still_frac=args.still_frac,
        debug=debug_writer(out_dir) if out_dir else None,
    )
    print(f"{len(views)} views, {len(boxes)} objects")
    boxes = classify_shapes(boxes, info, views)
    boxes = estimate_colors(boxes, views)
    known = load_known(args.dims) if args.snap_known is not False else []
    if known:
        boxes = snap_to_known(boxes, info, known, table_z)
    if out_dir:
        top_down = (occ.any(axis=2).T[::-1] * 255).astype(np.uint8)
        cv2.imwrite(
            str(out_dir / "occupancy.png"),
            cv2.resize(top_down, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST),
        )
    robot_xml = resolve_path(cfg["twin"]["model_path"]).parent / "so101.xml"
    joint_rad = first_frame_joint_rad(scan_dir, cfg)
    scene = write_scene(boxes, robot_xml, f"{args.name}_hull", table_z, joint_rad)
    result = {"scene_xml": str(scene), "table_z_m": round(table_z, 4)}
    result["objects"] = boxes_to_yaml(boxes)
    for obj, extra in zip(result["objects"], info, strict=True):
        obj.update(extra)
    if truth:
        result["vs_touch"] = hull_report(boxes, info, truth, table_z)
    save_yaml(scan_dir / "recon_hull.yaml", result)
    for row in result.get("vs_touch", []):
        print(f"  {row}")
    print(f"Scene: {scene}")
    return scene


def main():
    args = parse_args()
    cfg = load_config(args.config)
    scan_dir = SCANS_DIR / args.name
    if args.method == "hull":
        scene = run_hull(args, cfg, scan_dir)
        if args.view:
            launch_viewer(scene)
        return
    table_z = float(cfg["twin"].get("table_z", 0.0)) if args.table_z == "auto" else args.table_z
    table_z = float(table_z)
    intr, frames = load_scan(scan_dir)
    frames = frames[:: args.every]
    print(f"{len(frames)} frames, depth = {args.depth}, table_z = {table_z:.4f} m")

    depth_fn = gt_depth_fn(scan_dir) if args.depth == "gt" else model_depth_fn()
    points, frame_ids = fuse(
        intr, frames, depth_fn, table_z, stride=args.stride, rescale=args.depth == "model"
    )
    np.save(scan_dir / f"cloud_{args.depth}.npy", points.astype(np.float32))
    boxes = segment_objects(points, frame_ids, table_z)
    print(f"{len(points)} points, {len(boxes)} objects")

    robot_xml = resolve_path(cfg["twin"]["model_path"]).parent / "so101.xml"
    scene = write_scene(boxes, robot_xml, f"{args.name}_{args.depth}", table_z)
    result = {"scene_xml": str(scene), "objects": boxes_to_yaml(boxes)}
    truth_path = scan_dir / "objects.yaml"
    if truth_path.exists():
        result["vs_touch"] = match_report(boxes, yaml.safe_load(truth_path.read_text()))
    save_yaml(scan_dir / f"recon_{args.depth}.yaml", result)
    for row in result.get("vs_touch", []):
        print(f"  {row['label']}: error {row['error_cm']} cm")
    print(f"Scene: {scene}")

    if args.view:
        launch_viewer(scene)


if __name__ == "__main__":
    main()
