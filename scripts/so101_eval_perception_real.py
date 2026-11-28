import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from robotics.envs.so101 import perception
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.twin import So101Twin

REPO = Path(__file__).resolve().parents[1]
KINDS = ("cube", "cylinder", "x")
HIT_RADIUS_M = 0.04
COLOURS = {"cube": (0, 0, 255), "cylinder": (255, 128, 0), "x": (0, 255, 0)}
TOUCH_Z = {"cube": perception.CUBE_SIDE, "cylinder": perception.CYLINDER_H, "x": 0.0}


def parse_args():
    p = argparse.ArgumentParser(description="Offline top-camera perception vs touch ground truth")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--session", action="append", required=True, help="outputs/cam_vs_touch/<name>")
    p.add_argument("--raw", action="store_true", help="ignore perception.xy_correction_m")
    p.add_argument("--frames", type=int, default=8, help="frames per sample to use")
    p.add_argument("--samples", default=None, help="sample index range, e.g. 1-5 or 6-")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--out", default=None, help="output root (default outputs/perception_eval)")
    return p.parse_args()


_CTX = {}


def _init(config, raw):
    cfg = load_config(config)
    if raw:
        cfg.setdefault("perception", {})["xy_correction_m"] = [0.0, 0.0]
    cam = perception.load_camera(cfg)
    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    _CTX.update(cfg=cfg, cam=cam, twin=twin, table_z=float(cfg["twin"]["table_z"]))


def _detect(job):
    session_dir, rec, n_frames = job
    cam, twin, table_z = _CTX["cam"], _CTX["twin"], _CTX["table_z"]
    frames = []
    for rel in rec["images"][:n_frames]:
        bgr = cv2.imread(str(Path(session_dir) / rel))
        if bgr is not None:
            frames.append(perception.undistort_image(bgr, cam))
    det = perception.detect_from_frames(
        frames, cam, twin, perception.home_joints_dict(twin), table_z
    )
    mid = frames[len(frames) // 2]
    img = perception.overlay(mid, det, cam, table_z)
    for kind, touch in rec["touches"].items():
        if not touch:
            continue
        pix = perception.world_to_pixel(
            touch["xy"], table_z + TOUCH_Z[kind], cam["K"], cam["T_world_cam"]
        )
        if pix:
            u, v = int(round(pix[0])), int(round(pix[1]))
            cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 16, 3)
            cv2.drawMarker(img, (u, v), COLOURS[kind], cv2.MARKER_CROSS, 14, 1)
    return det, img


def score(records, dets):
    rows = {k: {"hits": [], "misses": [], "fp": []} for k in KINDS}
    for rec, det in zip(records, dets, strict=True):
        idx = rec["index"]
        for kind in KINDS:
            touch = rec["touches"].get(kind)
            d = det[kind]
            if d["present"] and touch:
                err = np.subtract(d["xy"], touch["xy"])
                if math.hypot(*err) <= HIT_RADIUS_M:
                    rows[kind]["hits"].append((idx, err, touch["xy"]))
                    continue
                rows[kind]["fp"].append((idx, tuple(d["xy"])))
                rows[kind]["misses"].append(idx)
            elif d["present"]:
                rows[kind]["fp"].append((idx, tuple(d["xy"])))
            elif touch:
                rows[kind]["misses"].append(idx)
    return rows


def stats(hits):
    if not hits:
        return None
    errs = np.array([h[1] for h in hits])
    norms = np.linalg.norm(errs, axis=1)
    bias = errs.mean(axis=0)
    loo = []
    for i in range(len(errs)):
        others = np.delete(errs, i, axis=0)
        b = others.mean(axis=0) if len(others) else np.zeros(2)
        loo.append(float(np.linalg.norm(errs[i] - b)))
    return {
        "n": len(hits),
        "mean_mm": float(norms.mean() * 1000),
        "max_mm": float(norms.max() * 1000),
        "bias_mm": [float(-bias[0] * 1000), float(-bias[1] * 1000)],
        "loo_mean_mm": float(np.mean(loo) * 1000),
        "loo_max_mm": float(np.max(loo) * 1000),
    }


def report(name, rows):
    print(f"== {name}")
    out = {}
    for kind in KINDS:
        r = rows[kind]
        s = stats(r["hits"])
        out[kind] = {"stats": s, "misses": r["misses"], "fp": r["fp"]}
        if s is None and not r["misses"] and not r["fp"]:
            continue
        line = f"{kind:8s} misses {len(r['misses'])} {r['misses']} fp {len(r['fp'])}"
        if r["fp"]:
            line += " " + " ".join(f"s{i}@({x:.3f},{y:.3f})" for i, (x, y) in r["fp"])
        print(line)
        if s:
            bx, by = s["bias_mm"]
            print(
                f"         n {s['n']} mean {s['mean_mm']:.1f} max {s['max_mm']:.1f} mm "
                f"bias touch-cam ({bx:+.1f},{by:+.1f}) mm "
                f"loo-after-bias mean {s['loo_mean_mm']:.1f} max {s['loo_max_mm']:.1f} mm"
            )
            print(
                "         per sample err mm: "
                + " ".join(f"s{i}:{np.hypot(*e) * 1000:.0f}" for i, e, _ in r["hits"])
            )
    return out


def save_grid(images, labels, path):
    h, w = images[0].shape[:2]
    scale = 0.5
    tiles = []
    for img, label in zip(images, labels, strict=True):
        t = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        tiles.append(t)
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(path), grid)


def main():
    args = parse_args()
    summary = {}
    init_args = (args.config, args.raw)
    out_root = Path(args.out) if args.out else REPO / "outputs" / "perception_eval"
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=init_args) as ex:
        for session in args.session:
            session_dir = REPO / "outputs" / "cam_vs_touch" / session
            lines = (session_dir / "samples.jsonl").read_text().splitlines()
            records = [json.loads(line) for line in lines if line.strip()]
            if args.samples:
                lo, _, hi = args.samples.partition("-")
                lo, hi = int(lo or 1), int(hi) if hi else 10**9
                records = [r for r in records if lo <= r["index"] <= hi]
                session = f"{session}_s{args.samples}"
            jobs = [(str(session_dir), rec, args.frames) for rec in records]
            results = list(ex.map(_detect, jobs))
            dets = [r[0] for r in results]
            rows = score(records, dets)
            summary[session] = report(f"{session} ({len(records)} samples)", rows)
            out_dir = out_root / session
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = "raw" if args.raw else "eval"
            save_grid(
                [r[1] for r in results],
                [f"s{rec['index']}" for rec in records],
                out_dir / f"{tag}_overlay_grid.png",
            )
            (out_dir / f"{tag}_detections.json").write_text(
                json.dumps([{"index": r["index"], **d} for r, d in zip(records, dets, strict=True)])
            )
            print(f"overlay: {out_dir / f'{tag}_overlay_grid.png'}")
    return summary


if __name__ == "__main__":
    main()
