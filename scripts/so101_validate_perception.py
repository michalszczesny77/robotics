import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.perception import (
    LABEL_TO_KIND,
    detect_from_frames,
    detect_scene,
    home_joints_dict,
    layout_visible,
    load_camera,
    load_scan_top_frames,
    overlay,
    render_layout_image,
    touch_xy,
    undistort_image,
)
from robotics.envs.so101.task_gen import LayoutSampler
from robotics.envs.so101.task_scene import TaskLayout

REPO = Path(__file__).resolve().parents[1]
SCANS = REPO / "outputs" / "scans"
EVAL_DIR = REPO / "outputs" / "eval"
REAL_OVERLAY_DIR = REPO / "outputs" / "perception" / "real_overlays"
FIXED_LAYOUTS = REPO / "configs/envs/so101_eval_layouts.yaml"

TRUSTWORTHY_SCENES = {
    "scene04": ("cube", "cylinder"),
    "scene03": ("cylinder",),
    "offsety": ("cube", "cylinder"),
    "rogi_v2": ("cube", "cylinder"),
    "rogi_planszy": ("cube", "cylinder"),
}
UNTRUSTWORTHY_NOTE = {
    "scene01": "green cube lying; touch is surface not centre",
    "scene01b": "same as scene01",
    "scene02": "tower (cylinder on wood cube); wood cube standing behind",
    "scene03": "red/green cubes; green near base; only cylinder trusted",
}


def parse_args():
    p = argparse.ArgumentParser(description="Validate top-camera perception")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--real", action="store_true")
    mode.add_argument("--sim", type=int, metavar="N")
    mode.add_argument("--fixed", action="store_true", help="Evaluate so101_eval_layouts.yaml")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--all-layouts",
        action="store_true",
        help="Include layouts not fully visible from the top camera (default: visible only)",
    )
    p.add_argument("--trials", type=int, default=10, help="Noisy renders per fixed layout")
    return p.parse_args()


def cm(err_m):
    return 100.0 * float(err_m)


def yaw_err_mod90(a, b):
    d = abs(a - b) % (np.pi / 2)
    return min(d, np.pi / 2 - d)


def _layout_summary(layout):
    return {
        "cube_present": layout.cube_present,
        "cube_xy": layout.cube_xy,
        "cylinder_present": layout.cylinder_present,
        "cylinder_xy": layout.cylinder_xy,
        "x_xy": layout.x_xy,
        "cube_yaw_deg": round(math.degrees(layout.cube_yaw), 1),
    }


def _layout_from_entry(entry):
    kw = {
        "cube_present": entry.get("cube_present", True),
        "cylinder_present": entry.get("cylinder_present", True),
        "cube_xy": tuple(entry["cube_xy"]),
        "cylinder_xy": tuple(entry.get("cylinder_xy", (0.295, 0.20))),
        "x_xy": tuple(entry["x_xy"]),
        "cube_yaw": float(entry.get("cube_yaw", 0.0)),
    }
    return TaskLayout(**kw)


def _score_detection(layout, det, seed):
    layout_truth = {
        "cube": layout.cube_present,
        "cylinder": layout.cylinder_present,
        "x": True,
    }
    row = {"seed": seed, "presence_ok": {}, "xy_err_cm": {}, "yaw_err_deg": None}
    fail = False
    for key in layout_truth:
        ok = int(det[key]["present"]) == layout_truth[key]
        row["presence_ok"][key] = ok
        if not ok:
            fail = True
    confusions = []
    if layout.cube_present and det["cylinder"]["present"] and not det["cube"]["present"]:
        confusions.append("cube_as_cylinder")
    if layout.cylinder_present and det["cube"]["present"] and not det["cylinder"]["present"]:
        confusions.append("cylinder_as_cube")
    if layout.cube_present and det["cube"]["present"] and det["cylinder"]["present"]:
        d_cc = math.hypot(
            det["cube"]["xy"][0] - layout.cylinder_xy[0],
            det["cube"]["xy"][1] - layout.cylinder_xy[1],
        )
        d_cy = math.hypot(
            det["cylinder"]["xy"][0] - layout.cube_xy[0],
            det["cylinder"]["xy"][1] - layout.cube_xy[1],
        )
        if d_cc < 0.025 and d_cy < 0.025:
            confusions.append("swap")
    if layout.cube_present and det["cube"]["present"]:
        e = math.hypot(
            det["cube"]["xy"][0] - layout.cube_xy[0], det["cube"]["xy"][1] - layout.cube_xy[1]
        )
        row["xy_err_cm"]["cube"] = cm(e)
        row["yaw_err_deg"] = math.degrees(yaw_err_mod90(det["cube"]["yaw"], layout.cube_yaw))
    if layout.cylinder_present and det["cylinder"]["present"]:
        e = math.hypot(
            det["cylinder"]["xy"][0] - layout.cylinder_xy[0],
            det["cylinder"]["xy"][1] - layout.cylinder_xy[1],
        )
        row["xy_err_cm"]["cylinder"] = cm(e)
    if det["x"]["present"]:
        e = math.hypot(det["x"]["xy"][0] - layout.x_xy[0], det["x"]["xy"][1] - layout.x_xy[1])
        row["xy_err_cm"]["x"] = cm(e)
    diag = None
    if fail or confusions or any(v is not None and v > 2.0 for v in row["xy_err_cm"].values()):
        diag = {
            "layout": _layout_summary(layout),
            "det": {
                "cube": det["cube"],
                "cylinder": det["cylinder"],
                "x": det["x"],
            },
            "confusions": confusions,
            "presence_ok": row["presence_ok"],
            "xy_err_cm": row["xy_err_cm"],
        }
    return row, fail, confusions, diag


def _aggregate(rows, confusions, n_layouts, visible_only):
    pres = {"cube": [], "cylinder": [], "x": []}
    xy_errs = {"cube": [], "cylinder": [], "x": []}
    yaw_errs = []
    for row in rows:
        for key in pres:
            pres[key].append(row["presence_ok"][key])
        if row["yaw_err_deg"] is not None:
            yaw_errs.append(row["yaw_err_deg"])
        for key, val in row["xy_err_cm"].items():
            xy_errs[key].append(val)

    def stats(vals):
        if not vals:
            return {}
        a = np.array(vals)
        return {
            "mean_cm": float(a.mean()),
            "median_cm": float(np.median(a)),
            "p95_cm": float(np.quantile(a, 0.95)),
            "max_cm": float(a.max()),
            "n": int(len(a)),
        }

    return {
        "n_layouts": n_layouts,
        "n_trials": len(rows),
        "visible_only": visible_only,
        "presence_accuracy": {k: float(np.mean(v)) if v else 0.0 for k, v in pres.items()},
        "xy_error_cm": {k: stats(v) for k, v in xy_errs.items()},
        "cube_yaw_deg": stats(yaw_errs),
        "confusions": confusions,
        "swap_count": sum(1 for c in confusions if c == "swap"),
        "confusion_count": len(confusions),
    }


def run_real(cfg, twin, cam, table_z, n_frames):
    rows = []
    REAL_OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    for scan_dir in sorted(
        p for p in SCANS.iterdir() if p.is_dir() and (p / "objects.yaml").exists()
    ):
        if scan_dir.name == "chwytak01" or not (scan_dir / "frames.jsonl").exists():
            continue
        truth = yaml.safe_load((scan_dir / "objects.yaml").read_text())
        batches = load_scan_top_frames(scan_dir, n_frames)
        if not batches:
            continue
        images = [undistort_image(im, cam) for im, _ in batches]
        joints_list = [j for _, j in batches]
        det = detect_from_frames(images, cam, twin, joints_list[len(joints_list) // 2], table_z)
        mid = images[len(images) // 2]
        ovl = overlay(mid, det, cam, table_z)
        cv2.imwrite(str(REAL_OVERLAY_DIR / f"{scan_dir.name}.png"), ovl)
        trusted_kinds = TRUSTWORTHY_SCENES.get(scan_dir.name)
        for entry in truth:
            label = entry["label"]
            if label not in LABEL_TO_KIND:
                continue
            kind = LABEL_TO_KIND[label]
            gt = touch_xy(entry)
            surface = entry.get("tip_fix") == "approx"
            trustworthy = trusted_kinds is not None and kind in trusted_kinds and not surface
            pred = det[kind]
            row = {
                "scene": scan_dir.name,
                "label": label,
                "kind": kind,
                "surface_touch": surface,
                "trustworthy": trustworthy,
                "present": pred["present"],
                "err_cm": None,
            }
            if pred["present"]:
                err = math.hypot(pred["xy"][0] - gt[0], pred["xy"][1] - gt[1])
                row["err_cm"] = cm(err)
            rows.append(row)
    trust_rows = [r for r in rows if r["trustworthy"]]
    errs = [r["err_cm"] for r in trust_rows if r["err_cm"] is not None]
    by_kind = {}
    for kind in ("cube", "cylinder"):
        ke = [r["err_cm"] for r in trust_rows if r["kind"] == kind and r["err_cm"] is not None]
        by_kind[kind] = {
            "n": len(ke),
            "median_cm": float(np.median(ke)) if ke else None,
            "p95_cm": float(np.quantile(ke, 0.95)) if ke else None,
        }
    summary = {
        "mode": "real",
        "trustworthy_scenes": TRUSTWORTHY_SCENES,
        "untrustworthy_notes": UNTRUSTWORTHY_NOTE,
        "n_rows": len(rows),
        "n_trust_rows": len(trust_rows),
        "mean_err_cm_trusted": float(np.mean(errs)) if errs else None,
        "median_err_cm_trusted": float(np.median(errs)) if errs else None,
        "per_kind_trusted_cm": by_kind,
        "rows": rows,
        "overlay_dir": str(REAL_OVERLAY_DIR),
    }
    return summary


def run_sim(cfg, twin, cam, table_z, n, seed, all_layouts):
    sampler = LayoutSampler(seed=seed)
    joints = home_joints_dict(twin)
    rows = []
    confusions = []
    failures = []
    attempts = 0
    max_attempts = n * 80
    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        layout = sampler.sample()
        if not all_layouts and not layout_visible(layout, cam, table_z):
            continue
        img_seed = seed + len(rows) + 1000 * attempts
        img = render_layout_image(layout, cam, table_z, seed=img_seed)
        det = detect_scene(img, cam, twin, joints, table_z)
        row, fail, case_conf, diag = _score_detection(layout, det, img_seed)
        rows.append(row)
        confusions.extend(case_conf)
        if diag is not None:
            failures.append(diag)
    agg = _aggregate(rows, confusions, len(rows), visible_only=not all_layouts)
    summary = {
        "mode": "sim",
        **agg,
        "sampler_attempts": attempts,
        "failure_count": len(failures),
        "failures": failures[:40],
        "caveat": "MuJoCo pinhole render; zero distortion on sim images.",
    }
    return summary


def run_fixed(cfg, twin, cam, table_z, seed, trials):
    joints = home_joints_dict(twin)
    data = yaml.safe_load(FIXED_LAYOUTS.read_text())
    rows = []
    confusions = []
    failures = []
    per_layout = []
    for li, entry in enumerate(data["layouts"]):
        layout = _layout_from_entry(entry)
        layout_rows = []
        for t in range(trials):
            img_seed = seed + 5000 * li + t
            img = render_layout_image(layout, cam, table_z, seed=img_seed, noise=True)
            det = detect_scene(img, cam, twin, joints, table_z)
            row, fail, case_conf, diag = _score_detection(layout, det, img_seed)
            rows.append(row)
            layout_rows.append(row)
            confusions.extend(case_conf)
            if diag is not None:
                failures.append({**diag, "layout_name": entry["name"], "trial": t})
        per_layout.append({"name": entry["name"], "n_trials": trials, "rows": layout_rows})
    agg = _aggregate(rows, confusions, len(data["layouts"]), visible_only=True)
    return {
        "mode": "fixed",
        **agg,
        "layouts": [e["name"] for e in data["layouts"]],
        "trials_per_layout": trials,
        "per_layout": per_layout,
        "failure_count": len(failures),
        "failures": failures[:40],
    }


def print_table(summary):
    if summary["mode"] == "real":
        print(f"real validation ({summary['n_rows']} rows, {summary['n_trust_rows']} trusted)")
        print(f"  trusted median xy cm: {summary['median_err_cm_trusted']}")
        for kind, st in summary["per_kind_trusted_cm"].items():
            if st["n"]:
                med, p95 = st["median_cm"], st["p95_cm"]
                print(f"  {kind} trusted: n={st['n']} median={med:.2f} p95={p95:.2f}")
        for note, text in summary["untrustworthy_notes"].items():
            print(f"  skip {note}: {text}")
        for r in summary["rows"]:
            if not r.get("trustworthy"):
                continue
            err = f"{r['err_cm']:.2f} cm" if r["err_cm"] is not None else "n/a"
            print(f"  {r['scene']:12} {r['label']:10} present={r['present']} err={err} trusted")
        print(f"  overlays: {summary['overlay_dir']}")
    else:
        vis = summary.get("visible_only", False)
        label = summary["mode"]
        print(
            f"{label} validation n_layouts={summary['n_layouts']} trials={summary['n_trials']} "
            f"visible_only={vis}"
        )
        if summary.get("sampler_attempts"):
            print(f"  sampler attempts: {summary['sampler_attempts']}")
        print(f"  presence: {summary['presence_accuracy']}")
        for k, st in summary["xy_error_cm"].items():
            if st:
                med, p95, mx = st["median_cm"], st["p95_cm"], st["max_cm"]
                print(f"  {k} xy cm: n={st['n']} median={med:.3f} p95={p95:.3f} max={mx:.3f}")
        yaw = summary.get("cube_yaw_deg") or {}
        if yaw:
            print(
                f"  cube yaw deg: median={yaw.get('median_cm', 0):.2f} "
                f"p95={yaw.get('p95_cm', 0):.2f}"
            )
        print(
            f"  confusions: {summary.get('confusion_count', 0)} "
            f"swaps={summary.get('swap_count', 0)}"
        )
        print(f"  failures logged: {summary['failure_count']}")
        for f in summary.get("failures", [])[:8]:
            print(f"    layout={f.get('layout_name') or f.get('layout')}")
            d = f["det"]
            print(f"    det cube={d['cube']} cyl={d['cylinder']} x={d['x']}")
            if f.get("confusions"):
                print(f"    confusions={f['confusions']}")
            if f.get("xy_err_cm"):
                print(f"    xy_err_cm={f['xy_err_cm']}")
        if summary.get("caveat"):
            print(f"  {summary['caveat']}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    from robotics.envs.so101.twin import So101Twin

    twin = So101Twin(
        cfg["twin"]["model_path"], cfg["twin"].get("joint_map"), cfg["twin"]["table_z"]
    )
    table_z = float(cfg["twin"]["table_z"])
    cam = load_camera(cfg)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if args.real:
        summary = run_real(cfg, twin, cam, table_z, args.frames)
        path = EVAL_DIR / "perception_real.json"
    elif args.fixed:
        summary = run_fixed(cfg, twin, cam, table_z, args.seed, args.trials)
        path = EVAL_DIR / "perception_fixed.json"
    else:
        summary = run_sim(cfg, twin, cam, table_z, args.sim, args.seed, args.all_layouts)
        path = EVAL_DIR / f"perception_sim_{args.sim}.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    print_table(summary)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
