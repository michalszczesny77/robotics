import argparse
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from robotics.envs.so101.evaluation import (
    evaluate,
    fixed_items,
    save_json,
    summarize,
)
from robotics.envs.so101.task_gen import load_eval_layouts
from robotics.envs.so101.task_scene import TaskLayout, randomized_physics

REPO_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_XY_FAIL_M = 0.015


def _presence_ok(true_layout: TaskLayout, est: TaskLayout, key: str) -> bool:
    if key == "cube":
        return est.cube_present == true_layout.cube_present
    if key == "cylinder":
        return est.cylinder_present == true_layout.cylinder_present
    return True


def _xy_err(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def perception_failure(true_layout: TaskLayout, est: TaskLayout) -> bool:
    if not _presence_ok(true_layout, est, "cube") or not _presence_ok(true_layout, est, "cylinder"):
        return True
    if (
        true_layout.cube_present
        and _xy_err(true_layout.cube_xy, est.cube_xy) > PERCEPTION_XY_FAIL_M
    ):
        return True
    if _xy_err(true_layout.x_xy, est.x_xy) > PERCEPTION_XY_FAIL_M:
        return True
    return False


def _e2e_chunk(args):
    import torch

    torch.set_num_threads(1)
    from robotics.envs.so101 import perception
    from robotics.envs.so101.bc_policy import BCPolicy
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.rollout import run_episode
    from robotics.envs.so101.task_env import TaskEnv
    from robotics.envs.so101.task_gen import layout_category, scene_vector, x_bin
    from robotics.envs.so101.twin import So101Twin

    policy_path, items, seed, replan_every = args
    cfg = load_config()
    table_z = float(cfg["twin"]["table_z"])
    cam = perception.load_camera(cfg)
    twin = So101Twin(
        cfg["twin"]["model_path"],
        cfg["twin"].get("joint_map"),
        table_z,
        cfg["twin"].get("table_margin_m", 0.02),
    )
    joints = perception.home_joints_dict(twin)
    policy = BCPolicy.load(policy_path)
    policy.replan_every = replan_every
    rng = np.random.default_rng(seed)
    env = TaskEnv()
    records = []
    for name, layout in items:
        physics = randomized_physics(rng)
        img = perception.render_layout_image(layout, cam, table_z, seed=seed + hash(name) % 10_000)
        det = perception.detect_scene(img, cam, twin, joints, table_z)
        est = perception.to_layout(det)
        x_found = det["x"]["present"]
        if est is None:
            est = copy.deepcopy(layout)
            est.cube_present = bool(det["cube"]["present"])
            est.cylinder_present = bool(det["cylinder"]["present"])
            if det["cube"]["present"]:
                est.cube_xy = det["cube"]["xy"]
                est.cube_yaw = det["cube"]["yaw"]
            if det["cylinder"]["present"]:
                est.cylinder_xy = det["cylinder"]["xy"]
        elif not x_found:
            est = copy.deepcopy(est)
            est.x_xy = layout.x_xy
        scene_est = scene_vector(est)
        out = run_episode(
            env, layout, physics, policy=policy, label=False, rng=rng, scene=scene_est
        )
        info = out["info"]
        info["name"] = name
        info["category"] = int(layout_category(layout))
        info["x_bin"] = x_bin(layout)
        info["perception_failure"] = perception_failure(layout, est)
        info["est_cube_present"] = est.cube_present
        info["est_cylinder_present"] = est.cylinder_present
        info["det_cube_xy"] = list(est.cube_xy) if est.cube_present else None
        info["det_x_xy"] = list(est.x_xy)
        info["det_cylinder_xy"] = list(est.cylinder_xy) if est.cylinder_present else None
        info["true_cube_xy"] = list(layout.cube_xy)
        info["true_x_xy"] = list(layout.x_xy)
        if layout.cylinder_present:
            info["true_cylinder_xy"] = list(layout.cylinder_xy)
        if est.cube_present and layout.cube_present:
            info["cube_xy_err_m"] = _xy_err(layout.cube_xy, est.cube_xy)
            info["cube_yaw_err_rad"] = abs(
                (est.cube_yaw - layout.cube_yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
            )
        if layout.cylinder_present and est.cylinder_present:
            info["cylinder_xy_err_m"] = _xy_err(layout.cylinder_xy, est.cylinder_xy)
        info["x_xy_err_m"] = _xy_err(layout.x_xy, est.x_xy)
        info["cube_presence_ok"] = est.cube_present == layout.cube_present
        info["cylinder_presence_ok"] = est.cylinder_present == layout.cylinder_present
        if not info["success"] and not info["perception_failure"]:
            info["e2e_failure_kind"] = "policy_error"
        elif not info["success"] and info["perception_failure"]:
            info["e2e_failure_kind"] = "perception_error"
        else:
            info["e2e_failure_kind"] = None
        records.append(info)
    return records


def evaluate_e2e(policy_path, items, workers=8, seed=0, replan_every=4):
    policy_path = str(policy_path)
    order = np.arange(len(items))
    parts = [order[i::workers] for i in range(workers)]
    jobs = [
        (policy_path, [items[j] for j in p], seed + i, replan_every) for i, p in enumerate(parts)
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(_e2e_chunk, jobs)
    records = [None] * len(items)
    for p, recs in zip(parts, results, strict=True):
        for j, rec in zip(p, recs, strict=True):
            records[j] = rec
    return records


def _percentiles(values, ps=(50, 95)):
    if not values:
        return {f"p{p}": float("nan") for p in ps}
    arr = np.asarray(values, dtype=float)
    return {f"p{int(p)}": float(np.percentile(arr, p)) for p in ps}


def perception_stats(records) -> dict:
    cube_err = [r["cube_xy_err_m"] for r in records if r.get("cube_xy_err_m") is not None]
    cyl_err = [r["cylinder_xy_err_m"] for r in records if r.get("cylinder_xy_err_m") is not None]
    x_err = [r["x_xy_err_m"] for r in records if r.get("x_xy_err_m") is not None]
    yaw_err = [
        math.degrees(r["cube_yaw_err_rad"])
        for r in records
        if r.get("cube_yaw_err_rad") is not None
    ]
    return {
        "cube_presence_acc": float(np.mean([r["cube_presence_ok"] for r in records]))
        if records
        else 0.0,
        "cylinder_presence_acc": float(np.mean([r["cylinder_presence_ok"] for r in records]))
        if records
        else 0.0,
        "cube_xy_err_m": {
            "mean": float(np.mean(cube_err)) if cube_err else float("nan"),
            "median": float(np.median(cube_err)) if cube_err else float("nan"),
            **_percentiles(cube_err),
        },
        "cylinder_xy_err_m": {
            "mean": float(np.mean(cyl_err)) if cyl_err else float("nan"),
            "median": float(np.median(cyl_err)) if cyl_err else float("nan"),
            **_percentiles(cyl_err),
        },
        "x_xy_err_m": {
            "mean": float(np.mean(x_err)) if x_err else float("nan"),
            "median": float(np.median(x_err)) if x_err else float("nan"),
            **_percentiles(x_err),
        },
        "cube_yaw_err_deg": {
            "mean": float(np.mean(yaw_err)) if yaw_err else float("nan"),
            "median": float(np.median(yaw_err)) if yaw_err else float("nan"),
            **_percentiles(yaw_err),
        },
        "perception_fail_rate": float(np.mean([r["perception_failure"] for r in records]))
        if records
        else float("nan"),
        "n": len(records),
    }


def failure_breakdown(records) -> dict:
    kinds = {}
    for r in records:
        if r["success"]:
            continue
        kind = r.get("e2e_failure_kind") or r.get("reason", "unknown")
        kinds[kind] = kinds.get(kind, 0) + 1
    return kinds


def visible_random_items(n, seed):
    from robotics.envs.so101 import perception
    from robotics.envs.so101.config import load_config
    from robotics.envs.so101.task_gen import LayoutSampler

    cfg = load_config()
    cam = perception.load_camera(cfg)
    table_z = float(cfg["twin"].get("table_z", 0.0))
    sampler = LayoutSampler(seed)
    items = []
    while len(items) < n:
        layout = sampler.sample()
        if perception.layout_visible(layout, cam, table_z):
            items.append((f"random{len(items)}", layout))
    return items


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end sim eval: camera perception then policy."
    )
    parser.add_argument("--policy", required=True)
    parser.add_argument("--random", type=int, default=100)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--out", default="outputs/eval/e2e_eval.json")
    args = parser.parse_args()
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    result = {}
    items = visible_random_items(args.random, args.seed) if args.random else []
    e2e_random = (
        evaluate_e2e(args.policy, items, args.workers, args.seed, args.replan_every)
        if items
        else []
    )
    gt_random = (
        evaluate(args.policy, items, args.workers, args.seed, args.replan_every) if items else []
    )
    if e2e_random:
        result["e2e_random"] = summarize(e2e_random)
        result["e2e_random_perception"] = perception_stats(e2e_random)
        result["e2e_random_failures"] = failure_breakdown(e2e_random)
        result["gt_random"] = summarize(gt_random)
    fixed = fixed_items(load_eval_layouts(), args.trials, args.seed + 1) if args.trials else []
    e2e_fixed = (
        evaluate_e2e(args.policy, fixed, args.workers, args.seed + 1, args.replan_every)
        if fixed
        else []
    )
    gt_fixed = (
        evaluate(args.policy, fixed, args.workers, args.seed + 1, args.replan_every)
        if fixed
        else []
    )
    if e2e_fixed:
        result["e2e_fixed"] = summarize(e2e_fixed)
        result["e2e_fixed_perception"] = perception_stats(e2e_fixed)
        result["e2e_fixed_failures"] = failure_breakdown(e2e_fixed)
        result["gt_fixed"] = summarize(gt_fixed)
    save_json(out, result)
    for key in ("e2e_random", "e2e_fixed", "gt_random", "gt_fixed"):
        if key in result:
            print(
                key, json.dumps({k: v for k, v in result[key].items() if k != "failures"}, indent=1)
            )
    for key in ("e2e_random_perception", "e2e_fixed_perception"):
        if key in result:
            print(key, json.dumps(result[key], indent=1, default=float))


if __name__ == "__main__":
    main()
