"""Sim sweep of the scripted expert (through ExpertPolicy) over the reachable table.

Cube xy on a polar grid, five cube yaws, X sampled 0.10-0.25 m from the cube inside the same
region, plus cylinder-blocked layouts from LayoutSampler. Prints the success map and the failure
reasons and writes every episode to a JSON file.
"""

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import numpy as np

from robotics.envs.so101.task_scene import TaskLayout

R_GRID = np.round(np.arange(0.15, 0.3301, 0.02), 3)
ANGLES_DEG = range(-60, 71, 10)
YAWS = (0.0, 0.2, 0.4, 0.6, 0.8)
Y_MIN = -0.05
X_DIST = (0.10, 0.25)
R_BINS = ((0.15, 0.21), (0.21, 0.27), (0.27, 0.34))
MAX_STEPS = 700


def in_region(xy) -> bool:
    r = math.hypot(*xy)
    angle = math.degrees(math.atan2(xy[1], xy[0]))
    return R_GRID[0] <= r <= R_GRID[-1] and -60 <= angle <= 70 and xy[1] >= Y_MIN


def sample_x(cube_xy, rng):
    for _ in range(1000):
        dist = rng.uniform(*X_DIST)
        heading = rng.uniform(-math.pi, math.pi)
        x_xy = (cube_xy[0] + dist * math.cos(heading), cube_xy[1] + dist * math.sin(heading))
        if in_region(x_xy):
            return x_xy
    raise RuntimeError(f"no X for cube {cube_xy}")


def grid_layouts(seed):
    rng = np.random.default_rng(seed)
    layouts = []
    for r in R_GRID:
        for angle in ANGLES_DEG:
            theta = math.radians(angle)
            cube_xy = (float(r * math.cos(theta)), float(r * math.sin(theta)))
            if cube_xy[1] < Y_MIN:
                continue
            for yaw in YAWS:
                x_xy = sample_x(cube_xy, rng)
                layouts.append(
                    TaskLayout(cube_xy=cube_xy, cube_yaw=yaw, x_xy=x_xy, cylinder_present=False)
                )
    return layouts


def blocked_layouts(n, seed):
    from robotics.envs.so101.task_gen import BLOCKED, LayoutSampler

    sampler = LayoutSampler(seed=seed)
    return [sampler.sample(BLOCKED) for _ in range(n)]


def _load_expert_class(path):
    spec = importlib.util.spec_from_file_location("expert_override", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Expert


def run_episode(job):
    layout, expert_path = job
    from robotics.envs.so101 import expert_policy
    from robotics.envs.so101.rollout import POLICY_TAIL_STEPS
    from robotics.envs.so101.task_env import TaskEnv
    from robotics.envs.so101.task_gen import scene_vector

    if expert_path:
        expert_policy.Expert = _load_expert_class(expert_path)
    env = TaskEnv()
    env.reset(layout)
    policy = expert_policy.ExpertPolicy()
    policy.reset()
    scene = scene_vector(layout)
    home_roll = float(env.home_ctrl[4])
    start_roll = float(env.data.qpos[4])
    max_roll_home = max_roll_change = 0.0
    tail = 0
    for _ in range(MAX_STEPS):
        target = policy.act(env.joints_deg(), scene)
        env.step(env.real_to_model(target))
        roll = float(env.data.qpos[4])
        max_roll_home = max(max_roll_home, abs(roll - home_roll))
        max_roll_change = max(max_roll_change, abs(roll - start_roll))
        if env.done_step is not None and env.at_home():
            tail += 1
            if tail >= POLICY_TAIL_STEPS:
                break
    out = env.outcome()
    status = getattr(policy.expert, "status", "n/a")
    reason = out["reason"]
    if not out["success"] and status not in ("active", "done", "idle", "n/a"):
        reason = status
    return {
        "cube_xy": [round(float(v), 4) for v in layout.cube_xy],
        "cube_yaw": float(layout.cube_yaw),
        "x_xy": [round(float(v), 4) for v in layout.x_xy],
        "cylinder": bool(layout.cylinder_present),
        "cylinder_xy": [round(float(v), 4) for v in layout.cylinder_xy],
        "cube_r": round(math.hypot(*layout.cube_xy), 4),
        "x_r": round(math.hypot(*layout.x_xy), 4),
        "success": bool(out["success"]),
        "reason": reason,
        "status": status,
        "returned_home": bool(out["returned_home"]),
        "completion_s": float(out["completion_s"]),
        "max_roll_from_home_deg": math.degrees(max_roll_home),
        "max_roll_change_deg": math.degrees(max_roll_change),
    }


def _rate(rows):
    ok = sum(r["success"] for r in rows)
    return f"{ok}/{len(rows)} ({100 * ok / max(1, len(rows)):.0f}%)"


def summarize(rows, label):
    print(f"== {label}: {_rate(rows)} success")
    grid = [r for r in rows if not r["cylinder"]]
    blocked = [r for r in rows if r["cylinder"]]
    print(f"grid {_rate(grid)}, blocked {_rate(blocked)}")
    for name, key in (("cube r", "cube_r"), ("X r", "x_r")):
        parts = []
        for lo, hi in R_BINS:
            sel = [r for r in rows if lo <= r[key] < hi]
            parts.append(f"{lo:.2f}-{hi:.2f}: {_rate(sel)}")
        print(f"by {name}: " + ", ".join(parts))
    print("reasons:", dict(Counter(r["reason"] for r in rows).most_common()))
    print(
        "max wrist roll: from home {:.1f} deg, change {:.1f} deg, >50 deg from home: {}".format(
            max(r["max_roll_from_home_deg"] for r in rows),
            max(r["max_roll_change_deg"] for r in rows),
            sum(r["max_roll_from_home_deg"] > 50 for r in rows),
        )
    )
    print("success map (grid, cube cells: successes of the 5 yaws, '-' outside the region):")
    print("   r\\deg " + " ".join(f"{a:>4d}" for a in ANGLES_DEG))
    for radius in R_GRID:
        cells = []
        for angle in ANGLES_DEG:
            sel = [
                r
                for r in grid
                if abs(r["cube_r"] - radius) < 1e-3
                and abs(math.degrees(math.atan2(r["cube_xy"][1], r["cube_xy"][0])) - angle) < 0.5
            ]
            cells.append(f"{sum(r['success'] for r in sel)}/{len(sel)}" if sel else "   -")
        print(f"  {radius:.2f}  " + " ".join(f"{c:>4s}" for c in cells))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--blocked", type=int, default=60, help="number of LayoutSampler blocked cases")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expert", default=None, help="file with an alternative Expert class")
    p.add_argument("--out", default="outputs/expert_sweep.json")
    p.add_argument("--label", default="expert sweep")
    args = p.parse_args()
    layouts = grid_layouts(args.seed) + blocked_layouts(args.blocked, args.seed)
    jobs = [(layout, args.expert) for layout in layouts]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(run_episode, jobs, chunksize=4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    summarize(rows, args.label)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
