import copy
import multiprocessing as mp
from pathlib import Path

import numpy as np

from robotics.envs.so101.rollout import run_episode
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import CATEGORIES, LayoutSampler, layout_category, x_bin
from robotics.envs.so101.task_scene import randomized_physics

POSE_NOISE_M = 0.005
X_NOISE_M = 0.003
YAW_NOISE_RAD = 0.3


def perturb_layout(layout, rng):
    out = copy.deepcopy(layout)
    jitter = lambda xy, s: tuple(float(v) for v in np.asarray(xy) + rng.normal(0, s, 2))  # noqa: E731
    out.cube_xy = jitter(layout.cube_xy, POSE_NOISE_M)
    out.cylinder_xy = jitter(layout.cylinder_xy, POSE_NOISE_M)
    out.x_xy = jitter(layout.x_xy, X_NOISE_M)
    out.cube_yaw = float(layout.cube_yaw + rng.uniform(-YAW_NOISE_RAD, YAW_NOISE_RAD))
    return out


class SpeedLimitedPolicy:
    def __init__(self, policy, speed_deg_s, hz=25.0):
        self.policy = policy
        self.max_step = float(speed_deg_s) / hz

    def reset(self):
        self.policy.reset()

    def act(self, joints_deg, scene):
        target = self.policy.act(joints_deg, scene)
        joints = np.asarray(joints_deg, np.float32)
        return joints + np.clip(target - joints, -self.max_step, self.max_step)


def _evaluate_chunk(args):
    import torch

    torch.set_num_threads(1)
    from robotics.envs.so101.bc_policy import BCPolicy

    policy_path, items, seed, replan_every, speed = args
    policy = BCPolicy.load(policy_path)
    policy.replan_every = replan_every
    if speed:
        policy = SpeedLimitedPolicy(policy, speed)
    rng = np.random.default_rng(seed)
    env = TaskEnv()
    records = []
    for name, layout in items:
        physics = randomized_physics(rng)
        out = run_episode(env, layout, physics, policy=policy, label=False, rng=rng)
        info = out["info"]
        info["name"] = name
        info["category"] = int(layout_category(layout))
        info["x_bin"] = x_bin(layout)
        info["x_xy"] = [float(v) for v in layout.x_xy]
        info["cube_xy"] = [float(v) for v in layout.cube_xy]
        records.append(info)
    return records


def evaluate(policy_path, items, workers=8, seed=0, replan_every=4, speed=None):
    """items: list of (name, layout). Returns one info dict per item, in order."""
    policy_path = str(policy_path)
    order = np.arange(len(items))
    parts = [order[i::workers] for i in range(workers)]
    jobs = [
        (policy_path, [items[j] for j in p], seed + i, replan_every, speed)
        for i, p in enumerate(parts)
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        results = pool.map(_evaluate_chunk, jobs)
    records = [None] * len(items)
    for p, recs in zip(parts, results, strict=True):
        for j, rec in zip(p, recs, strict=True):
            records[j] = rec
    return records


def random_items(n, seed):
    sampler = LayoutSampler(seed)
    return [(f"random{i}", sampler.sample()) for i in range(n)]


def fixed_items(layouts, trials, seed):
    rng = np.random.default_rng(seed)
    return [(name, perturb_layout(layout, rng)) for name, layout in layouts for _ in range(trials)]


def _rate(records):
    return float(np.mean([r["success"] for r in records])) if records else float("nan")


def _mean(records, key):
    values = [r[key] for r in records if r["success"] and not np.isnan(r[key])]
    return float(np.mean(values)) if values else float("nan")


def summarize(records) -> dict:
    out = {"n": len(records), "success": _rate(records), "by_category": {}, "by_x_bin": {}}
    for cat, name in enumerate(CATEGORIES):
        sub = [r for r in records if r["category"] == cat]
        if not sub:
            continue
        out["by_category"][name] = {
            "n": len(sub),
            "success": _rate(sub),
            "mean_max_cube_lift_m": _mean(sub, "max_carry_height_m"),
            "mean_completion_s": _mean(sub, "completion_s"),
            "max_joint_motion_deg": float(np.max([r["max_motion_deg"] for r in sub])),
        }
    for name in ("near", "mid", "far"):
        sub = [r for r in records if r["x_bin"] == name and r["category"] != 0]
        if sub:
            out["by_x_bin"][name] = {"n": len(sub), "success": _rate(sub)}
    reasons = {}
    for r in records:
        if not r["success"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    out["failures"] = reasons
    out["cells"] = cell_table(records)
    by_name = {}
    for r in records:
        by_name.setdefault(r["name"], []).append(r)
    if any(not n.startswith("random") for n in by_name):
        out["by_layout"] = {
            n: {"n": len(v), "success": _rate(v), "mean_completion_s": _mean(v, "completion_s")}
            for n, v in by_name.items()
            if not n.startswith("random")
        }
    return out


def save_json(path, data):
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float))


def record_video(policy, layout, physics, path, size=(480, 360), every=2, seed=0):
    import cv2
    import mujoco

    env = TaskEnv()
    frames = []
    state = {}

    def capture(e, step):
        if step % every:
            return
        if "renderer" not in state:
            state["renderer"] = mujoco.Renderer(e.model, height=size[1], width=size[0])
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (0.2, 0.0, 0.05)
            cam.distance, cam.azimuth, cam.elevation = 0.75, 135.0, -40.0
            state["cam"] = cam
        state["renderer"].update_scene(e.data, camera=state["cam"])
        frames.append(state["renderer"].render().copy())

    out = run_episode(
        env,
        layout,
        physics,
        policy=policy,
        label=False,
        rng=np.random.default_rng(seed),
        on_step=capture,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0 / every, size)
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    if "renderer" in state:
        state["renderer"].close()
    return out["info"]


def cell_table(records) -> dict:
    cells = {}
    for r in records:
        if r["category"] == 0 or "x_xy" not in r:
            continue
        side = "left" if r["x_xy"][1] > 0 else "right"
        key = f"{r['x_bin']}/{side}/{CATEGORIES[r['category']]}"
        cells.setdefault(key, []).append(r["success"])
    return {k: {"n": len(v), "success": float(np.mean(v))} for k, v in sorted(cells.items())}
