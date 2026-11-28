import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from robotics.envs.so101.rollout import run_episode
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_gen import CATEGORIES, LayoutSampler
from robotics.envs.so101.task_scene import randomized_physics

NOISE_RAD = 0.006
EXEC_SPEEDS = (None, 120.0, 90.0, 60.0, 45.0)
EXEC_SPEED_PROBS = (0.3, 0.2, 0.2, 0.2, 0.1)


def scene_row(layout) -> np.ndarray:
    from robotics.envs.so101.task_gen import scene_vector

    return scene_vector(layout)


def _worker(args):
    seed, count, noise_rad, keep_failures, y_min, slow_mix = args
    sampler = LayoutSampler(seed, y_min=y_min)
    rng = np.random.default_rng(seed + 10_000)
    env = TaskEnv()
    results = []
    for _ in range(count):
        layout = sampler.sample()
        physics = randomized_physics(rng)
        speed = EXEC_SPEEDS[rng.choice(len(EXEC_SPEEDS), p=EXEC_SPEED_PROBS)] if slow_mix else None
        start_noise = 0.06 if slow_mix and rng.random() < 0.5 else 0.0
        out = run_episode(
            env,
            layout,
            physics,
            noise_rad=noise_rad,
            rng=rng,
            exec_speed_deg_s=speed,
            start_noise_rad=start_noise,
        )
        info = out["info"]
        if info["success"] or keep_failures:
            out["layout"] = layout
        else:
            out["joints"] = out["labels"] = None
            out["layout"] = layout
        results.append(out)
    return results


def generate(
    n_episodes: int,
    seed: int = 0,
    workers: int = 8,
    noise_rad: float = NOISE_RAD,
    y_min: float | None = None,
    slow_mix: bool = False,
) -> tuple[dict, dict]:
    per_worker = -(-n_episodes // (workers * 4))
    jobs = [
        (seed * 1000 + i, per_worker, noise_rad, False, y_min if i % 5 < 2 else None, slow_mix)
        for i in range(workers * 4)
    ]
    start = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        batches = pool.map(_worker, jobs, chunksize=1)
    episodes = [ep for batch in batches for ep in batch]
    stats = expert_stats(episodes)
    stats["wall_s"] = time.time() - start
    return pack(episodes), stats


def _dagger_worker(args):
    import torch

    torch.set_num_threads(1)
    from robotics.envs.so101.bc_policy import BCPolicy

    policy_path, seed, count, beta, y_min, speed, fixed = args
    from robotics.envs.so101.evaluation import SpeedLimitedPolicy, perturb_layout
    from robotics.envs.so101.task_gen import load_eval_layouts

    policy = BCPolicy.load(policy_path)
    if speed:
        policy = SpeedLimitedPolicy(policy, speed)
    sampler = LayoutSampler(seed, y_min=y_min)
    rng = np.random.default_rng(seed + 10_000)
    env = TaskEnv()
    results = []
    eval_layouts = load_eval_layouts()
    for _ in range(count):
        if fixed:
            layout = perturb_layout(eval_layouts[int(rng.integers(len(eval_layouts)))][1], rng)
        else:
            layout = sampler.sample()
        physics = randomized_physics(rng)
        out = run_episode(
            env,
            layout,
            physics,
            policy=policy,
            beta=beta,
            label=True,
            rng=rng,
            start_noise_rad=0.04,
        )
        out["layout"] = layout
        results.append(out)
    return results


REGION_Y_MIN = 0.05
DAGGER_SPEEDS = (None, None, None, 90.0)
STILL_WINDOW = 50
STILL_DEG = 1.5
KEEP_AFTER_STILL = 10
MAX_DAGGER_STEPS = 450


def stuck_cut(joints) -> int:
    n = len(joints)
    for start in range(0, n - STILL_WINDOW):
        window = joints[start : start + STILL_WINDOW]
        if np.abs(window - window[0]).max() < STILL_DEG:
            return min(start + KEEP_AFTER_STILL, n, MAX_DAGGER_STEPS)
    return min(n, MAX_DAGGER_STEPS)


def collect_dagger(
    policy_path,
    n_episodes: int,
    seed: int,
    workers: int = 8,
    beta: float = 0.0,
    region_frac: float = 0.5,
    fixed_frac: float = 0.0,
) -> tuple[dict, dict]:
    jobs_n = workers * 4
    per_job = -(-n_episodes // jobs_n)
    jobs = [
        (
            str(policy_path),
            seed * 1000 + i,
            per_job,
            beta,
            REGION_Y_MIN if i < region_frac * jobs_n else None,
            DAGGER_SPEEDS[i % len(DAGGER_SPEEDS)],
            i >= (1 - fixed_frac) * jobs_n,
        )
        for i in range(jobs_n)
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        batches = pool.map(_dagger_worker, jobs, chunksize=1)
    episodes = [ep for batch in batches for ep in batch]
    stats = expert_stats(episodes)
    for ep in episodes:
        cut = stuck_cut(ep["joints"])
        ep["joints"], ep["labels"] = ep["joints"][:cut], ep["labels"][:cut]
    return pack(episodes, only_success=False), stats


def pack(episodes: list[dict], only_success: bool = True) -> dict:
    kept = [
        ep
        for ep in episodes
        if ep["joints"] is not None and (ep["info"]["success"] or not only_success)
    ]
    lengths = np.array([len(ep["joints"]) for ep in kept], dtype=np.int64)
    ep_start = np.concatenate([[0], np.cumsum(lengths)])
    colors = [[*ep["layout"].cube_rgb, *ep["layout"].cylinder_rgb] for ep in kept]
    return {
        "joints": np.concatenate([ep["joints"] for ep in kept]).astype(np.float32),
        "actions": np.concatenate([ep["labels"] for ep in kept]).astype(np.float32),
        "ep_start": ep_start,
        "scene": np.stack([ep["scene"] for ep in kept]).astype(np.float32),
        "category": np.array([ep["info"]["category"] for ep in kept], dtype=np.int8),
        "high_path": np.array([bool(ep["info"]["high_path"]) for ep in kept]),
        "completion_s": np.array([ep["info"]["completion_s"] for ep in kept], np.float32),
        "max_carry_height_m": np.array(
            [ep["info"]["max_carry_height_m"] for ep in kept], np.float32
        ),
        "colors": np.asarray(colors, np.float32),
    }


def expert_stats(episodes: list[dict]) -> dict:
    stats = {"total": len(episodes), "success": 0, "by_category": {}, "reasons": {}}
    for name in CATEGORIES:
        stats["by_category"][name] = {"total": 0, "success": 0}
    for ep in episodes:
        info = ep["info"]
        cat = stats["by_category"][CATEGORIES[info["category"]]]
        cat["total"] += 1
        cat["success"] += int(info["success"])
        stats["success"] += int(info["success"])
        if not info["success"]:
            stats["reasons"][info["reason"]] = stats["reasons"].get(info["reason"], 0) + 1
    return stats


def save_dataset(path: Path | str, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
