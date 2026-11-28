import argparse
import json
from pathlib import Path

import numpy as np

from robotics.envs.so101.evaluation import (
    evaluate,
    fixed_items,
    random_items,
    record_video,
    save_json,
    summarize,
)
from robotics.envs.so101.task_gen import load_eval_layouts
from robotics.envs.so101.task_scene import randomized_physics

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Closed-loop sim evaluation of a trained policy.")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--random", type=int, default=300, help="random layouts")
    parser.add_argument("--trials", type=int, default=10, help="trials per fixed eval layout")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--speed-limit-deg-s", type=float, default=None)
    parser.add_argument("--videos", type=int, default=0, help="videos per outcome kind")
    parser.add_argument("--out", default="outputs/eval/policy_eval.json")
    args = parser.parse_args()
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    result = {}
    items = random_items(args.random, args.seed) if args.random else []
    records = (
        evaluate(
            args.policy, items, args.workers, args.seed, args.replan_every, args.speed_limit_deg_s
        )
        if items
        else []
    )
    if records:
        result["random"] = summarize(records)
        result["random_records"] = records
    fixed = fixed_items(load_eval_layouts(), args.trials, args.seed + 1) if args.trials else []
    records_fixed = (
        evaluate(
            args.policy,
            fixed,
            args.workers,
            args.seed + 1,
            args.replan_every,
            args.speed_limit_deg_s,
        )
        if fixed
        else []
    )
    if records_fixed:
        result["fixed"] = summarize(records_fixed)
        result["fixed_records"] = records_fixed
    save_json(out, result)
    for key in ("random", "fixed"):
        if key in result:
            print(key, json.dumps({k: v for k, v in result[key].items()}, indent=1, default=float))
    if args.videos:
        from robotics.envs.so101.bc_policy import BCPolicy

        policy = BCPolicy.load(args.policy)
        policy.replan_every = args.replan_every
        video_dir = out.parent / (out.stem + "_videos")
        rng = np.random.default_rng(args.seed)
        picked = {"success": 0, "failure": 0}
        pool = items + fixed
        for name, layout in pool:
            if all(v >= args.videos for v in picked.values()):
                break
            physics = randomized_physics(rng)
            kind = "success"
            tmp = video_dir / "tmp.mp4"
            info = record_video(policy, layout, physics, tmp, seed=args.seed)
            kind = "success" if info["success"] else "failure"
            if picked[kind] >= args.videos:
                tmp.unlink()
                continue
            tmp.rename(video_dir / f"{kind}_{picked[kind]}_{name}_{info['reason']}.mp4")
            picked[kind] += 1


if __name__ == "__main__":
    main()
