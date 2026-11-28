import argparse
import json
from pathlib import Path

from robotics.envs.so101.evaluation import evaluate, fixed_items, random_items, summarize
from robotics.envs.so101.task_gen import load_eval_layouts

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Pick the best checkpoint by closed-loop success.")
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--random", type=int, default=150)
    parser.add_argument("--trials", type=int, default=4, help="trials per fixed layout")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--seed", type=int, default=777, help="selection set seed (not the test seed)"
    )
    parser.add_argument("--out", default="outputs/eval/selection.json")
    args = parser.parse_args()
    items = random_items(args.random, args.seed)
    fixed = fixed_items(load_eval_layouts(), args.trials, args.seed + 1)
    rows = []
    for path in args.policies:
        random_sum = summarize(evaluate(path, items, args.workers, args.seed))
        fixed_sum = summarize(evaluate(path, fixed, args.workers, args.seed + 1))
        score = 0.5 * random_sum["success"] + 0.5 * fixed_sum["success"]
        rows.append(
            {
                "policy": path,
                "score": score,
                "random": random_sum["success"],
                "fixed": fixed_sum["success"],
            }
        )
        print(
            f"{path}: random {random_sum['success']:.3f} fixed {fixed_sum['success']:.3f}",
            flush=True,
        )
    rows.sort(key=lambda r: -r["score"])
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print("best:", rows[0]["policy"])


if __name__ == "__main__":
    main()
