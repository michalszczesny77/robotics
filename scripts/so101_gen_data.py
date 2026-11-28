import argparse
import json
from pathlib import Path

from robotics.envs.so101.datagen import NOISE_RAD, generate, save_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Generate expert demonstrations for the task.")
    parser.add_argument("--episodes", type=int, default=2000, help="episodes to simulate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--noise", type=float, default=NOISE_RAD, help="executed action noise, rad")
    parser.add_argument("--y-min", type=float, default=None, help="keep all objects at y >= this")
    parser.add_argument(
        "--slow-mix", action="store_true", help="random execution speed limits and start poses"
    )
    parser.add_argument("--out", default="outputs/datasets/expert.npz")
    args = parser.parse_args()
    data, stats = generate(
        args.episodes, args.seed, args.workers, args.noise, args.y_min, args.slow_mix
    )
    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    save_dataset(out, data)
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    kept = len(data["ep_start"]) - 1
    print(
        f"kept {kept}/{stats['total']} episodes, {len(data['joints'])} steps, "
        f"in {stats['wall_s']:.0f}s"
    )
    print(json.dumps(stats["by_category"]))
    print(json.dumps(stats["reasons"]))


if __name__ == "__main__":
    main()
