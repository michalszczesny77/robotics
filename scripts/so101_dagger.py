import argparse
import json
from pathlib import Path

from robotics.envs.so101.bc_policy import train
from robotics.envs.so101.datagen import collect_dagger, save_dataset
from robotics.envs.so101.evaluation import evaluate, fixed_items, random_items, summarize
from robotics.envs.so101.task_gen import load_eval_layouts

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def main():
    parser = argparse.ArgumentParser(description="DAgger rounds with the scripted expert.")
    parser.add_argument("--policy", required=True, help="starting policy.pt")
    parser.add_argument("--data", nargs="+", required=True, help="expert dataset npz files")
    parser.add_argument("--out", required=True, help="output dir for rounds")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=1500, help="rollout episodes per round")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--beta", type=float, default=0.3, help="expert mixing in round 1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-random", type=int, default=200)
    parser.add_argument("--start-round", type=int, default=1)
    parser.add_argument("--scene-noise-m", type=float, default=0.005)
    parser.add_argument("--yaw-noise-rad", type=float, default=0.09)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--region-frac", type=float, default=0.4)
    parser.add_argument("--fixed-frac", type=float, default=0.0)
    parser.add_argument("--eval-seed", type=int, default=777)
    args = parser.parse_args()
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = [str(resolve(p)) for p in args.data]
    policy = str(resolve(args.policy))
    for r in range(1, args.start_round):
        data.append(str(out / f"dagger_r{r}.npz"))
        policy = str(out / f"round{r}" / "policy.pt")
    for r in range(args.start_round, args.rounds + 1):
        beta = args.beta if r == 1 else 0.0
        batch, stats = collect_dagger(
            policy, args.episodes, 100 + r, args.workers, beta, args.region_frac, args.fixed_frac
        )
        npz = out / f"dagger_r{r}.npz"
        save_dataset(npz, batch)
        data.append(str(npz))
        print(
            f"round {r}: policy rollouts {stats['success']}/{stats['total']} success,"
            f" {len(batch['joints'])} new steps",
            flush=True,
        )
        round_dir = out / f"round{r}"
        best = train(
            data,
            round_dir,
            epochs=args.epochs,
            lr=args.lr,
            init=policy,
            patience=8,
            scene_noise_m=args.scene_noise_m,
            yaw_noise_rad=args.yaw_noise_rad,
            weight_decay=args.weight_decay,
            balance=True,
            ema_decay=args.ema,
        )
        policy = str(round_dir / "policy.pt")
        items = random_items(args.eval_random, args.eval_seed)
        random_summary = summarize(evaluate(policy, items, args.workers, args.eval_seed))
        fixed = fixed_items(load_eval_layouts(), 10, 778)
        fixed_summary = summarize(evaluate(policy, fixed, args.workers, 778))
        summary = {
            "round": r,
            "rollout_success": stats["success"] / stats["total"],
            "val_loss": best,
            "random": random_summary,
            "fixed": fixed_summary,
        }
        (round_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print(
            f"round {r}: val {best:.4f} random {random_summary['success']:.3f} "
            f"fixed {fixed_summary['success']:.3f} "
            + json.dumps(
                {k: round(v["success"], 3) for k, v in random_summary["by_category"].items()}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
