import argparse

from robotics.envs.so101.bc_policy import train


def parse_args():
    p = argparse.ArgumentParser(description="Train SO-101 behaviour-cloning chunk policy")
    p.add_argument("--data", nargs="+", required=True, help="npz dataset paths")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--init", default=None, help="optional policy.pt for warm start")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--scene-noise-m", type=float, default=0.0, help="object xy noise on inputs")
    p.add_argument("--yaw-noise-rad", type=float, default=0.0, help="cube yaw noise on inputs")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--balance", action="store_true", help="sample episodes by category/X cell")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights, 0 = off")
    p.add_argument("--save-every", type=int, default=0, help="also keep policy_epochNNNN.pt")
    return p.parse_args()


def main():
    args = parse_args()
    train(
        args.data,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        init=args.init,
        hidden=args.hidden,
        layers=args.layers,
        save_every=args.save_every,
        scene_noise_m=args.scene_noise_m,
        yaw_noise_rad=args.yaw_noise_rad,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        balance=args.balance,
        ema_decay=args.ema,
    )


if __name__ == "__main__":
    main()
