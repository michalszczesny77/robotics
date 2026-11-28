import argparse
import sys
from datetime import datetime
from pathlib import Path

from robotics.envs.so101.sim2real_log import TrialLogger, summarize_records


def parse_args():
    p = argparse.ArgumentParser(description="Summarize sim2real trial logs")
    today = datetime.now().strftime("%Y-%m-%d")
    p.add_argument(
        "--file",
        default=str(Path("outputs/sim2real") / f"{today}.jsonl"),
        help="jsonl log file",
    )
    return p.parse_args()


def print_summary(summary: dict, trials_per_layout: int = 10) -> None:
    layouts = summary["layouts"]
    if not layouts:
        print("No trial records.")
        return
    print(f"{'layout':<28} {'success':>10} {'rate':>8} {'mean_s':>8}")
    print("-" * 58)
    for name in sorted(layouts.keys()):
        row = layouts[name]
        rate = row["rate"]
        mean_s = row["mean_seconds"]
        mean_s_str = f"{mean_s:.1f}" if mean_s is not None else "-"
        print(f"{name:<28} {row['successes']:>3}/{row['n']:<6} {rate * 100:>6.1f}% {mean_s_str:>8}")
    overall = summary["overall"]
    mean_s = overall["mean_seconds"]
    mean_s_str = f"{mean_s:.1f}" if mean_s is not None else "-"
    print("-" * 58)
    print(
        f"{'overall':<28} {overall['successes']:>3}/{overall['n']:<6} "
        f"{overall['rate'] * 100:>6.1f}% {mean_s_str:>8}"
    )
    print("\nReasons (all layouts):")
    for reason, count in sorted(overall["reasons"].items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    print("\nPer layout reason breakdown:")
    for name in sorted(layouts.keys()):
        reasons = layouts[name]["reasons"]
        if not reasons:
            continue
        parts = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
        print(f"  {name}: {parts}")


def main():
    args = parse_args()
    path = Path(args.file)
    if not path.is_file():
        sys.exit(f"Missing log file: {path}")
    records = TrialLogger(root=path.parent, date=path.stem).load()
    summary = summarize_records(records)
    print(f"File: {path} ({len(records)} records)\n")
    print_summary(summary)


if __name__ == "__main__":
    main()
