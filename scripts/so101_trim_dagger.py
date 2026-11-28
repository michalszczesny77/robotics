import argparse

import numpy as np

WINDOW = 50
STILL_DEG = 1.5
KEEP_AFTER = 10
MAX_STEPS = 450


def trim_episode(joints):
    n = len(joints)
    for start in range(0, n - WINDOW):
        window = joints[start : start + WINDOW]
        if np.abs(window - window[0]).max() < STILL_DEG:
            return min(start + KEEP_AFTER, n, MAX_STEPS)
    return min(n, MAX_STEPS)


def main():
    parser = argparse.ArgumentParser(description="Cut stuck tails from DAgger episodes.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    z = np.load(args.data)
    ep_start = z["ep_start"]
    keep = []
    lengths = []
    for e in range(len(ep_start) - 1):
        lo, hi = int(ep_start[e]), int(ep_start[e + 1])
        n = trim_episode(z["joints"][lo:hi])
        keep.append(np.arange(lo, lo + n))
        lengths.append(n)
    idx = np.concatenate(keep)
    out = {k: z[k] for k in z.files}
    out["joints"] = z["joints"][idx]
    out["actions"] = z["actions"][idx]
    out["ep_start"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez_compressed(args.out, **out)
    print(f"{len(z['joints'])} -> {len(idx)} steps, {len(lengths)} episodes")


if __name__ == "__main__":
    main()
