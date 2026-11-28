"""Fit joint offsets and the tip offset from multi-posture touches of marked table points. Offline.
Labels a1..a6 = six touches of one physical point a (leading letters name the point), recorded with
so101_object_touch.py. Prints the spread now, the fit, the spread after it and a leave-one-group-out
check. Never writes the config: --write prints the yaml lines to paste into the local config.
Gauges (see robotics.envs.so101.kinematics_fit): pan is fixed unless --fit-pan; the tip azimuth
about the roll axis is held and wrist_roll takes the rotation unless --fix-roll. Run:
uv run python scripts/so101_fit_kinematics.py --name kin1 [--write] [--fit-pan] [--fix-roll]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, deep_merge, load_config
from robotics.envs.so101.kinematics_fit import (
    FIT_JOINTS,
    GROUP_PATTERN,
    TipKinematics,
    current_offsets,
    fit_kinematics,
    group_touches,
    pooled_spread,
    spread_mm,
)
from robotics.envs.so101.twin import So101Twin, tip_position

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"
SHORT = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "wflex",
    "wrist_roll": "roll",
    "tip_radial": "tip_r",
    "tip_tangential": "tip_t",
    "tip_axial": "tip_ax",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Joint and tip offsets from multi-posture touches")
    parser.add_argument("--name", help="scan name: reads outputs/scans/<name>/objects.yaml")
    parser.add_argument("--path", help="touch yaml, overrides --name")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--write", action="store_true", help="print yaml lines for the local config"
    )
    parser.add_argument("--fit-pan", action="store_true", help="free pan (not observable)")
    parser.add_argument("--fix-roll", action="store_true", help="hold wrist_roll, fit tip azimuth")
    parser.add_argument("--sigma-mm", type=float, default=1.0, help="touch noise for weighting")
    parser.add_argument("--prior-deg", type=float, default=5.0, help="offset prior sigma")
    parser.add_argument(
        "--roll-prior-deg",
        type=float,
        default=20.0,
        help="wrist_roll prior sigma; wide so a spline tooth (~14 deg) is not pulled back",
    )
    parser.add_argument("--prior-tip-mm", type=float, default=10.0, help="tip prior sigma")
    parser.add_argument("--table-sigma-mm", type=float, default=1.0, help="point z to table_z")
    parser.add_argument("--group-regex", default=GROUP_PATTERN, help="label prefix = point id")
    args = parser.parse_args()
    if not (args.name or args.path):
        parser.error("give --name or --path")
    return args


def print_spread(title, spreads):
    print(f"\n{title} [mm]")
    print("  group   n   xy_rms  xy_max   z_rms   z_max   mean_z-table_z")
    for g, s in spreads.items():
        row = f"{s['xy_rms']:7.2f} {s['xy_max']:7.2f} {s['z_rms']:7.2f} {s['z_max']:7.2f}"
        print(f"  {g:<6}{s['n']:3d} {row}   {s['z_table']:+7.2f}")
    if len(spreads) > 1:
        s = pooled_spread(list(spreads.values()))
        row = f"{s['xy_rms']:7.2f} {s['xy_max']:7.2f} {s['z_rms']:7.2f} {s['z_max']:7.2f}"
        print(f"  {'all':<6}{s['n']:3d} {row}   {s['z_table']:+7.2f}")


def print_fit(result, offsets, tip0, fit_pan, fix_roll):
    print(f"\nFit: {result.message} touch noise estimate {result.noise_mm:.2f} mm")
    print("  param            current    fitted    change      se")
    se = dict(zip(result.names, result.stderr, strict=True))
    for j in FIT_JOINTS:
        cur, new = offsets[j], result.offsets_deg[j]
        note = f"{se[j]:7.2f}" if j in se else "  fixed"
        print(f"  {j:<14} {cur:8.2f}  {new:8.2f}  {new - cur:+8.2f}  {note}   deg")
    cyl = result.tip_cyl_mm
    rows = [("tip radius", cyl["radius0"], cyl["radius"], "tip_radial")]
    rows.append(("tip axial", cyl["axial0"], cyl["axial"], "tip_axial"))
    for label, cur, new, key in rows:
        print(f"  {label:<14} {cur:8.2f}  {new:8.2f}  {new - cur:+8.2f}  {se[key]:7.2f}   mm")
    if "tip_tangential" in se:
        i = result.names.index("tip_tangential")
        t, t_se = result.values[i], se["tip_tangential"]
        print(f"  {'tip tangential':<14} {0:8.2f}  {t:8.2f}  {t:+8.2f}  {t_se:7.2f}   mm")
    for axis, cur, new in zip("xyz", tip0 * 1e3, result.tip_offset_m * 1e3, strict=True):
        print(f"  tip_offset {axis:<3} {cur:8.2f}  {new:8.2f}  {new - cur:+8.2f}            mm")
    gauge = "wrist_roll held, tip azimuth fitted" if fix_roll else "tip azimuth held"
    print(f"  gauge: {gauge}; pan {'free (prior only)' if fit_pan else 'fixed'}")
    print("\nCorrelations")
    short = [SHORT.get(n, n) for n in result.names]
    print("  " + " ".join(f"{n:>8}" for n in [""] + short))
    for n, row in zip(short, result.corr, strict=True):
        print("  " + f"{n:>8} " + " ".join(f"{v:8.2f}" for v in row))


def print_worst(result, groups, count=5):
    rows = []
    for g, tips in result.tips.items():
        for touch, tip in zip(groups[g], tips, strict=True):
            d = (tip - result.points[g]) * 1e3
            rows.append((float(np.linalg.norm(d)), touch["label"], d))
    rows.sort(key=lambda r: -r[0])
    print("\nLargest touch residuals to the fitted point [mm] (dx dy dz)")
    for norm, label, d in rows[:count]:
        print(f"  {label:<8} {norm:5.2f}   {d[0]:+6.2f} {d[1]:+6.2f} {d[2]:+6.2f}")


def yaml_overrides(result):
    tip = [round(float(v), 4) for v in result.tip_offset_m]
    joints = {j: {"offset_deg": round(float(result.offsets_deg[j]), 2)} for j in FIT_JOINTS}
    return tip, joints


def print_yaml(tip, joints):
    print("\n# configs/envs/so101_twin.local.yaml, merge into the existing twin: section")
    print("twin:")
    print(f"  tip_offset_m: [{tip[0]}, {tip[1]}, {tip[2]}]")
    print("  joint_map:")
    for j, entry in joints.items():
        print(f"    {j}: {{offset_deg: {entry['offset_deg']}}}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    tcfg = cfg["twin"]
    joint_map = tcfg.get("joint_map") or {}
    offsets = current_offsets(joint_map)
    tip0 = np.asarray(tcfg.get("tip_offset_m") or [0.0, 0.0, 0.0], float)
    table_z = float(tcfg.get("table_z", 0.0))
    path = Path(args.path) if args.path else SCANS_DIR / args.name / "objects.yaml"
    if not path.exists():
        sys.exit(f"No touches at {path}")
    groups, skipped = group_touches(yaml.safe_load(path.read_text()) or [], args.group_regex)
    if skipped:
        print(f"Skipped (no joints_deg or label not matching {args.group_regex!r}): {skipped}")
    labels = [t["label"] for ts in groups.values() for t in ts]
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    if dupes:
        print(f"WARNING: repeated labels, all touches kept: {dupes}")
    if not any(len(ts) > 1 for ts in groups.values()):
        sys.exit("Need at least one point touched from 2+ postures.")

    twin = So101Twin(tcfg["model_path"], joint_map)
    kin = TipKinematics(twin, joint_map)
    _, radius, _ = kin.tip_cylinder(tip0)
    counts = " ".join(f"{g}:{len(ts)}" for g, ts in groups.items())
    print(f"{path}: {len(labels)} touches, groups {counts}; table_z {table_z * 1e3:.1f} mm")
    r_mm = radius * 1e3
    print(
        f"tip is {r_mm:.1f} mm from the wrist_roll axis: 1 deg roll = "
        f"{r_mm * np.pi / 180:.2f} mm, 14 deg = {2 * r_mm * np.sin(np.radians(7)):.1f} mm"
    )
    for g, ts in groups.items():
        rolls = [t["joints_deg"].get("wrist_roll", 0.0) for t in ts]
        print(f"  {g}: wrist_roll {min(rolls):+.0f}..{max(rolls):+.0f} deg")
    if args.fit_pan:
        print("NOTE: pan offset is not observable from touches; it will stay at its prior.")

    def tips_with(tw, tip):
        return {
            g: np.array([tip_position(tw, t["joints_deg"], tip) for t in ts])
            for g, ts in groups.items()
        }

    before = {g: spread_mm(v, table_z) for g, v in tips_with(twin, tip0).items()}
    print_spread("Spread to group mean, current config", before)

    fit_args = {
        "fit_pan": args.fit_pan,
        "fix_roll": args.fix_roll,
        "sigma_mm": args.sigma_mm,
        "prior_deg": args.prior_deg,
        "roll_prior_deg": args.roll_prior_deg,
        "prior_tip_mm": args.prior_tip_mm,
        "table_sigma_mm": args.table_sigma_mm,
    }
    result = fit_kinematics(kin, groups, offsets, tip0, table_z, **fit_args)
    print_fit(result, offsets, tip0, args.fit_pan, args.fix_roll)
    print_worst(result, groups)

    # After-fit spread through the real code path: rounded yaml values -> merged joint_map -> twin.
    tip_out, joints_out = yaml_overrides(result)
    twin_fit = So101Twin(tcfg["model_path"], deep_merge(joint_map, joints_out))
    after_tips = tips_with(twin_fit, tip_out)
    gap = max(np.abs(after_tips[g] - result.tips[g]).max() for g in groups) * 1e3
    if gap > 0.2:
        print(f"WARNING: twin with the printed values differs from the fit by {gap:.2f} mm")
    print_spread(
        "Spread to group mean, fitted config (printed values via the twin)",
        {g: spread_mm(v, table_z) for g, v in after_tips.items()},
    )

    if len(groups) > 2:
        print("\nLeave-one-group-out: fit on the others, spread of the held-out group [mm]")
        print("  held  xy_rms now->fit   z_rms now->fit   mean_z-table now->fit   offset changes")
        for held in groups:
            train = {g: ts for g, ts in groups.items() if g != held}
            fold = fit_kinematics(kin, train, offsets, tip0, table_z, **fit_args)
            qb = kin.base_qpos([t["joints_deg"] for t in groups[held]])
            delta = np.array([fold.offsets_deg[j] - offsets[j] for j in FIT_JOINTS])
            s = spread_mm(kin.tips(qb, delta, fold.tip_offset_m), table_z)
            b = before[held]
            changes = " ".join(
                f"{SHORT[j]}{d:+.1f}" for j, d in zip(FIT_JOINTS, delta, strict=True) if d
            )
            tip_d = (fold.tip_offset_m - tip0) * 1e3
            print(
                f"  {held:<5} {b['xy_rms']:5.2f} -> {s['xy_rms']:5.2f}    "
                f"{b['z_rms']:5.2f} -> {s['z_rms']:5.2f}    "
                f"{b['z_table']:+6.2f} -> {s['z_table']:+6.2f}          "
                f"{changes} tip[{tip_d[0]:+.1f} {tip_d[1]:+.1f} {tip_d[2]:+.1f}]mm"
            )
    else:
        print("\nLeave-one-group-out needs 3+ groups, skipped.")

    if args.write:
        print_yaml(tip_out, joints_out)


if __name__ == "__main__":
    main()
