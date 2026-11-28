"""Recompute touch positions with the current config (joint offsets + tip_offset_m). Entries with
joints_deg are recomputed from the raw touches (objects_raw.yaml, saved from objects.yaml when
missing); entries without joints keep their position and get tip_fix: approx. Offline. Run:
uv run python scripts/so101_fix_touches.py [--name scene03]   (default: every scan)
"""

import argparse
from pathlib import Path

import yaml

from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.twin import So101Twin, tip_position

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"


def parse_args():
    parser = argparse.ArgumentParser(description="Recompute touch positions from joints")
    parser.add_argument("--name", default=None, help="scan name, default all scans")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    return parser.parse_args()


def read_touches(path):
    return yaml.safe_load(path.read_text()) if path.exists() else []


def fix_scan(scan_dir, twin, tip_offset):
    current_path = scan_dir / "objects.yaml"
    raw_path = scan_dir / "objects_raw.yaml"
    current = read_touches(current_path)
    if not any("joints_deg" in t for t in current + read_touches(raw_path)):
        print(f"{scan_dir.name}: no joints, skipped")
        return
    if not raw_path.exists():
        raw_path.write_text(yaml.safe_dump(current, sort_keys=False))
    previous = {t["label"]: t for t in current}
    fixed = []
    for touch in read_touches(raw_path):
        if "joints_deg" in touch:
            new = {**touch, "xyz_m": tip_position(twin, touch["joints_deg"], tip_offset)}
            new.pop("tip_fix", None)
        else:
            new = {**previous.get(touch["label"], touch), "tip_fix": "approx"}
        old_xyz = previous.get(touch["label"], touch)["xyz_m"]
        flag = new.get("tip_fix", "")
        print(f"{scan_dir.name} {touch['label']}: {old_xyz} -> {new['xyz_m']} {flag}")
        fixed.append(new)
    current_path.write_text(yaml.safe_dump(fixed, sort_keys=False))


def main():
    args = parse_args()
    cfg = load_config(args.config)
    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    tip_offset = cfg["twin"].get("tip_offset_m")
    names = (
        [args.name]
        if args.name
        else sorted(p.parent.name for p in SCANS_DIR.glob("*/objects*.yaml"))
    )
    for name in dict.fromkeys(names):
        fix_scan(SCANS_DIR / name, twin, tip_offset)


if __name__ == "__main__":
    main()
