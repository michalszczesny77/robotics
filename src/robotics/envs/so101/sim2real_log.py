import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from robotics.envs.so101.task_scene import TaskLayout
from robotics.envs.so101.twin import tip_position

REASONS = {
    "s": "success",
    "c": "cylinder_hit",
    "m": "missed_x",
    "d": "drop",
    "t": "timeout",
    "n": "no_pick",
    "u": "unsafe_stop",
    "o": "other",
}


class StopSession(Exception):
    pass


def _xy_dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class TrialLogger:
    def __init__(self, root="outputs/sim2real", date=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        day = date if date is not None else datetime.now().strftime("%Y-%m-%d")
        self.path = self.root / f"{day}.jsonl"

    def append(self, record: dict) -> None:
        row = dict(record)
        row["ts"] = datetime.now().isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()

    def load(self) -> list[dict]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows


def judge_after_run(
    before: TaskLayout,
    after: TaskLayout | None,
    x_tol_m=0.015,
    cylinder_tol_m=0.01,
) -> dict:
    out = {
        "success": None,
        "reason": "unknown",
        "cube_to_x_m": None,
        "cylinder_shift_m": None,
    }
    if after is None:
        return out
    if not after.cube_present:
        out["reason"] = "drop"
        out["success"] = False
        return out
    cube_to_x = _xy_dist(after.cube_xy, before.x_xy)
    out["cube_to_x_m"] = round(cube_to_x, 4)
    if before.cylinder_present:
        if not after.cylinder_present:
            out["reason"] = "cylinder_hit"
            out["success"] = False
            return out
        shift = _xy_dist(after.cylinder_xy, before.cylinder_xy)
        out["cylinder_shift_m"] = round(shift, 4)
        if shift > cylinder_tol_m:
            out["reason"] = "cylinder_hit"
            out["success"] = False
            return out
    if cube_to_x > x_tol_m:
        out["reason"] = "missed_x"
        out["success"] = False
        return out
    out["reason"] = "success"
    out["success"] = True
    return out


def status_default_reason(status: str) -> str | None:
    if status == "unsafe":
        return "unsafe_stop"
    if status == "timeout":
        return "timeout"
    if status == "stopped":
        return "other"
    if status == "refused":
        return "no_pick"
    return None


def apply_status_reason(judgement: dict, status: str, source: str) -> tuple[bool | None, str]:
    if source == "manual":
        success = judgement.get("success")
        if success is None:
            success = judgement["reason"] == "success"
        return success, judgement["reason"]
    forced = status_default_reason(status)
    if forced is not None:
        return forced == "success", forced
    success = judgement.get("success")
    if success is None:
        success = judgement["reason"] == "success"
    return success, judgement["reason"]


def ask_result(auto: dict, input_fn=input, print_fn=print) -> tuple[bool | None, str, str]:
    auto_reason = auto.get("reason", "unknown")
    auto_success = auto.get("success")
    print_fn(f"Auto: success={auto_success} reason={auto_reason}")
    menu = " ".join(f"{k}={v}" for k, v in REASONS.items())
    print_fn(f"Result [{menu}] Enter=accept auto, q=quit session")
    while True:
        try:
            answer = input_fn("> ").strip().lower()
        except (KeyboardInterrupt, EOFError) as exc:
            raise StopSession() from exc
        if answer == "q":
            raise StopSession()
        if answer == "":
            if auto_reason != "unknown":
                success = auto_success if auto_success is not None else auto_reason == "success"
                return success, auto_reason, "auto"
            continue
        if answer in REASONS:
            reason = REASONS[answer]
            success = reason == "success"
            return success, reason, "manual"
        print_fn("Unknown key, try again.")


def summarize_records(records) -> dict:
    by_layout: dict[str, dict] = {}
    for row in records:
        name = row.get("layout_name") or "unknown"
        bucket = by_layout.setdefault(
            name,
            {"n": 0, "successes": 0, "reasons": {}, "seconds": []},
        )
        bucket["n"] += 1
        if row.get("success"):
            bucket["successes"] += 1
        reason = row.get("reason", "unknown")
        bucket["reasons"][reason] = bucket["reasons"].get(reason, 0) + 1
        if row.get("seconds") is not None:
            bucket["seconds"].append(float(row["seconds"]))
    for bucket in by_layout.values():
        n = bucket["n"]
        bucket["rate"] = bucket["successes"] / n if n else 0.0
        secs = bucket["seconds"]
        bucket["mean_seconds"] = sum(secs) / len(secs) if secs else None
        del bucket["seconds"]
    overall_n = len(records)
    overall_ok = sum(1 for r in records if r.get("success"))
    reasons: dict[str, int] = {}
    all_secs = []
    for row in records:
        reason = row.get("reason", "unknown")
        reasons[reason] = reasons.get(reason, 0) + 1
        if row.get("seconds") is not None:
            all_secs.append(float(row["seconds"]))
    return {
        "layouts": by_layout,
        "overall": {
            "n": overall_n,
            "successes": overall_ok,
            "rate": overall_ok / overall_n if overall_n else 0.0,
            "reasons": reasons,
            "mean_seconds": sum(all_secs) / len(all_secs) if all_secs else None,
        },
    }


def cube_yaw_deg_from_edge(center_xy, edge_xy) -> float:
    dx = float(edge_xy[0]) - float(center_xy[0])
    dy = float(edge_xy[1]) - float(center_xy[1])
    yaw_rad = math.atan2(dy, dx)
    yaw_deg = math.degrees(yaw_rad) % 90.0
    return round(yaw_deg, 2)


def average_tip_xyz(
    read_joints_fn,
    tip_xyz_fn,
    duration_s=0.4,
    samples=5,
    max_joint_delta_deg=1.0,
) -> tuple[list[float], dict] | None:
    interval = duration_s / max(samples, 1)
    readings = []
    t0 = time.monotonic()
    for _ in range(samples):
        joints = read_joints_fn()
        xyz = tip_xyz_fn(joints)
        readings.append((dict(joints), list(xyz)))
        time.sleep(max(interval, 0.01))
        if time.monotonic() - t0 > duration_s + 0.2:
            break
    if len(readings) < 2:
        return None
    ref = readings[0][0]
    for joints, _ in readings[1:]:
        for k, v0 in ref.items():
            if abs(float(joints[k]) - float(v0)) > max_joint_delta_deg:
                return None
    xs = [r[1][0] for r in readings]
    ys = [r[1][1] for r in readings]
    zs = [r[1][2] for r in readings]
    mean = [sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)]
    return mean, readings[-1][0]


def write_objects_layout_yaml(
    path,
    *,
    cube_xy=None,
    cube_yaw_deg=None,
    cylinder_xy=None,
    x_xy,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {"x": {"xy": [round(float(x_xy[0]), 4), round(float(x_xy[1]), 4)]}}
    if cube_xy is not None:
        entry = {"xy": [round(float(cube_xy[0]), 4), round(float(cube_xy[1]), 4)]}
        if cube_yaw_deg is not None:
            entry["yaw_deg"] = float(cube_yaw_deg)
        data["cube"] = entry
    if cylinder_xy is not None:
        data["cylinder"] = {
            "xy": [round(float(cylinder_xy[0]), 4), round(float(cylinder_xy[1]), 4)],
        }
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def ask(prompt):
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def touch_prompt(arm, twin, tip_offset, prompt_text, print_fn=print, with_joints=False):
    while True:
        answer = ask(prompt_text)
        if answer.lower() == "q":
            sys.exit("Quit.")
        if answer.lower() == "s":
            return None

        def read_joints():
            return arm.read_positions_deg()

        def tip_xyz(joints):
            return tip_position(twin, joints, tip_offset)

        result = average_tip_xyz(read_joints, tip_xyz)
        if result is None:
            print_fn("Joints moved too much during sample, try again.")
            continue
        xyz, joints = result
        print_fn(f"  xy=({xyz[0]:+.4f}, {xyz[1]:+.4f})")
        return (xyz, joints) if with_joints else xyz


DISTANCE_BINS_CM = ((15, 20), (20, 25), (25, 30), (30, 35))


def summarize_cam_vs_touch(records):
    pairs = {}
    misses = []
    for index, rec in enumerate(records):
        for kind, touch in rec["touches"].items():
            if touch is None:
                continue
            det = rec["detections"][kind]
            if not det["present"]:
                misses.append((index, kind))
                continue
            pairs.setdefault(kind, []).append((det["xy"], touch["xy"]))
    per_kind = {}
    by_distance = {bounds: [] for bounds in DISTANCE_BINS_CM}
    for kind, items in pairs.items():
        errors = [(c[0] - t[0], c[1] - t[1]) for c, t in items]
        norms = [math.hypot(dx, dy) * 100 for dx, dy in errors]
        per_kind[kind] = {
            "count": len(items),
            "mean_cm": sum(norms) / len(norms),
            "max_cm": max(norms),
            "bias_cm": (
                sum(e[0] for e in errors) / len(errors) * 100,
                sum(e[1] for e in errors) / len(errors) * 100,
            ),
        }
        for (_, touch_xy), norm in zip(items, norms, strict=True):
            dist_cm = math.hypot(*touch_xy) * 100
            for lo, hi in DISTANCE_BINS_CM:
                if lo <= dist_cm < hi:
                    by_distance[(lo, hi)].append(norm)
    distance = {
        bounds: {"count": len(v), "mean_cm": sum(v) / len(v) if v else None}
        for bounds, v in by_distance.items()
    }
    return {"per_kind": per_kind, "by_distance": distance, "misses": misses}
