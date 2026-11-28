"""Record a hand-guided scan of the table: camera frames + joint angles + gripper pose. Read only.
Close the MuJoCo app first (it owns the serial port). Run:
uv run python scripts/so101_scan.py --name scene01 [--hz 5] [--port PORT]
Torque is off: move the arm slowly by hand over the table. Ctrl+C stops and saves.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2

from robotics.envs.so101.arm import So101Arm, find_arm_ports
from robotics.envs.so101.calibration import calib_dir, gripper_pose
from robotics.envs.so101.cameras import CameraStream, resolve_cameras
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config
from robotics.envs.so101.live import read_torque_enabled
from robotics.envs.so101.twin import So101Twin

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANS_DIR = REPO_ROOT / "outputs/scans"
STALE_FRAME_S = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Hand-guided scan: frames + joints + gripper pose")
    parser.add_argument("--name", required=True, help="scan name, e.g. scene01")
    parser.add_argument("--hz", type=float, default=5.0, help="samples per second")
    parser.add_argument(
        "--still", action="store_true", help="save only when the arm stands still (one per stop)"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--port", default=None, help="serial port, overrides config arm.port")
    return parser.parse_args()


def resolve_port(requested):
    if requested and requested != "auto":
        return requested
    ports = find_arm_ports()
    if not ports:
        sys.exit("No arm serial port found (/dev/tty.usbmodem*). Plug in the arm or pass --port.")
    return ports[0]


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return ""


def start_cameras(cfg):
    streams = {}
    for name, cam in resolve_cameras(cfg.get("cameras")).items():
        streams[name] = CameraStream(name, cam["index"], cam["width"], cam["height"], cam["fps"])
        streams[name].start()
    deadline = time.time() + 5
    while time.time() < deadline and not all(s.latest()[0] is not None for s in streams.values()):
        time.sleep(0.1)
    missing = [n for n, s in streams.items() if s.latest()[0] is None]
    if missing:
        print(f"WARNING: no frames from {missing}, scanning without them.")
    return {n: s for n, s in streams.items() if n not in missing}


def release_torque(arm):
    if not any(read_torque_enabled(arm).values()):
        return
    print("Torque is ON. Support the arm by hand: it will drop when torque is disabled.")
    if ask("Disable torque so you can move the arm by hand? [y/N]: ") != "y":
        sys.exit("Torque left on, scan needs a hand-guided arm.")
    arm.disable_torque()


def copy_calibration(cfg, out_dir):
    src = calib_dir(cfg)
    if src.exists():
        for f in src.glob("*.yaml"):
            shutil.copy2(f, out_dir / "calib" / f.name)


def show_preview(streams):
    tiles = []
    for name, stream in streams.items():
        frame, _ = stream.latest()
        if frame is not None:
            tile = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (480, 360))
            cv2.putText(tile, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            tiles.append(tile)
    if tiles:
        cv2.imshow("scan preview", cv2.hconcat(tiles))
        cv2.waitKey(1)


STILL_DEG = 0.3  # max joint change over STILL_S to count as standing still
STILL_S = 0.6
MOVED_DEG = 3.0  # joint change since the last capture that arms the next one


def is_still(history, now):
    old = [joints for t, joints in history if now - t >= STILL_S]
    if not old:
        return False
    newest = history[-1][1]
    return max(abs(newest[k] - old[-1][k]) for k in newest) < STILL_DEG


def record(arm, twin, streams, out_dir, hz, still=False):
    log_path = out_dir / "frames.jsonl"
    period = 1.0 / (20.0 if still else hz)
    count = 0
    history, last_saved = [], None
    hint = "stop for ~1 s at each pose" if still else "move the arm SLOWLY over the table"
    print(f"\nRecording to {out_dir}: {hint}. Ctrl+C = stop.\n")
    with log_path.open("w") as log:
        try:
            while True:
                t0 = time.time()
                joints = arm.read_positions_deg()
                if still:
                    history = [(t, j) for t, j in history if t0 - t < 2 * STILL_S]
                    history.append((t0, joints))
                    moved = (
                        last_saved is None
                        or max(abs(joints[k] - last_saved[k]) for k in joints) > MOVED_DEG
                    )
                    show_preview(streams)
                    if not (moved and is_still(history, t0)):
                        time.sleep(max(0.0, period - (time.time() - t0)))
                        continue
                    last_saved = joints
                    time.sleep(0.15)  # let a fresh camera frame arrive after stopping
                    t0 = time.time()
                pose = gripper_pose(twin, joints)
                images = {}
                for name, stream in streams.items():
                    frame, stamp = stream.latest()
                    if frame is None or t0 - stamp > STALE_FRAME_S:
                        continue
                    rel = f"{name}/{count:05d}.jpg"
                    cv2.imwrite(str(out_dir / rel), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    images[name] = {"path": rel, "t": stamp}
                entry = {
                    "i": count,
                    "t": t0,
                    "joints_deg": joints,
                    "T_world_gripper": pose.tolist(),
                    "images": images,
                }
                log.write(json.dumps(entry) + "\n")
                count += 1
                show_preview(streams)
                if still:
                    print(f"  captured stop {count}, move on")
                elif count % 10 == 0:
                    print(f"  {count} samples, cameras: {sorted(images)}")
                time.sleep(max(0.0, period - (time.time() - t0)))
        except KeyboardInterrupt:
            pass
    return count


def main():
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = SCANS_DIR / args.name
    if (out_dir / "frames.jsonl").exists():
        if ask(f"{out_dir} has a scan. Overwrite it (touches kept)? [y/N]: ") != "y":
            sys.exit("Aborted.")
    for sub in ("calib", "top", "wrist", "frames.jsonl"):  # objects.yaml (touches) is kept
        path = out_dir / sub
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    (out_dir / "calib").mkdir(parents=True)

    twin = So101Twin(cfg["twin"]["model_path"], cfg["twin"].get("joint_map"))
    streams = start_cameras(cfg)
    for name in streams:
        (out_dir / name).mkdir()
    arm = So101Arm(resolve_port(args.port or cfg["arm"].get("port")))
    arm.connect()
    try:
        release_torque(arm)
        count = record(arm, twin, streams, out_dir, args.hz, args.still)
    finally:
        arm.disconnect()
        for stream in streams.values():
            stream.stop()

    copy_calibration(cfg, out_dir)
    print(f"\nSaved {count} samples to {out_dir}")


if __name__ == "__main__":
    main()
