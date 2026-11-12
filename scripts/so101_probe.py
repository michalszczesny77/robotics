import argparse
from pathlib import Path

import cv2

from robotics.envs.so101.arm import JOINTS, So101Arm, find_arm_ports
from robotics.envs.so101.cameras import grab_frame, list_cameras
from robotics.envs.so101.config import REPO_ROOT
from robotics.envs.so101.live import METRICS, read_torque_enabled

OUTPUT_DIR = REPO_ROOT / "outputs" / "so101_probe"


def probe_cameras(output_dir: Path, include_builtin: bool = False) -> list[tuple[str, bool]]:
    results = []
    cameras = list_cameras(include_builtin=include_builtin)
    kind = "all" if include_builtin else "USB only, --include-builtin for built-in/iPhone"
    print(f"\nCameras found ({kind}): {len(cameras)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for cam in cameras:
        opened, frame = grab_frame(cam.index)
        label = f"camera {cam.index} ({cam.name or 'unknown'}, uid {cam.unique_id})"
        if frame is None:
            print(f"  {label}: {'opened but no frame' if opened else 'failed to open'}")
            results.append((label, False))
            continue
        path = output_dir / f"{cam.index}.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"  {label}: {frame.shape[1]}x{frame.shape[0]} -> {path}")
        results.append((label, True))
    return results


def print_telemetry_table(telemetry: dict[str, dict[str, float]]) -> None:
    width = max(len(joint) for joint in JOINTS)
    print("  " + "joint".ljust(width) + "".join(f"{metric:>16}" for metric in METRICS))
    for joint in JOINTS:
        values = telemetry[joint]
        row = "".join(f"{values.get(metric, float('nan')):>16.1f}" for metric in METRICS)
        print("  " + joint.ljust(width) + row)


def probe_arm(port: str) -> list[tuple[str, bool]]:
    results = []
    arm = So101Arm(port)
    try:
        arm.connect()
        results.append((f"arm connect {port}", True))

        print("\nCalibrated ranges (deg, from EEPROM):")
        for joint, (lo, hi) in arm.calibrated_ranges_deg().items():
            print(f"  {joint:<14} {lo:8.1f} .. {hi:8.1f}")

        torque = read_torque_enabled(arm)
        print("\nTorque_Enable:", ", ".join(f"{j}={int(on)}" for j, on in torque.items()))
        if any(torque.values()):
            print("  NOTE: torque is ON on some motors (left untouched)")

        print("\nTelemetry:")
        print_telemetry_table(arm.read_telemetry())
        results.append(("arm read", True))
    except Exception as e:
        print(f"\nArm probe failed: {type(e).__name__}: {e}")
        results.append((f"arm probe {port}", False))
    finally:
        try:
            arm.disconnect()
        except Exception as e:
            print(f"Disconnect failed: {e}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only SO-101 hardware probe")
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument(
        "--include-builtin",
        action="store_true",
        help="also probe non-USB cameras (built-in MacBook camera, iPhone)",
    )
    args = parser.parse_args()

    results = []
    ports = find_arm_ports()
    print(f"Serial ports: {ports or 'none'}")
    results.append(("arm serial port found", bool(ports)))

    if not args.no_cameras:
        cams = probe_cameras(OUTPUT_DIR, args.include_builtin)
        results.append(("at least one camera", bool(cams)))
        results.extend(cams)

    if ports:
        results.extend(probe_arm(ports[0]))

    print("\nSummary:")
    for label, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    print("\nOVERALL:", "PASS" if all(ok for _, ok in results) else "FAIL")


if __name__ == "__main__":
    main()
