"""Setup doctor for the SO-101 twin. Idempotent, hardware checks are read only. Run:
uv run python scripts/so101_setup.py [--no-hardware] [--fetch] [--config PATH]
"""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, REPO_ROOT, local_config_path
from robotics.envs.so101.sim_control import ENGAGE_KEYS, HOLD_KEYS, KEY_LEGEND

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
REQUIRED_MODULES = ("mujoco", "lerobot", "rerun", "cv2", "numpy")
SIM_CONTROL_COMMAND = "uv run mjpython scripts/so101_sim_control.py --allow-move"


def check_imports() -> tuple[str, str, str]:
    missing = []
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except Exception as e:
            missing.append(f"{module} ({type(e).__name__})")
    if missing:
        return FAIL, f"cannot import: {', '.join(missing)}", "uv sync"
    return PASS, "all importable", ""


def check_mjpython() -> tuple[str, str, str]:
    path = Path(sys.executable).parent / "mjpython"
    if path.exists():
        return PASS, str(path), ""
    return FAIL, "mjpython not found next to the venv python", "uv sync (installs mujoco)"


def check_model(cfg: dict | None, fetch: bool) -> tuple[str, str, str]:
    if cfg is None:
        return SKIP, "config did not load", "fix the config first"
    model_path = Path(cfg["twin"]["model_path"])
    if not model_path.exists() and fetch:
        print(f"      fetching model into {model_path.parent} ...")
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "so101_fetch_model.py")], cwd=REPO_ROOT
        )
        if result.returncode != 0:
            return FAIL, "model download failed", "check network, rerun with --fetch"
    if not model_path.exists():
        return FAIL, f"missing {model_path}", "uv run python scripts/so101_fetch_model.py"
    try:
        import mujoco

        mujoco.MjModel.from_xml_path(str(model_path))
    except Exception as e:
        return (
            FAIL,
            f"{model_path} does not load: {e}",
            "uv run python scripts/so101_fetch_model.py",
        )
    return PASS, str(model_path), ""


def load_checked_config(path: Path) -> tuple[dict | None, tuple[str, str, str]]:
    from robotics.envs.so101.config import load_config

    try:
        cfg = load_config(path)
    except Exception as e:
        return None, (FAIL, f"config error: {e}", f"fix {path}")
    local = local_config_path(path)
    detail = f"local override: {local}" if local.exists() else "no local override (using defaults)"
    return cfg, (PASS, detail, "")


def check_cameras(cfg: dict | None) -> tuple[str, str, str]:
    from robotics.envs.so101.cameras import PERMISSION_HINT, list_cameras, resolve_cameras

    reassign = "uv run python scripts/so101_cameras.py"
    cams = list_cameras()
    if not cams:
        return FAIL, f"no USB cameras listed. {PERMISSION_HINT}", f"plug them in, then {reassign}"
    for cam in cams:
        print(f"      index {cam.index}: {cam.name} id={cam.unique_id}")
    configured = (cfg or {}).get("cameras") or {}
    if not configured:
        return FAIL, "no cameras configured", reassign
    try:
        resolved = resolve_cameras(configured, available=cams)
    except ValueError as e:
        return FAIL, str(e), reassign
    unresolved = sorted(set(configured) - set(resolved))
    if unresolved:
        return FAIL, f"configured cameras not found: {unresolved}", reassign
    detail = ", ".join(f"{name}->index {c['index']}" for name, c in resolved.items())
    return PASS, detail, ""


def check_port() -> tuple[str, str, str, str | None]:
    from robotics.envs.so101.arm import find_arm_ports

    ports = find_arm_ports()
    if not ports:
        return FAIL, "no /dev/tty.usb* port", "plug in and power the arm, check the USB cable", None
    return PASS, ", ".join(ports), "", ports[0]


def probe_arm(port: str) -> tuple[str, str, str]:
    from robotics.envs.so101.arm import So101Arm

    arm = So101Arm(port)
    try:
        arm.connect()
        ranges = arm.calibrated_ranges_deg()
        positions = arm.read_positions_deg()
    except Exception as e:
        return FAIL, f"probe failed on {port}: {e}", "close other apps using the port, check power"
    finally:
        arm.disconnect()
    for joint, deg in positions.items():
        low, high = ranges[joint]
        print(f"      {joint:14s} {deg:8.2f} deg  calibrated [{low:.1f}, {high:.1f}]")
    return PASS, f"read {len(positions)} joints (read only)", ""


def run_checks(args) -> bool:
    results: list[tuple[str, str, str, str]] = []

    def record(name: str, outcome: tuple[str, str, str]) -> None:
        status, detail, hint = outcome
        results.append((name, status, detail, hint))
        print(f"{len(results)}. [{status}] {name}: {detail}")
        if status == FAIL and hint:
            print(f"      fix: {hint}")

    record("imports", check_imports())
    record("mjpython", check_mjpython())
    cfg, config_outcome = load_checked_config(args.config)
    record("MuJoCo model", check_model(cfg, args.fetch))
    record("config", config_outcome)
    if args.no_hardware:
        for name in ("USB cameras", "arm serial port", "arm read-only probe"):
            record(name, (SKIP, "--no-hardware", ""))
    else:
        record("USB cameras", check_cameras(cfg))
        status, detail, hint, port = check_port()
        record("arm serial port", (status, detail, hint))
        if port is None:
            record("arm read-only probe", (SKIP, "no port", ""))
        else:
            record("arm read-only probe", probe_arm(port))

    ok = all(status != FAIL for _, status, _, _ in results)
    print()
    print("All required checks passed." if ok else "Some checks FAILED, see fix hints above.")
    if ok:
        print(f"\nStart the sim control app:\n  {SIM_CONTROL_COMMAND}")
        print(KEY_LEGEND)
        print(f"(engage keycodes {sorted(ENGAGE_KEYS)}, hold keycodes {sorted(HOLD_KEYS)})")
    return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101 twin setup doctor (read only)")
    parser.add_argument("--no-hardware", action="store_true", help="skip camera and arm checks")
    parser.add_argument("--fetch", action="store_true", help="download the MuJoCo model if missing")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(0 if run_checks(parse_args()) else 1)
