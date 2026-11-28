import argparse
import subprocess
import sys
from pathlib import Path

import cv2

from robotics.envs.so101.cameras import (
    PERMISSION_HINT,
    CameraInfo,
    contact_sheet,
    grab_frame,
    list_cameras,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs/envs/so101_twin.yaml"
DEFAULT_OUT = REPO_ROOT / "outputs/so101_cameras"


def parse_args():
    parser = argparse.ArgumentParser(description="Identify USB cameras and name them in the config")
    parser.add_argument("--names", default="left,right,top,wrist")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-index", type=int, default=10)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="list + contact sheet, no config")
    parser.add_argument("--no-open", action="store_true", help="do not open the sheet in Preview")
    parser.add_argument(
        "--include-builtin",
        action="store_true",
        help="also list and open non-USB cameras (built-in MacBook camera, iPhone)",
    )
    return parser.parse_args()


def describe(cam: CameraInfo) -> str:
    if cam.name is None:
        return f"index {cam.index}"
    kind = "USB" if cam.is_usb else "NOT USB (built-in/phone?)"
    return f"index {cam.index}: {cam.name} [{cam.model_id}] {kind} id={cam.unique_id}"


def capture_all(cams: list[CameraInfo], args) -> dict[int, object]:
    args.out.mkdir(parents=True, exist_ok=True)
    frames = {}
    no_frames = []
    for cam in cams:
        opened, frame = grab_frame(cam.index, args.width, args.height)
        frames[cam.index] = frame
        if frame is None:
            print(f"  index {cam.index}: {'opened but no frames' if opened else 'failed to open'}")
            no_frames.append(cam.index)
            continue
        thumb = args.out / f"cam{cam.index}.jpg"
        cv2.imwrite(str(thumb), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"  index {cam.index}: {frame.shape[1]}x{frame.shape[0]} -> {thumb}")
    if no_frames and len(no_frames) == len(cams):
        print(f"\nNo camera delivered frames. {PERMISSION_HINT}")
    return frames


def save_sheet(cams: list[CameraInfo], frames: dict, args) -> Path:
    tiles = []
    for cam in cams:
        label = f"[{cam.index}] {cam.name or 'unknown'}"
        if cam.is_usb is False:
            label += " (not USB)"
        elif cam.unique_id:
            label += f" ...{cam.unique_id[-8:]}"
        frame = frames.get(cam.index)
        if frame is not None:
            label += f" {frame.shape[1]}x{frame.shape[0]}"
        tiles.append((label, frame))
    sheet_path = args.out / "sheet.jpg"
    cv2.imwrite(str(sheet_path), cv2.cvtColor(contact_sheet(tiles), cv2.COLOR_RGB2BGR))
    print(f"\nContact sheet: {sheet_path}")
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(sheet_path)], check=False)
    return sheet_path


def ask_index(role: str, by_index: dict[int, CameraInfo], taken: set[int]) -> int | None:
    while True:
        answer = input(f"Index for '{role}' (Enter = skip): ").strip()
        if not answer:
            return None
        if not answer.isdigit() or int(answer) not in by_index:
            print(f"  pick one of {sorted(by_index)}")
            continue
        index = int(answer)
        if index in taken:
            print(f"  index {index} is already assigned")
            continue
        if by_index[index].is_usb is False:
            confirm = input(f"  index {index} is not a USB camera, use it anyway? [y/N] ")
            if confirm.strip().lower() != "y":
                continue
        return index


def main() -> int:
    args = parse_args()
    roles = [name.strip() for name in args.names.split(",") if name.strip()]

    kind = "all cameras" if args.include_builtin else "USB cameras only"
    print(f"Listing cameras ({kind}, nothing opened yet)...")
    cams = list_cameras(args.max_index, include_builtin=args.include_builtin)
    if not cams:
        if args.include_builtin:
            print("No camera found.")
        else:
            print(
                "No USB camera found, or the OpenCV index mapping is unknown. "
                "--include-builtin also lists (and opens) built-in/iPhone cameras."
            )
        return 1
    for cam in cams:
        print("  " + describe(cam))
    if all(cam.unique_id is None for cam in cams):
        print(
            "  (names/unique ids unknown: device mapping failed, every index was probed; "
            "config will rely on indices only)"
        )

    print("\nGrabbing one frame per camera...")
    frames = capture_all(cams, args)
    save_sheet(cams, frames, args)

    if args.dry_run:
        return 0

    try:
        from robotics.envs.so101.config import save_cameras
    except ImportError as e:
        print(f"Cannot import save_cameras ({e}); config not written.")
        return 1

    by_index = {cam.index: cam for cam in cams}
    taken: set[int] = set()
    cameras = {}
    print("\nAssign cameras using the contact sheet:")
    for role in roles:
        index = ask_index(role, by_index, taken)
        if index is None:
            continue
        taken.add(index)
        cameras[role] = {
            "index": index,
            "unique_id": by_index[index].unique_id,
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
        }

    if not cameras:
        print("Nothing assigned, config unchanged.")
        return 0
    save_cameras(args.config, cameras)
    print(f"\nWrote cameras section to {args.config}:")
    for role, cfg in cameras.items():
        print(f"  {role}: {cfg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
