import argparse
import glob
import time

import cv2
import numpy as np

from robotics.envs.so101.calibration import (
    RMS_TARGET_PX,
    RMS_WARN_PX,
    BoardDetector,
    add_board_args,
    board_spec_from_args,
    board_spec_from_config,
    calibrate_intrinsics,
    draw_detection,
    intrinsics_path,
    is_novel_view,
    mean_motion_px,
    open_camera_stream,
    save_intrinsics,
    view_descriptor,
)
from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, load_config

WINDOW = "intrinsics (space grab, u undo, c calibrate, q quit)"
FIRST_FRAME_TIMEOUT_S = 10.0
KEY_ESC = 27


def parse_args(defaults):
    parser = argparse.ArgumentParser(description="Camera intrinsics from a ChArUco / chessboard")
    parser.add_argument("--camera", required=True, help="camera name from the config, e.g. top")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--views", type=int, default=20, help="views to collect")
    parser.add_argument("--min-views", type=int, default=10, help="minimum for 'c'")
    parser.add_argument("--no-auto", action="store_true", help="grab only on space")
    parser.add_argument("--novelty", type=float, default=0.08, help="auto-grab view distance")
    parser.add_argument("--still-px", type=float, default=1.0, help="max corner motion per frame")
    parser.add_argument("--images", default=None, help="calibrate from image files (glob)")
    add_board_args(parser, defaults)
    return parser.parse_args()


def report_and_save(cfg, camera, spec, views, image_size) -> None:
    result = calibrate_intrinsics(
        [v.object_points for v in views], [v.image_points for v in views], image_size
    )
    rms = result["rms_px"]
    np.set_printoptions(precision=3, suppress=True)
    print(f"\nviews used {len(result['kept_views'])}/{len(views)}", end="")
    print(f" (dropped {result['dropped_views']} outliers)" if result["dropped_views"] else "")
    print(f"K =\n{result['K']}\ndist = {result['dist']}")
    print(f"RMS reprojection error: {rms:.3f} px")
    if rms > RMS_WARN_PX:
        print(f"WARNING: RMS > {RMS_WARN_PX} px. Check --square-mm, board flatness, focus, blur.")
    elif rms > RMS_TARGET_PX:
        print(f"OK but above the {RMS_TARGET_PX} px target; more tilted / corner views help.")
    else:
        print("Good.")
    path = save_intrinsics(
        intrinsics_path(cfg, camera),
        camera,
        result["K"],
        result["dist"],
        image_size,
        rms,
        len(result["kept_views"]),
        spec,
    )
    print(f"Saved {path}")


def from_images(pattern, detector):
    views, image_size = [], None
    for path in sorted(glob.glob(pattern)):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        size = (image.shape[1], image.shape[0])
        if image_size not in (None, size):
            raise SystemExit(f"{path}: size {size} differs from {image_size}")
        image_size = size
        det = detector.detect(image)
        print(f"{path}: {'board' if det else 'no board'}")
        if det is not None:
            views.append(det)
    return views, image_size


def draw_overlay(bgr, det, views, text) -> None:
    for view in views:
        for x, y in view.image_points:
            cv2.circle(bgr, (round(float(x)), round(float(y))), 2, (255, 120, 0), -1)
    if det is not None:
        draw_detection(bgr, det)
    cv2.putText(bgr, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def capture(cfg, args, detector):
    stream = open_camera_stream(cfg, args.camera).start()
    views, descriptors = [], []
    prev, last_stamp, image_size = None, 0.0, None
    started = time.monotonic()
    print(
        f"Show the board to camera {args.camera!r}: whole image incl. corners, "
        "tilted up to ~45 deg, near and far. Hold still to auto-grab."
    )
    try:
        while True:
            rgb, stamp = stream.latest()
            if rgb is None:
                if time.monotonic() - started > FIRST_FRAME_TIMEOUT_S:
                    raise SystemExit(f"no frames from camera {args.camera!r}")
                time.sleep(0.02)
                continue
            if stamp == last_stamp:
                time.sleep(0.005)
                continue
            last_stamp = stamp
            image_size = (rgb.shape[1], rgb.shape[0])
            det = detector.detect(rgb)
            motion = mean_motion_px(prev, det) if det is not None else np.inf
            prev = det

            grab = False
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), KEY_ESC):
                return None, image_size
            if key == ord("u") and views:
                views.pop()
                descriptors.pop()
                print(f"undo, {len(views)} views")
            if key == ord("c"):
                if len(views) >= args.min_views:
                    return views, image_size
                print(f"need at least {args.min_views} views, have {len(views)}")
            if det is not None:
                descriptor = view_descriptor(det.image_points, image_size)
                if key == ord(" "):
                    grab = True
                elif not args.no_auto and motion < args.still_px:
                    grab = is_novel_view(descriptor, descriptors, args.novelty)
            if grab:
                views.append(det)
                descriptors.append(descriptor)
                print(f"grabbed view {len(views)}/{args.views} ({len(det.ids)} corners)")
                if len(views) >= args.views:
                    return views, image_size

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            status = "board" if det is not None else "no board"
            draw_overlay(bgr, det, views, f"{len(views)}/{args.views} views | {status}")
            cv2.imshow(WINDOW, bgr)
    finally:
        stream.stop()
        cv2.destroyAllWindows()


def main() -> None:
    cfg_defaults = board_spec_from_config(load_config(DEFAULT_CONFIG_PATH))
    args = parse_args(cfg_defaults)
    cfg = load_config(args.config)
    spec = board_spec_from_args(args, board_spec_from_config(cfg))
    detector = BoardDetector(spec)
    print(f"Board: {spec}")

    if args.images:
        views, image_size = from_images(args.images, detector)
    else:
        views, image_size = capture(cfg, args, detector)
    if not views or len(views) < 3:
        raise SystemExit("not enough views, nothing saved")
    report_and_save(cfg, args.camera, spec, views, image_size)


if __name__ == "__main__":
    main()
