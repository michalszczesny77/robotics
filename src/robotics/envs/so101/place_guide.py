import math
import time

import cv2
import numpy as np

from robotics.envs.so101 import perception as P

OK_CM = 1.0
GHOST = (255, 0, 255)
ARROW = (0, 140, 255)
TEXT = (40, 40, 40)
GOOD = (0, 200, 0)
BAD = (0, 0, 255)
ENTER_KEYS = (13, 10)
QUIT_KEYS = (ord("q"), 27)


def project(points, cam):
    pix = [P.world_to_pixel(p[:2], p[2], cam["K"], cam["T_world_cam"]) for p in points]
    if any(q is None for q in pix):
        return None
    return np.array(pix, np.int32)


def x_bar_outline(xy, angle, table_z):
    along = np.array([math.cos(angle), math.sin(angle)]) * P.X_BAR_HALF_L
    perp = np.array([-math.sin(angle), math.cos(angle)]) * P.X_BAR_HALF_W
    c = np.array(xy, float)
    corners = [c - along - perp, c + along - perp, c + along + perp, c - along + perp]
    return [[p[0], p[1], table_z] for p in corners]


def draw_ghosts(img, layout, cam, table_z):
    cube = project(P._top_face_points_cube(layout.cube_xy, layout.cube_yaw, table_z), cam)
    if layout.cube_present and cube is not None:
        cv2.polylines(img, [cube], True, GHOST, 2, cv2.LINE_AA)
    if layout.cylinder_present:
        cyl = project(P._top_face_points_cylinder(layout.cylinder_xy, table_z), cam)
        if cyl is not None:
            cv2.polylines(img, [cyl], True, GHOST, 2, cv2.LINE_AA)
    for angle in (math.pi / 4, -math.pi / 4):
        bar = project(x_bar_outline(layout.x_xy, angle, table_z), cam)
        if bar is not None:
            cv2.polylines(img, [bar], True, GHOST, 2, cv2.LINE_AA)


def object_status(det, layout):
    targets = [
        ("cube", layout.cube_xy, layout.cube_present),
        ("x", layout.x_xy, True),
        ("cylinder", layout.cylinder_xy, layout.cylinder_present),
    ]
    rows = []
    for name, xy, wanted in targets:
        item = det[name]
        if not wanted:
            rows.append(
                (name, "remove it" if item["present"] else "absent OK", not item["present"])
            )
            continue
        if not item["present"]:
            rows.append((name, "not seen", False))
            continue
        err = 100 * math.hypot(xy[0] - item["xy"][0], xy[1] - item["xy"][1])
        ok = err <= OK_CM
        hint = "OK" if ok else "off, follow the orange arrow"
        rows.append((name, f"{err:.1f} cm {hint}", ok))
    return rows


def draw_arrows(img, det, layout, cam, table_z):
    for name, xy in (
        ("cube", layout.cube_xy),
        ("x", layout.x_xy),
        ("cylinder", layout.cylinder_xy),
    ):
        item = det[name]
        if not item["present"]:
            continue
        a = P.world_to_pixel(item["xy"], table_z, cam["K"], cam["T_world_cam"])
        b = P.world_to_pixel(xy, table_z, cam["K"], cam["T_world_cam"])
        if a and b and math.dist(a, b) > 3:
            cv2.arrowedLine(
                img,
                (int(a[0]), int(a[1])),
                (int(b[0]), int(b[1])),
                ARROW,
                2,
                cv2.LINE_AA,
                tipLength=0.3,
            )


def annotate(frame, det, layout, name, cam, table_z, help_text="q quit"):
    out = P.overlay(frame, det, cam, table_z)
    draw_ghosts(out, layout, cam, table_z)
    draw_arrows(out, det, layout, cam, table_z)
    rows = object_status(det, layout)
    all_ok = all(ok for _, _, ok in rows)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, f"{name}  ({help_text})", (8, 18), font, 0.5, TEXT, 1, cv2.LINE_AA)
    for i, (obj, text, ok) in enumerate(rows):
        colour = GOOD if ok else BAD
        cv2.putText(out, f"{obj}: {text}", (8, 40 + 20 * i), font, 0.5, colour, 1, cv2.LINE_AA)
    if all_ok:
        cv2.putText(out, "ALL PLACED", (8, 110), font, 0.7, GOOD, 2, cv2.LINE_AA)
    return out, rows, all_ok


def guide_until_placed(stream, cam, twin, joints, table_z, layout, name, window="so101 watch"):
    """Live ghosts overlay; returns "placed" (Enter), "skip" (s) or "quit" (q/Esc)."""
    print(f"Place the objects on the magenta outlines in the '{window}' window.")
    print("Press Enter in that window when done (s = skip layout, q or Esc = quit).")
    while True:
        frame, _ts = stream.latest()
        if frame is None:
            time.sleep(0.05)
            continue
        frame = P.live_frame_to_bgr(frame, cam)
        det = P.detect_scene(frame, cam, twin, joints, table_z)
        out, _rows, _ok = annotate(
            frame, det, layout, name, cam, table_z, help_text="Enter = placed, s skip, q quit"
        )
        cv2.imshow(window, out)
        key = cv2.waitKey(1) & 0xFF
        if key in ENTER_KEYS:
            return "placed"
        if key == ord("s"):
            return "skip"
        if key in QUIT_KEYS:
            return "quit"
