import cv2
import numpy as np

from robotics.envs.so101 import hull

TABLE_Z = 0.0
INTR = {"K": np.array([[450.0, 0, 320], [0, 450.0, 240], [0, 0, 1]]), "dist": np.zeros(5)}
INTR["image_size"] = (640, 480)
BOXES = [  # centre xy, half size xyz, yaw (deg)
    ((0.26, -0.06), (0.015, 0.015, 0.015), 20),
    ((0.33, 0.05), (0.015, 0.015, 0.03), 0),
    ((0.30, -0.12), (0.02, 0.015, 0.01), -35),
]


def look_at(position, target):
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    T[:3, 3] = position
    return T


def box_corners(center_xy, half, yaw_deg):
    yaw = np.radians(yaw_deg)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    local = signs * np.array(half)
    xy = local[:, :2] @ R.T + np.array(center_xy)
    return np.column_stack([xy, local[:, 2] + half[2] + TABLE_Z])


def render_view(T_world_cam, camera="wrist"):
    T = np.linalg.inv(T_world_cam)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    fg = np.zeros((480, 640), np.uint8)
    for center_xy, half, yaw in BOXES:
        pts, _ = cv2.projectPoints(
            box_corners(center_xy, half, yaw), rvec, T[:3, 3], INTR["K"], None
        )
        cv2.fillConvexPoly(fg, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
    fg = fg.astype(bool)
    to_fg = cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 3)
    unknown = np.zeros_like(fg)
    return hull.View(camera, T_world_cam, INTR, fg, unknown, 1.0, to_fg)


def test_hull_finds_boxes_within_5mm():
    views = []
    for azimuth in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        for elevation, radius in ((0.04, 0.3), (0.25, 0.3), (0.5, 0.08)):
            position = np.array(
                [0.3 + radius * np.cos(azimuth), radius * np.sin(azimuth), elevation]
            )
            views.append(render_view(look_at(position, np.array([0.3, 0.0, 0.02]))))
    grid, shape = hull.grid_points(TABLE_Z)
    occ = hull.occupancy(hull.vote(views, grid, tol_m=0.0), shape, min_views=10)
    boxes, info = hull.components_to_boxes(occ, TABLE_Z, shrink_m=0.0)
    assert len(boxes) == len(BOXES)
    for center_xy, half, _ in BOXES:
        dist = [np.linalg.norm(b.center[:2] - np.array(center_xy)) for b in boxes]
        j = int(np.argmin(dist))
        assert dist[j] < 0.005
        assert abs(info[j]["top_z_m"] - TABLE_Z - 2 * half[2]) < 0.005
