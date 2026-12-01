import math

import numpy as np

from robotics.envs.so101 import perception
from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.safety import clamp_to_ranges

WORKSPACE_R_M = (perception.MIN_OBJECT_RADIUS_M, 0.30)
WORKSPACE_Y_MAX_M = 0.30
WORKSPACE_X_MIN_M = 0.08
MASK_GROW_PX = 8
PATH_STEP_DEG = 2.0
PARK_MIN_CLEARANCE_M = 0.06
RANGE_MARGIN_DEG = 5.0
RANGE_CHECK_MOVE_DEG = 0.5

# Parking poses as overrides of the home pose, real-arm degrees. Chosen offline on the twin by
# projecting the arm into the top camera (workspace_mask / occlusion_fraction): at home the arm
# covers 33 % of the reachable table. Pose 1 swings the folded arm to the +y side (the camera
# side, 2 % left), pose 2 is the zero-overlap fallback. Both stay above the table margin on a
# straight joint move from home.
CLEAR_VIEW_OVERRIDES = (
    {"shoulder_pan": 70.0, "shoulder_lift": -95.0},
    {"shoulder_pan": -52.0, "shoulder_lift": -87.0, "elbow_flex": -48.0, "wrist_flex": 49.0},
)


def clear_view_poses(twin) -> list[np.ndarray]:
    from robotics.envs.so101.policy_runner import home_real_deg

    home = home_real_deg(twin)
    poses = []
    for override in CLEAR_VIEW_OVERRIDES:
        pose = home.copy()
        for name, value in override.items():
            pose[JOINTS.index(name)] = value
        poses.append(pose)
    return poses


def workspace_mask(cam, table_z, step=2) -> np.ndarray:
    # Table pixels where a task object can sit: reachable annulus in front of the base.
    w, h = cam["size"]
    K, T = cam["K"], cam["T_world_cam"]
    mask = np.zeros((h, w), bool)
    r_lo, r_hi = WORKSPACE_R_M
    for v in range(0, h, step):
        for u in range(0, w, step):
            xy = perception.pixel_to_world_xy(u, v, K, T, table_z)
            if xy is None:
                continue
            x, y = xy
            if (
                x >= WORKSPACE_X_MIN_M
                and abs(y) <= WORKSPACE_Y_MAX_M
                and r_lo <= math.hypot(x, y) <= r_hi
            ):
                mask[v : v + step, u : u + step] = True
    return mask


def occlusion_fraction(twin, joints_deg, cam, workspace, grow_px=MASK_GROW_PX) -> float:
    # Share of the workspace pixels the arm covers (arm silhouette grown like the detector's).
    total = int(workspace.sum())
    if total == 0:
        return 0.0
    arm = perception.arm_mask(twin, joints_deg, cam, grow_px=grow_px)
    return float((arm & workspace).sum()) / total


def as_joint_dict(pose_deg) -> dict:
    return {j: float(v) for j, v in zip(JOINTS, pose_deg, strict=True)}


def path_is_safe(twin, start_deg, goal_deg, step_deg=PATH_STEP_DEG, check_goal_range=True) -> bool:
    # Straight joint-space move: every interpolated pose must keep the table margin (the
    # sim home itself lies past a model joint limit, so returning home skips the range check).
    start = np.asarray(start_deg, dtype=np.float64)
    goal = np.asarray(goal_deg, dtype=np.float64)
    if check_goal_range and not twin.in_model_range(as_joint_dict(goal)):
        return False
    steps = max(2, int(math.ceil(float(np.max(np.abs(goal - start))) / step_deg)))
    for k in range(steps + 1):
        pose = start + (goal - start) * (k / steps)
        if twin.table_clearance_m(as_joint_dict(pose)) < twin.table_margin_m:
            return False
    return True


def pose_is_parkable(twin, pose_deg, home_deg) -> bool:
    joints = as_joint_dict(pose_deg)
    return (
        twin.in_model_range(joints)
        and twin.table_clearance_m(joints) >= PARK_MIN_CLEARANCE_M
        and path_is_safe(twin, home_deg, pose_deg)
    )


def _target_inside_ranges(arm, start_deg, target_deg, margin_deg) -> bool:
    # Only the joints the pose moves are checked: clamping them into the calibrated range (with
    # the safety margin) must leave the target unchanged.
    ranges = arm.calibrated_ranges_deg()
    target = as_joint_dict(target_deg)
    clamped = clamp_to_ranges(target, ranges, margin_deg)
    change = np.abs(np.asarray(target_deg, float) - np.asarray(start_deg, float))
    return all(
        abs(clamped[j] - target[j]) < 1e-6
        for j, c in zip(JOINTS, change, strict=True)
        if c > RANGE_CHECK_MOVE_DEG
    )


def move_clear(
    arm, twin, target_deg, stop_event=None, print_fn=print, range_margin_deg=RANGE_MARGIN_DEG
) -> bool:
    # Autonomous move at the home speed (20 deg/s). A side pose is skipped when the calibrated
    # ranges (with margin) would clamp it, or when the straight path would dip under the table
    # margin from where the arm is now; every step also passes the twin's pose safety.
    from robotics.envs.so101.policy_runner import home_real_deg, move_to_home, pose_step_check

    target = np.asarray(target_deg, dtype=np.float64)
    to_home = bool(np.allclose(target, home_real_deg(twin), atol=1e-6))
    measured = arm.read_positions_deg()
    start = np.array([measured[j] for j in JOINTS], dtype=np.float64)
    if not to_home and not _target_inside_ranges(arm, start, target, range_margin_deg):
        print_fn("Clear view: pose is outside the calibrated joint ranges, skipping it.")
        return False
    if not path_is_safe(twin, start, target, check_goal_range=not to_home):
        print_fn("Clear view: straight move would pass too close to the table, not moving.")
        return False
    travel = float(np.max(np.abs(target - start)))
    print_fn(
        f"AUTONOMOUS MOVE: arm goes to {'home' if to_home else 'a clear-view pose'} "
        f"(largest joint change {travel:.0f} deg, 20 deg/s). Press Enter or Ctrl+C to stop."
    )
    return bool(
        move_to_home(
            arm,
            target,
            stop_event=stop_event,
            print_fn=print_fn,
            step_check=pose_step_check(twin),
        )
    )


CUBE_ARM_MARGIN_PX = 25


def cube_near_arm(
    twin, joints_deg, cam, cube_xy, table_z, margin_px=CUBE_ARM_MARGIN_PX, cube_h_m=0.015
) -> bool:
    # A cube seen right beside the arm silhouette may be clipped by it (wrong centre).
    uv = perception.world_to_pixel(cube_xy, table_z + cube_h_m, cam["K"], cam["T_world_cam"])
    if uv is None:
        return False
    arm = perception.arm_mask(twin, joints_deg, cam, grow_px=margin_px)
    h, w = arm.shape
    u, v = int(round(uv[0])), int(round(uv[1]))
    return 0 <= u < w and 0 <= v < h and bool(arm[v, u])
