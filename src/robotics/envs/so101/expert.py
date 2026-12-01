import math

import mujoco
import numpy as np

from robotics.envs.so101.scripted import (
    ARM_DOF,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
)
from robotics.envs.so101.task_env import CUBE_FLAT_UP_Z, CUBE_REST_TOL_M, TaskEnv
from robotics.envs.so101.task_gen import is_blocked

GRASP_HEIGHT_M = 0.022
# Lab 2026-11-27: the real arm sags at extension and hit the table on a joint-space approach.
# All travel happens with the gripper site >= 8 cm above the table (grasp point about 1 cm above
# the site); the arm only goes down within APPROACH_PULL_MAX_M xy of the cube or the X.
TRANSIT_LIFT_M = 0.10
APPROACH_PULL_MAX_M = 0.02
HIGH_CARRY_Z_M = 0.108
PLACE_LIFT_M = 0.002

FREE_SPEED = 0.18
CARRY_SPEED = 0.18
FINE_SPEED = 0.07
LEAD_M = 0.03
LEAD_Q = 0.12
REACH_XY_TOL_M = 0.006
XY_TOL_M = 0.004
Z_TOL_M = 0.004
RETREAT_TOL_M = 0.01
GRIPPER_CLOSE_MIN_STEPS = 6
GRIPPER_SETTLE_STEPS = 16
GRIPPER_CLOSE_MAX_STEPS = 150
GRIPPER_OPEN_MAX_STEPS = 25
# Gripper angle (model rad) above which the closed jaws hold the cube: real hold -42..-47 deg
# (sim -40 deg) is 0.09..0.19 rad, closed on nothing is -64 deg real (-0.16 rad), sim -0.1 rad.
GRIPPER_HELD_MIN_RAD = -0.03
MAX_GRASP_ATTEMPTS = 3
BOTTOM_SETTLE_STEPS = 3
DESCEND_TIMEOUT_STEPS = 75
PHASE_TIMEOUT_STEPS = 200
IK_ITERS = 300
SYNC_PLACED_M = 0.02
SYNC_FAR_M = 0.04
RETREAT_SLOW_M = 0.04
ROLL = 4
# Wrist camera cable: the roll stays within this of the home roll (a 90 deg symmetric cube always
# has a grasp face within 45 deg, the rest is margin for the roll drift while carrying).
ROLL_HOME_LIMIT_RAD = math.radians(50)
ROLL_GRASP_LIMIT_RAD = math.radians(46)
# Away from the grasp the roll drifts up to about 10 deg with the arm geometry; the per-step clamp
# to the home window absorbs that (it only turns the cube a little at the X), so the reach checks
# of the approach, carry, place and retreat poses ignore the roll.
ANY_ROLL = 2 * math.pi
# Reach: a pose counts only if the IK hits it and the gripper stays near vertical (nominal tilt
# 0.3 rad). Past that the wrist flex is at its limit and the jaws tip the cube over.
REACH_ERR_M = 2e-3
MAX_TOOL_TILT_RAD = 0.45
JOINT_MARGIN_RAD = 0.06
PULL_STEP_M = 0.005
RETREAT_MIN_LIFT_M = 0.02
HOME_STEP_RAD = 0.05
HOME_TOL_RAD = 0.06
CUBE_LOST_M = 0.06
# Wrist-camera hover refinement (real arm only, see ExpertPolicy.wrist_refiner): at the hover above
# the cube the arm stands still, the wrist camera re-measures cube xy and yaw, the grasp is
# re-planned, and this repeats until the correction is small.
MAX_REFINE_ROUNDS = 2
REFINE_DONE_XY_M = 0.003
REFINE_DONE_YAW_RAD = math.radians(4)
REFINE_MIN_STEPS = 8
REFINE_STILL_STEPS = 5
REFINE_STILL_RAD = 0.004
REFINE_TIMEOUT_STEPS = 125
# A shift above this is only trusted after a second wrist measurement at the new hover: the arm
# never descends on an unverified big correction (one extra round beyond MAX_REFINE_ROUNDS).
REFINE_BIG_XY_M = 0.008
REFINE_BIG_YAW_RAD = math.radians(8)
REFINE_VERIFY_EXTRA_ROUNDS = 1
# Real arm only (Expert.real_arm): the servos sag up to ~1 cm under load, so a waypoint is also
# done when its segment is fully commanded, the arm stands still and the grasp point is within
# STALL_ARRIVE_M. Without this each high waypoint costs the full phase timeout (8 s).
STALL_ARRIVE_M = 0.02
STALL_PLACE_XY_M = 0.01
STALL_STILL_STEPS = 5
# The way home first rises straight to the home grasp point; the joint-space sweep
# from a low pose (cube at the X) dips the jaws to the table margin.
HOME_GRASP_XY_TOL_M = 0.01
HOME_GRASP_Z_TOL_M = 0.012


def _angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def _key(pos):
    return tuple(round(float(v), 4) for v in pos)


class Expert:
    """Closed-loop scripted expert: labels the target joints from the current sim state.

    The path decision (low direct carry vs high carry over the cylinder) is made once from the
    initial object geometry. The expert is a function of the measured state and a small phase
    state, so it can relabel states visited by another controller.

    status: "active", "done", "idle" (no cube), or why it stopped and went home without the task:
    "refused_cube_reach" / "refused_x_reach" (outside the workspace), "refused_roll" (no grasp
    face inside the wrist roll window), "gave_up" (grasp missed MAX_GRASP_ATTEMPTS times).
    """

    def __init__(self, env: TaskEnv):
        self.env = env
        self.kin = env.kin
        layout = env.layout
        self.dt = env.dt
        self.tz = layout.table_z
        self.grasp_z = self.tz + GRASP_HEIGHT_M
        self.x_xy = np.asarray(layout.x_xy, float)
        self.idle = not layout.cube_present
        self.high = layout.cylinder_present and not self.idle
        if self.high:
            self.high = is_blocked(layout.cube_xy, layout.x_xy, layout.cylinder_xy)
        self.transit_z = self.tz + TRANSIT_LIFT_M
        self.carry_z = max(HIGH_CARRY_Z_M, self.transit_z) if self.high else self.transit_z
        self.cmd = env.data.ctrl[:6].copy()
        self.home_roll = float(env.home_ctrl[ROLL])
        self.q_grasp = self.cmd[:ARM_DOF].copy()
        self.lift_xy = self.approach_xy = np.asarray(layout.cube_xy, float)
        self.carry_xy = self.x_xy
        self.retreat_z = self.transit_z
        self.planned_q = {}
        self.phase = "idle" if self.idle else "reach"
        self.status = "idle" if self.idle else "active"
        self.attempts = 1
        self.phase_steps = 0
        self.settled = 0
        self.seg = None
        self.refine_enabled = False
        self.real_arm = False
        self._still = 0
        self._q_prev = None
        self._home_gp = None
        self._home_risen = False
        self.refine_round = 0
        self.refine_log = []
        self._verify_pending = False
        self._q_history = []
        self.cube_yaw = float(layout.cube_yaw)
        if self.idle:
            return
        refusal = self._plan_grasp(np.asarray(layout.cube_xy, float), layout.cube_yaw)
        if refusal is None:
            refusal = self._plan_place()
        if refusal is not None:
            self._refuse(refusal)

    def _refuse(self, reason):
        self.status = reason
        self._set_phase("refused")

    def _seeds(self, pos, roll):
        pan = -math.atan2(pos[1], pos[0])
        return (
            np.array([pan, *self.q_grasp[1:ROLL], roll]),
            np.array([pan, -0.2, 0.7, 0.95, roll]),
            np.array([pan, 0.6, -0.6, 1.3, roll]),
        )

    def _posture_ok(self, q, roll_limit):
        if abs(q[ROLL] - self.home_roll) > roll_limit:
            return False
        margin = JOINT_MARGIN_RAD
        if np.any(q[:ROLL] < self.kin.lo[:ROLL] + margin) or np.any(
            q[:ROLL] > self.kin.hi[:ROLL] - margin
        ):
            return False
        s = self.kin.scratch
        s.qpos[:ARM_DOF] = q
        mujoco.mj_kinematics(self.kin.model, s)
        up = float(s.xmat[self.kin.gripper_body][8])
        return math.acos(min(1.0, max(-1.0, up))) <= MAX_TOOL_TILT_RAD

    def _solve_pose(self, pos, seeds, roll_limit=ANY_ROLL):
        pos = np.asarray(pos, float)
        for seed in seeds:
            q, err_pos, _ = self.kin._solve(seed, pos, self._yaw(pos), IK_ITERS, radial_tilt=True)
            if err_pos <= REACH_ERR_M and self._posture_ok(q, roll_limit):
                self.planned_q[_key(pos)] = q
                return q
        return None

    def _pull_in(self, xy, z, max_pull=APPROACH_PULL_MAX_M):
        # High waypoints at far reach: move them radially toward the base until reachable.
        xy = np.asarray(xy, float)
        radius = float(np.linalg.norm(xy))
        for pull in np.arange(0.0, max_pull + 1e-9, PULL_STEP_M):
            point = np.array([*(xy * (radius - pull) / radius), z])
            if self._solve_pose(point, self._seeds(point, self.q_grasp[ROLL])) is not None:
                return point[:2]
        return None

    def _plan_grasp(self, cube_xy, cube_yaw):
        # A square cube in a parallel gripper is 90 deg symmetric: of the four grasp faces take the
        # one needing the smallest wrist roll change, never leaving the window around home roll.
        self.cube_xy = cube_xy
        self.cube_yaw = float(cube_yaw)
        goal = np.array([cube_xy[0], cube_xy[1], self.grasp_z])
        tangent = math.atan2(goal[1], goal[0]) + math.pi / 2
        roll_now = float(self.env.data.qpos[ROLL])
        seeds = self._seeds(goal, roll_now)[1:]
        best = None
        reachable = False
        for k in range(4):
            self.roll_offset = _angle_diff(cube_yaw + k * math.pi / 2, tangent)
            q = self._solve_pose(goal, seeds)
            if q is None:
                continue
            reachable = True
            if abs(q[ROLL] - self.home_roll) > ROLL_GRASP_LIMIT_RAD:
                continue
            change = abs(q[ROLL] - roll_now)
            if best is None or change < best[0]:
                best = (change, self.roll_offset, q)
        if best is None:
            self.roll_offset = 0.0
            return "refused_roll" if reachable else "refused_cube_reach"
        _, self.roll_offset, self.q_grasp = best
        self.approach_xy = self._pull_in(cube_xy, self.transit_z)
        return "refused_cube_reach" if self.approach_xy is None else None

    def _plan_place(self):
        place = np.array([self.x_xy[0], self.x_xy[1], self.grasp_z + PLACE_LIFT_M])
        if self._solve_pose(place, self._seeds(place, self.q_grasp[ROLL])) is None:
            return "refused_x_reach"
        self.carry_xy = self._pull_in(self.x_xy, self.carry_z)
        if self.carry_xy is None:
            return "refused_x_reach"
        # Retreat straight up as high as the arm reaches above the X (low at far reach).
        for z in np.arange(self.transit_z, place[2] + RETREAT_MIN_LIFT_M, -PULL_STEP_M):
            point = np.array([place[0], place[1], z])
            if self._solve_pose(point, self._seeds(point, self.q_grasp[ROLL])) is not None:
                self.retreat_z = float(z)
                break
        else:
            self.retreat_z = float(place[2] + RETREAT_MIN_LIFT_M)
        return None

    def _cube_lost(self):
        gap = self.env.cube_pos() - self.kin.grasp_point()
        return float(np.linalg.norm(gap)) > CUBE_LOST_M

    def _regrasp(self):
        if self.attempts >= MAX_GRASP_ATTEMPTS:
            self._refuse("gave_up")
            return
        self.attempts += 1
        self.refine_round = 0
        self._verify_pending = False
        cube = self.env.cube_pos()
        rot = self.env.data.xmat[self.env.cube_id].reshape(3, 3)
        refusal = self._plan_grasp(cube[:2].copy(), math.atan2(rot[1, 0], rot[0, 0]))
        if refusal is None:
            self.status = "active"
            self._set_phase("reach")
        else:
            self._refuse(refusal)

    def refine_ready(self) -> bool:
        """At the hover with the wrist camera waiting for a measurement: the arm has stood still."""
        if self.phase != "refine" or self.phase_steps < REFINE_MIN_STEPS:
            return False
        recent = self._q_history[-REFINE_STILL_STEPS:]
        if len(recent) < REFINE_STILL_STEPS:
            return False
        return float(np.ptp(np.array(recent), axis=0).max()) <= REFINE_STILL_RAD

    def apply_refinement(self, xy, yaw) -> dict:
        """Re-plan the grasp on the wrist-camera cube estimate. Returns what changed; the caller
        moves the shadow cube to xy/yaw when info["applied"]."""
        old = (self.cube_xy, self.cube_yaw, self.roll_offset, self.q_grasp, self.approach_xy)
        dxy = float(np.linalg.norm(np.asarray(xy, float) - self.cube_xy))
        dyaw = _angle_diff(yaw, self.cube_yaw)
        dyaw = (dyaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        refusal = self._plan_grasp(np.asarray(xy, float), yaw)
        if refusal is not None:
            self.cube_xy, self.cube_yaw, self.roll_offset, self.q_grasp, self.approach_xy = old
            return self.skip_refinement(f"plan {refusal}")
        self.refine_round += 1
        converged = dxy < REFINE_DONE_XY_M and abs(dyaw) < REFINE_DONE_YAW_RAD
        big = dxy > REFINE_BIG_XY_M or abs(dyaw) > REFINE_BIG_YAW_RAD
        info = {
            "applied": True,
            "dxy_m": dxy,
            "dyaw_deg": math.degrees(dyaw),
            "round": self.refine_round,
        }
        self.refine_log.append(info)
        self._verify_pending = big
        if big and self.refine_round >= MAX_REFINE_ROUNDS + REFINE_VERIFY_EXTRA_ROUNDS:
            info["reason"] = "shift still large after the verification round"
            self._refuse("refused_unverified_shift")
        elif big or not (converged or self.refine_round >= MAX_REFINE_ROUNDS):
            self._set_phase("reach")
        else:
            self._set_phase("descend")
        return info

    def skip_refinement(self, reason) -> dict:
        info = {"applied": False, "reason": reason, "round": self.refine_round}
        self.refine_log.append(info)
        if self._verify_pending:
            info["reason"] = f"{reason}; the last big shift stayed unverified"
            self._refuse("refused_unverified_shift")
        else:
            self._set_phase("descend")
        return info

    def reach_limit_m(self, xy, z):
        """Largest radius at the direction of xy where the arm still reaches height z, or None."""
        xy = np.asarray(xy, float)
        radius = float(np.linalg.norm(xy))
        if radius < 1e-6:
            return None
        for r in np.arange(radius, 0.05, -0.01):
            point = np.array([*(xy * r / radius), z])
            if self._solve_pose(point, self._seeds(point, self.q_grasp[ROLL])) is not None:
                return float(r)
        return None

    def _yaw(self, pos):
        return math.atan2(pos[1], pos[0]) + math.pi / 2 + self.roll_offset

    def _set_phase(self, name):
        self.settled = 0
        self.phase = name
        self.phase_steps = 0
        self.seg = None
        self._still = 0
        self._home_risen = False

    def _q_actual(self):
        return self.env.data.qpos[:ARM_DOF].copy()

    def _lead_limit(self, cmd, q_act):
        return q_act + np.clip(cmd - q_act, -LEAD_Q, LEAD_Q)

    def _move_cartesian(self, goal, speed):
        gp = self.kin.grasp_point()
        goal = np.asarray(goal, float)
        if self.seg is None:
            self.seg = {"start": gp.copy(), "goal": goal, "s": 0.0}
        seg = self.seg
        vec = seg["goal"] - seg["start"]
        length = float(np.linalg.norm(vec))
        seg["length"] = length
        if length < 1e-6:
            point = seg["goal"]
        else:
            direction = vec / length
            proj = float(np.clip((gp - seg["start"]) @ direction, 0.0, length))
            seg["s"] = min(seg["s"] + speed * self.dt, proj + LEAD_M, length)
            point = seg["start"] + direction * seg["s"]
        yaw = self._yaw(point)
        q, err, _ = self.kin._solve(self.cmd[:ARM_DOF], point, yaw, radial_tilt=True)
        if err > REACH_ERR_M:
            # Stalled on a joint limit at far reach: restart from the planned goal pose (same
            # branch as planned), generic seeds only when the goal was not planned.
            planned = self.planned_q.get(_key(goal))
            seeds = (planned,) if planned is not None else self._seeds(point, self.cmd[ROLL])
            for seed in seeds:
                q2, err2, _ = self.kin._solve(seed, point, yaw, radial_tilt=True)
                if err2 < err:
                    q, err = q2, err2
        self.cmd[:ARM_DOF] = self._lead_limit(q, self._q_actual())

    def _move_joints(self, q_goal, step_rad):
        q_act = self._q_actual()
        diff = q_goal - q_act
        biggest = float(np.abs(diff).max())
        scale = min(1.0, step_rad / biggest) if biggest > 0 else 1.0
        self.cmd[:ARM_DOF] = q_act + diff * scale
        return biggest

    def _reached(self, goal, xy_tol=XY_TOL_M, z_tol=Z_TOL_M):
        gp = self.kin.grasp_point()
        goal = np.asarray(goal, float)
        return float(np.linalg.norm(gp[:2] - goal[:2])) <= xy_tol and abs(gp[2] - goal[2]) <= z_tol

    def _arrived(
        self, goal, xy_tol=XY_TOL_M, z_tol=Z_TOL_M, stall_xy=STALL_ARRIVE_M, stall_z=STALL_ARRIVE_M
    ):
        # stall_xy None: the stall arrival ignores xy (vertical moves, only the height matters).
        if self._reached(goal, xy_tol, z_tol):
            return True
        seg = self.seg
        if not self.real_arm or seg is None or seg["s"] < seg.get("length", math.inf):
            return False
        if self._still < STALL_STILL_STEPS:
            return False
        gp = self.kin.grasp_point()
        goal = np.asarray(goal, float)
        if abs(gp[2] - goal[2]) > stall_z:
            return False
        return stall_xy is None or float(np.linalg.norm(gp[:2] - goal[:2])) <= stall_xy

    def _home_grasp_point(self):
        if self._home_gp is None:
            s = self.kin.scratch
            s.qpos[:] = self.env.data.qpos
            s.qpos[:ARM_DOF] = self.env.home_ctrl[:ARM_DOF]
            mujoco.mj_kinematics(self.kin.model, s)
            self._home_gp = self.kin.grasp_point(s)
        return self._home_gp

    def _gripper(self):
        return float(self.env.data.qpos[ARM_DOF])

    def _gripper_settled(self):
        return abs(float(self.env.data.qvel[ARM_DOF])) < 1e-2

    def _holding(self):
        # On the real arm the cube is not observed: an empty, settled gripper means it slipped.
        return self._gripper() >= GRIPPER_HELD_MIN_RAD or not self._gripper_settled()

    def _sync_phase(self):
        env = self.env
        if self.phase in ("idle", "refused"):
            return
        cube = env.cube_pos()
        at_x = (
            env.cube_error_m() <= SYNC_PLACED_M
            and abs(float(cube[2]) - env.rest_z) <= CUBE_REST_TOL_M
            and env.cube_up_z() >= CUBE_FLAT_UP_Z
        )
        after_place = ("release", "retreat", "home", "done")
        if at_x:
            if self.phase not in after_place:
                gp = self.kin.grasp_point()
                held = float(np.linalg.norm(cube - gp)) < CUBE_LOST_M
                closed = self._gripper() < GRIPPER_OPEN - 0.08
                self._set_phase("release" if held and closed else "retreat")
        elif self.phase in after_place:
            self._regrasp()
        elif self.phase in ("descend", "grasp"):
            gap = cube[:2] - self.kin.grasp_point()[:2]
            if float(np.linalg.norm(gap)) > SYNC_FAR_M:
                self._regrasp()

    def act(self) -> np.ndarray:
        env = self.env
        self.phase_steps += 1
        q_now = self._q_actual()
        moved = None if self._q_prev is None else float(np.abs(q_now - self._q_prev).max())
        self._still = self._still + 1 if moved is not None and moved <= REFINE_STILL_RAD else 0
        self._q_prev = q_now
        self._sync_phase()
        phase = self.phase
        if phase in ("lift", "carry", "place") and (self._cube_lost() or not self._holding()):
            self._regrasp()
            phase = self.phase
        cube = env.cube_pos()
        if phase == "idle":
            pass
        elif phase in ("reach", "refine"):
            self.cmd[ARM_DOF] = GRIPPER_OPEN
            # Straight line at height to above the cube, never a joint-space sweep through the
            # table; a low start (regrasp) first rises toward it.
            approach = [self.approach_xy[0], self.approach_xy[1], self.transit_z]
            self._move_cartesian(approach, FREE_SPEED)
            if phase == "refine":
                # Hold the hover until the wrist camera has measured (ExpertPolicy), or give up.
                self._q_history.append(self._q_actual())
                if self.phase_steps > REFINE_TIMEOUT_STEPS:
                    self.skip_refinement("hover did not settle")
            elif self._arrived(approach, xy_tol=REACH_XY_TOL_M, z_tol=0.015) or (
                self.phase_steps > PHASE_TIMEOUT_STEPS
            ):
                rounds = MAX_REFINE_ROUNDS
                if self._verify_pending:
                    rounds += REFINE_VERIFY_EXTRA_ROUNDS
                use_wrist = self.refine_enabled and self.refine_round < rounds
                self._set_phase("refine" if use_wrist else "descend")
                self._q_history = []
        elif phase == "descend":
            goal = [cube[0], cube[1], self.grasp_z]
            self._move_cartesian(goal, FINE_SPEED)
            self.settled = self.settled + 1 if self._reached(goal) else 0
            if self.settled >= BOTTOM_SETTLE_STEPS or self.phase_steps > DESCEND_TIMEOUT_STEPS:
                self._set_phase("grasp")
        elif phase == "grasp":
            self.cmd[ARM_DOF] = GRIPPER_CLOSED
            closing = self._gripper() < GRIPPER_OPEN - 0.08
            self.settled = self.settled + 1 if closing and self._gripper_settled() else 0
            if self.phase_steps >= GRIPPER_CLOSE_MAX_STEPS or self.settled >= GRIPPER_SETTLE_STEPS:
                if self._gripper() < GRIPPER_HELD_MIN_RAD:
                    self._regrasp()
                else:
                    gp = self.kin.grasp_point()
                    lift_xy = self._pull_in(gp[:2], self.carry_z)
                    self.lift_xy = gp[:2].copy() if lift_xy is None else lift_xy
                    self._set_phase("lift")
        elif phase == "lift":
            goal = [self.lift_xy[0], self.lift_xy[1], self.carry_z]
            self._move_cartesian(goal, FINE_SPEED * 1.3)
            if (
                self._arrived(goal, z_tol=0.006, stall_xy=None)
                or self.phase_steps > PHASE_TIMEOUT_STEPS
            ):
                self._set_phase("carry")
        elif phase == "carry":
            goal = [self.carry_xy[0], self.carry_xy[1], self.carry_z]
            self._move_cartesian(goal, CARRY_SPEED)
            if self._arrived(goal, xy_tol=0.006, z_tol=0.008, stall_xy=None) or (
                self.phase_steps > PHASE_TIMEOUT_STEPS
            ):
                self._set_phase("place")
        elif phase == "place":
            goal = [self.x_xy[0], self.x_xy[1], self.grasp_z + PLACE_LIFT_M]
            self._move_cartesian(goal, FINE_SPEED)
            if (
                self._arrived(goal, xy_tol=0.006, stall_xy=STALL_PLACE_XY_M)
                or self.phase_steps > PHASE_TIMEOUT_STEPS
            ):
                self._set_phase("release")
        elif phase == "release":
            self.cmd[ARM_DOF] = GRIPPER_OPEN
            steps = self.phase_steps
            if steps >= GRIPPER_OPEN_MAX_STEPS or (
                steps >= GRIPPER_CLOSE_MIN_STEPS
                and self._gripper_settled()
                and self._gripper() > 0.35
            ):
                self._set_phase("retreat")
        elif phase == "retreat":
            goal = [self.x_xy[0], self.x_xy[1], self.retreat_z]
            low = self.kin.grasp_point()[2] < self.grasp_z + RETREAT_SLOW_M
            self._move_cartesian(goal, FINE_SPEED if low else FREE_SPEED)
            if self._arrived(goal, xy_tol=0.02, z_tol=RETREAT_TOL_M, stall_xy=None) or (
                self.phase_steps > PHASE_TIMEOUT_STEPS
            ):
                self._set_phase("home")
        elif phase in ("home", "refused"):
            home = env.home_ctrl
            self.cmd[ARM_DOF] = home[ARM_DOF]
            if phase == "home" and self.real_arm and not self._home_risen:
                goal = self._home_grasp_point()
                self._move_cartesian(goal, FREE_SPEED)
                if (
                    self._arrived(goal, HOME_GRASP_XY_TOL_M, HOME_GRASP_Z_TOL_M)
                    or self.phase_steps > PHASE_TIMEOUT_STEPS
                ):
                    self._home_risen = True
                remaining = math.inf
            else:
                remaining = self._move_joints(home[:ARM_DOF], HOME_STEP_RAD)
            if phase == "home" and remaining < HOME_TOL_RAD:
                self._set_phase("done")
                self.status = "done"
        lo, hi = self.home_roll - ROLL_HOME_LIMIT_RAD, self.home_roll + ROLL_HOME_LIMIT_RAD
        self.cmd[ROLL] = min(max(float(self.cmd[ROLL]), lo), hi)
        return self.cmd.copy()
