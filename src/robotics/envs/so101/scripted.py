import math

import mujoco
import numpy as np

ARM_DOF = 5
GRASP_POINT_GRIPPER_M = np.array([0.009, 0.0, -0.088])
TOOL_TILT_RAD = -0.3
TILT_WEIGHT = 0.05
GRIPPER_OPEN = 0.45
GRIPPER_CLOSED = -0.1


def _target_rotation(yaw, pos, tilt=TOOL_TILT_RAD, radial_tilt=False):
    # radial_tilt: tilt the gripper axis in the arm plane for any yaw. The 5-DOF arm cannot tilt
    # it sideways, so the default (tilt across the jaw axis) is only reachable for yaws along the
    # tangent and costs reach at other yaws.
    radial = np.array([pos[0], pos[1], 0.0])
    radial /= np.linalg.norm(radial)
    side = radial if radial_tilt else np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    if side @ radial < 0:
        side = -side
    z = math.cos(tilt) * np.array([0.0, 0.0, 1.0]) + math.sin(tilt) * side
    x0 = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x = x0 - (x0 @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


class ScriptedArm:
    """Cartesian scripted motion of the grasp point (gripper pointing down) on a task scene."""

    def __init__(self, model, data, grasp_point_m=None):
        self.model = model
        self.grasp_point_m = (
            GRASP_POINT_GRIPPER_M if grasp_point_m is None else np.asarray(grasp_point_m, float)
        )
        self.data = data
        self.scratch = mujoco.MjData(model)
        self.gripper_body = model.body("gripper").id
        self.lo = model.jnt_range[:ARM_DOF, 0]
        self.hi = model.jnt_range[:ARM_DOF, 1]
        self.steps = 0
        self.max_penetration = 0.0
        self.min_ncon = None

    def grasp_point(self, data=None):
        data = data or self.data
        rot = data.xmat[self.gripper_body].reshape(3, 3)
        return data.xpos[self.gripper_body] + rot @ self.grasp_point_m

    def _solve(self, seed, pos, yaw, iters=100, radial_tilt=False):
        s = self.scratch
        s.qpos[:] = self.data.qpos
        s.qpos[:ARM_DOF] = seed
        target = _target_rotation(yaw, pos, radial_tilt=radial_tilt)
        soft = target[:, 0]
        if radial_tilt:
            soft = np.array([-pos[1], pos[0], 0.0]) / math.hypot(pos[0], pos[1])
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, s)
            mujoco.mj_comPos(self.model, s)
            rot = s.xmat[self.gripper_body].reshape(3, 3)
            point = s.xpos[self.gripper_body] + rot @ self.grasp_point_m
            err_pos = pos - point
            err_rot = 0.5 * sum(np.cross(rot[:, i], target[:, i]) for i in range(3))
            err_rot -= (1 - TILT_WEIGHT) * (err_rot @ soft) * soft
            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, s, jac_pos, jac_rot, point, self.gripper_body)
            jac = np.vstack([jac_pos[:, :ARM_DOF], 0.1 * jac_rot[:, :ARM_DOF]])
            err = np.concatenate([err_pos, 0.1 * err_rot])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), err)
            s.qpos[:ARM_DOF] = np.clip(s.qpos[:ARM_DOF] + step, self.lo, self.hi)
            if np.linalg.norm(step) < 1e-8:
                break
        return (
            s.qpos[:ARM_DOF].copy(),
            float(np.linalg.norm(err_pos)),
            float(np.linalg.norm(err_rot)),
        )

    def solve(self, seed, pos, yaw):
        best = None
        for k in (0, -1, 1):
            q, err_pos, err_rot = self._solve(seed, np.asarray(pos, float), yaw + k * math.pi)
            cost = err_pos + 0.1 * err_rot + 1e-2 * np.abs(q - seed).sum()
            if best is None or cost < best[0]:
                best = (cost, q, err_pos, err_rot)
        return best[1], best[2], best[3]

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        self.steps += n
        for i in range(self.data.ncon):
            self.max_penetration = max(self.max_penetration, -self.data.contact[i].dist)

    def run(self, seconds):
        self.step(max(1, round(seconds / self.model.opt.timestep)))

    def set_gripper(self, value, seconds=0.5):
        self.data.ctrl[ARM_DOF] = value
        self.run(seconds)

    def settle_gripper(self, value, max_seconds=4.0):
        self.data.ctrl[ARM_DOF] = value
        self.run(0.2)
        waited = 0.2
        while abs(self.data.qvel[ARM_DOF]) > 1e-3 and waited < max_seconds:
            self.run(0.1)
            waited += 0.1

    def joint_move(self, q_target, seconds):
        q_start = self.data.ctrl[:ARM_DOF].copy()
        n = max(1, round(seconds / self.model.opt.timestep))
        for i in range(1, n + 1):
            alpha = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self.data.ctrl[:ARM_DOF] = q_start + alpha * (q_target - q_start)
            self.step()

    def move_to(self, pos, yaw, seconds, max_seg_m=0.01):
        start = self.grasp_point()
        pos = np.asarray(pos, float)
        segments = max(1, math.ceil(np.linalg.norm(pos - start) / max_seg_m))
        seed = self.data.ctrl[:ARM_DOF].copy()
        n = max(1, round(seconds / self.model.opt.timestep))
        per_segment = max(1, n // segments)
        worst = 0.0
        for i in range(1, segments + 1):
            point = start + (pos - start) * i / segments
            q_next, err_pos, _ = self.solve(seed, point, yaw)
            worst = max(worst, err_pos)
            q_prev = self.data.ctrl[:ARM_DOF].copy()
            for j in range(1, per_segment + 1):
                self.data.ctrl[:ARM_DOF] = q_prev + (q_next - q_prev) * j / per_segment
                self.step()
            seed = q_next
        return worst


GRASP_HEIGHT_M = 0.018
CARRY_GRASP_Z_M = 0.13


def pick_and_place(arm, cube_xy, target_xy, table_z, hold_s=3.0, on_phase=None):
    def phase(name):
        if on_phase:
            on_phase(name)

    grasp_z = table_z + GRASP_HEIGHT_M
    place_z = grasp_z + 0.002
    yaw = math.atan2(cube_xy[1], cube_xy[0]) + math.pi / 2
    above = np.array([cube_xy[0], cube_xy[1], CARRY_GRASP_Z_M])

    phase("approach")
    q, _, _ = arm.solve(arm.data.ctrl[:ARM_DOF].copy(), above, yaw)
    arm.set_gripper(GRIPPER_OPEN, 0.1)
    arm.joint_move(q, 2.0)
    arm.run(0.5)
    phase("descend")
    arm.move_to([cube_xy[0], cube_xy[1], grasp_z], yaw, 1.5)
    arm.run(0.3)
    phase("grasp")
    arm.settle_gripper(GRIPPER_CLOSED)
    phase("lift")
    arm.move_to(above, yaw, 1.0)
    phase("hold")
    arm.run(hold_s)
    phase("carry")
    yaw_target = math.atan2(target_xy[1], target_xy[0]) + math.pi / 2
    arm.move_to([target_xy[0], target_xy[1], CARRY_GRASP_Z_M], yaw_target, 2.0)
    phase("place")
    arm.move_to([target_xy[0], target_xy[1], place_z], yaw_target, 1.5)
    arm.run(0.3)
    phase("release")
    arm.settle_gripper(GRIPPER_OPEN)
    phase("retreat")
    arm.move_to([target_xy[0], target_xy[1], CARRY_GRASP_Z_M], yaw_target, 1.0)
    arm.run(1.0)
    phase("done")
