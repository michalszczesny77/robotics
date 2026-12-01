import math
from collections import deque

import mujoco
import numpy as np

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.expert import PLACE_LIFT_M, Expert
from robotics.envs.so101.scripted import ARM_DOF
from robotics.envs.so101.task_env import TaskEnv
from robotics.envs.so101.task_scene import TaskLayout

HELD_PHASES = ("lift", "carry", "place")
PLACED_PHASES = ("release", "retreat", "home", "done")
VELOCITY_WINDOW = 4


def layout_from_scene(scene, table_z=None) -> TaskLayout:
    scene = np.asarray(scene, dtype=np.float64)
    default = TaskLayout()
    cube_present = bool(scene[0] > 0.5)
    cylinder_present = bool(scene[4] > 0.5)
    kwargs = {
        "cube_present": cube_present,
        "cube_xy": (float(scene[1]), float(scene[2])) if cube_present else default.cube_xy,
        "cube_yaw": float(scene[3]),
        "cylinder_present": cylinder_present,
        "cylinder_xy": (
            (float(scene[5]), float(scene[6])) if cylinder_present else default.cylinder_xy
        ),
        "x_xy": (float(scene[7]), float(scene[8])),
    }
    if table_z is not None:
        kwargs["table_z"] = float(table_z)
    return TaskLayout(**kwargs)


class ExpertPolicy:
    """Scripted expert behind the BCPolicy interface (reset / act(obs_deg, scene) -> target deg).

    The expert runs on a shadow sim that is driven only by the measured joints and the perceived
    layout. The cube is not observed: it is assumed to stay at its perceived pose until the grasp
    closes, to move with the gripper while carried, to fall on the table under the gripper when
    the gripper angle says it slipped out, and to sit on the X after release.
    """

    replan_every = 1

    def __init__(
        self, twin=None, table_z=None, wrist_refiner=None, print_fn=print, grasp_point_m=None
    ):
        self.twin = twin
        self.grasp_point_m = grasp_point_m
        self.table_z = table_z
        # wrist_refiner(joints_deg dict, prior_xy, prior_yaw) -> estimate dict or None (real arm).
        self.wrist_refiner = wrist_refiner
        self.print_fn = print_fn
        self.env = None
        self.expert = None
        self.reset()

    def reset(self):
        self.env = None
        self.expert = None
        self._scene = None
        self._grip_history = deque(maxlen=VELOCITY_WINDOW + 1)
        self._cube_offset = None
        self._cube_qpos = None

    @property
    def status(self):
        return self.expert.status if self.expert is not None else "idle"

    def _build(self, scene):
        layout = layout_from_scene(scene, self.table_z)
        self.env = TaskEnv(self.twin, self.grasp_point_m)
        self.env.reset(layout)
        model = self.env.model
        joint = model.body_jntadr[self.env.cube_id]
        adr = int(model.jnt_qposadr[joint])
        self._cube_qpos = slice(adr, adr + 3)
        self.expert = Expert(self.env)
        self.expert.refine_enabled = self.wrist_refiner is not None
        self.expert.real_arm = self.twin is not None
        self._scene = np.asarray(scene, dtype=np.float32).copy()
        self._grip_history.clear()
        self._cube_offset = None

    def _sync_shadow(self, obs_deg):
        env = self.env
        data = env.data
        q = env.real_to_model(obs_deg)
        data.qpos[:6] = q
        self._grip_history.append(float(q[ARM_DOF]))
        span = len(self._grip_history) - 1
        if span > 0:
            data.qvel[ARM_DOF] = (self._grip_history[-1] - self._grip_history[0]) / (span * env.dt)
        else:
            data.qvel[ARM_DOF] = 0.0
        mujoco.mj_kinematics(env.model, data)
        grasp_point = env.kin.grasp_point()
        phase = self.expert.phase
        if phase in HELD_PHASES:
            if self._cube_offset is None:
                self._cube_offset = env.cube_pos() - grasp_point
            cube = grasp_point + self._cube_offset
        elif phase in PLACED_PHASES:
            cube = np.array([env.layout.x_xy[0], env.layout.x_xy[1], env.rest_z])
        elif self._cube_offset is not None:
            self._cube_offset = None
            cube = np.array([grasp_point[0], grasp_point[1], env.rest_z])
        else:
            return
        data.qpos[self._cube_qpos] = cube
        mujoco.mj_kinematics(env.model, data)

    def _move_shadow_cube(self, xy, yaw):
        adr = self._cube_qpos.start
        qpos = self.env.data.qpos
        qpos[adr : adr + 2] = xy
        qpos[adr + 3 : adr + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        mujoco.mj_kinematics(self.env.model, self.env.data)

    def _wrist_refine(self, obs_deg):
        expert = self.expert
        joints = dict(zip(JOINTS, (float(v) for v in obs_deg), strict=False))
        try:
            est = self.wrist_refiner(joints, expert.cube_xy, expert.cube_yaw)
        except Exception as exc:
            reason = f"wrist refiner failed ({type(exc).__name__}: {exc})"
            self.print_fn(f"Wrist refine: {reason}, using the top-camera estimate.")
            return expert.skip_refinement(reason)
        if est is None:
            info = expert.skip_refinement("wrist camera did not see the cube")
            self.print_fn("Wrist refine: cube not seen cleanly, using the top-camera estimate.")
            return info
        info = expert.apply_refinement(est["xy"], est["yaw"])
        if info["applied"]:
            self._move_shadow_cube(est["xy"], est["yaw"])
            self.print_fn(
                f"Wrist refine {info['round']}: shift {1000 * info['dxy_m']:.1f} mm, "
                f"yaw {info['dyaw_deg']:+.1f} deg ({est['views']} views, score {est['score']:.2f})"
            )
        else:
            self.print_fn(f"Wrist refine skipped: {info['reason']}.")
        return info

    def reach_limit_m(self, which):
        # Radius where the arm still reaches this object along its direction, for the refusal text.
        expert = self.expert
        if expert is None:
            return None
        if which == "cube":
            return expert.reach_limit_m(expert.cube_xy, expert.grasp_z)
        return expert.reach_limit_m(expert.x_xy, expert.grasp_z + PLACE_LIFT_M)

    def act(self, obs_deg, scene):
        scene = np.asarray(scene, dtype=np.float32)
        if self.env is None or not np.array_equal(scene, self._scene):
            self._build(scene)
        self._sync_shadow(np.asarray(obs_deg, dtype=np.float64))
        if self.expert.refine_ready():
            self._wrist_refine(obs_deg)
        cmd = self.expert.act()
        return self.env.model_to_real(cmd).astype(np.float32)
