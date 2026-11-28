from collections import deque

import mujoco
import numpy as np

from robotics.envs.so101.expert import Expert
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

    def __init__(self, twin=None, table_z=None):
        self.twin = twin
        self.table_z = table_z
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
        self.env = TaskEnv(self.twin)
        self.env.reset(layout)
        model = self.env.model
        joint = model.body_jntadr[self.env.cube_id]
        adr = int(model.jnt_qposadr[joint])
        self._cube_qpos = slice(adr, adr + 3)
        self.expert = Expert(self.env)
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

    def act(self, obs_deg, scene):
        scene = np.asarray(scene, dtype=np.float32)
        if self.env is None or not np.array_equal(scene, self._scene):
            self._build(scene)
        self._sync_shadow(np.asarray(obs_deg, dtype=np.float64))
        cmd = self.expert.act()
        return self.env.model_to_real(cmd).astype(np.float32)
