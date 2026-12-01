import math
import os

import mujoco
import numpy as np

from robotics.envs.so101.config import load_config
from robotics.envs.so101.scripted import ARM_DOF, ScriptedArm
from robotics.envs.so101.task_scene import TASK_SCENE_XML, TaskLayout, load_task_model
from robotics.envs.so101.twin import JOINTS, So101Twin

CONTROL_HZ = 25
SUBSTEPS = 20
SETTLE_STEPS = 10

CUBE_TOL_M = 0.015
CUBE_FLAT_UP_Z = 0.98
CUBE_REST_TOL_M = 0.004
RELEASED_GRIPPER_RAD = 0.25
CYLINDER_MOVED_M = 0.005
CYLINDER_TILT_RAD = math.radians(5)
IDLE_MOTION_DEG = 2.0
LIFT_THRESHOLD_M = 0.008
DONE_HOLD_STEPS = 5
HOME_RETURN_RAD = 0.15


def make_twin() -> So101Twin:
    config = load_config()
    twin = config["twin"]
    return So101Twin(twin["model_path"], twin.get("joint_map"), twin.get("table_z", 0.0))


class TaskEnv:
    def __init__(self, twin: So101Twin | None = None, grasp_point_m=None):
        self.twin = twin or make_twin()
        self.grasp_point_m = grasp_point_m
        self.xml_path = TASK_SCENE_XML.with_name(f"task_place_x_{os.getpid()}.xml")
        self.dt = SUBSTEPS * 0.002

    def reset(
        self,
        layout: TaskLayout,
        physics: dict | None = None,
        start_noise_rad: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        self.layout = layout
        self.model = load_task_model(layout, physics, self.xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.kin = ScriptedArm(self.model, self.data, self.grasp_point_m)
        body = lambda name: self.model.body(name).id  # noqa: E731
        self.cube_id, self.cyl_id = body("cube"), body("cylinder")
        geom = lambda name: self.model.geom(name).id  # noqa: E731
        self.cyl_geom, self.table_geom = geom("cylinder"), geom("table")
        self.rest_z = float(self.data.xpos[self.cube_id][2])
        self.home_ctrl = self.data.ctrl[:6].copy()
        if start_noise_rad > 0 and rng is not None:
            offset = rng.uniform(-start_noise_rad, start_noise_rad, 6)
            offset[5] = rng.uniform(-0.1, 0.15)
            start = self.home_ctrl + offset
            self.data.qpos[:6] = start
            self.data.ctrl[:6] = start
            mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.tracking = False
        for _ in range(SETTLE_STEPS):
            self.step(self.home_ctrl)
        self.steps = 0
        self.tracking = True
        self.cyl_start = self.data.xpos[self.cyl_id].copy()
        self.q_start = self.joints_deg()
        self.cylinder_contact = False
        self.hit_geom = None
        self.unstable = False
        self.max_motion_deg = 0.0
        self.max_cube_lift = 0.0
        self.max_cyl_shift = 0.0
        self.max_cyl_tilt = 0.0
        self.done_count = 0
        self.done_step = None
        self.max_penetration = 0.0

    def model_to_real(self, q_model) -> np.ndarray:
        named = dict(zip(JOINTS, q_model, strict=True))
        real = self.twin.to_real_deg(named)
        return np.array([real[name] for name in JOINTS], dtype=np.float32)

    def real_to_model(self, q_deg) -> np.ndarray:
        named = dict(zip(JOINTS, (float(v) for v in q_deg), strict=True))
        model = self.twin.to_model_rad(named)
        return np.array([model[name] for name in JOINTS])

    def joints_deg(self) -> np.ndarray:
        return self.model_to_real(self.data.qpos[:6])

    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_id].copy()

    def cube_up_z(self) -> float:
        return float(self.data.xmat[self.cube_id][8])

    def cyl_pos(self) -> np.ndarray:
        return self.data.xpos[self.cyl_id].copy()

    def cyl_tilt(self) -> float:
        return math.acos(min(1.0, max(-1.0, float(self.data.xmat[self.cyl_id][8]))))

    def _cylinder_touched(self) -> bool:
        contact = self.data.contact
        n = self.data.ncon
        if n == 0:
            return False
        g1, g2 = contact.geom1[:n], contact.geom2[:n]
        hit = ((g1 == self.cyl_geom) & (g2 != self.table_geom)) | (
            (g2 == self.cyl_geom) & (g1 != self.table_geom)
        )
        if hit.any() and self.hit_geom is None:
            idx = int(np.argmax(hit))
            other = int(g2[idx] if g1[idx] == self.cyl_geom else g1[idx])
            body = int(self.model.geom_bodyid[other])
            self.hit_geom = self.model.body(body).name
        return bool(hit.any())

    def step(self, ctrl_model):
        self.data.ctrl[:6] = ctrl_model
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if self.layout.cylinder_present and self._cylinder_touched():
                self.cylinder_contact = True
        self.steps += 1
        if not np.isfinite(self.data.qpos).all():
            self.unstable = True
        if self.tracking:
            self._track()

    def _track(self):
        motion = float(np.abs(self.joints_deg() - self.q_start).max())
        self.max_motion_deg = max(self.max_motion_deg, motion)
        if self.layout.cube_present:
            cube = self.cube_pos()
            lift = float(cube[2] - self.rest_z)
            self.max_cube_lift = max(self.max_cube_lift, lift)
        if self.layout.cylinder_present:
            shift = float(np.linalg.norm(self.cyl_pos()[:2] - self.cyl_start[:2]))
            self.max_cyl_shift = max(self.max_cyl_shift, shift)
            self.max_cyl_tilt = max(self.max_cyl_tilt, self.cyl_tilt())
        for i in range(self.data.ncon):
            self.max_penetration = max(self.max_penetration, -self.data.contact[i].dist)
        if self.layout.cube_present:
            if self.cube_placed():
                self.done_count += 1
                if self.done_count >= DONE_HOLD_STEPS and self.done_step is None:
                    self.done_step = self.steps - DONE_HOLD_STEPS + 1
            else:
                self.done_count = 0

    def cube_error_m(self) -> float:
        return float(np.linalg.norm(self.cube_pos()[:2] - np.asarray(self.layout.x_xy)))

    def cube_placed(self) -> bool:
        cube = self.cube_pos()
        return (
            self.cube_error_m() <= CUBE_TOL_M
            and self.cube_up_z() >= CUBE_FLAT_UP_Z
            and abs(float(cube[2]) - self.rest_z) <= CUBE_REST_TOL_M
            and float(self.data.qpos[ARM_DOF]) >= RELEASED_GRIPPER_RAD
        )

    def finished(self) -> bool:
        return self.done_count >= DONE_HOLD_STEPS

    def at_home(self, tol_rad: float = HOME_RETURN_RAD) -> bool:
        return float(np.abs(self.data.qpos[:ARM_DOF] - self.home_ctrl[:ARM_DOF]).max()) < tol_rad

    def cylinder_disturbed(self) -> bool:
        if not self.layout.cylinder_present:
            return False
        return (
            self.cylinder_contact
            or self.max_cyl_shift > CYLINDER_MOVED_M
            or self.max_cyl_tilt > CYLINDER_TILT_RAD
        )

    def outcome(self) -> dict:
        info = {
            "steps": self.steps,
            "time_s": self.steps * self.dt,
            "max_motion_deg": self.max_motion_deg,
            "max_carry_height_m": self.max_cube_lift,
            "cylinder_contact": self.cylinder_contact,
            "hit_body": self.hit_geom,
            "cylinder_shift_m": self.max_cyl_shift,
            "max_penetration_m": self.max_penetration,
            "returned_home": self.at_home(HOME_RETURN_RAD),
        }
        if not self.layout.cube_present:
            ok = self.max_motion_deg < IDLE_MOTION_DEG
            info.update(success=ok, reason="ok" if ok else "moved_without_cube")
            info["completion_s"] = info["time_s"]
            return info
        reason = "unstable" if self.unstable else self._failure_reason()
        info.update(success=reason == "ok", reason=reason)
        done = self.done_step
        info["completion_s"] = done * self.dt if done is not None else float("nan")
        return info

    def _failure_reason(self) -> str:
        if self.cylinder_disturbed():
            return "cylinder_hit"
        if (
            self.done_step is not None
            and self.cube_error_m() <= CUBE_TOL_M
            and self.cube_up_z() >= CUBE_FLAT_UP_Z
        ):
            return "ok"
        cube = self.cube_pos()
        released = float(self.data.qpos[ARM_DOF]) >= RELEASED_GRIPPER_RAD
        if self.max_cube_lift < LIFT_THRESHOLD_M:
            return "no_pick"
        if float(cube[2]) - self.rest_z > 0.01 and not released:
            return "timeout"
        if self.cube_up_z() < CUBE_FLAT_UP_Z:
            return "cube_tilted"
        if self.cube_error_m() > CUBE_TOL_M:
            return "drop" if released else "missed_x"
        return "not_released"
