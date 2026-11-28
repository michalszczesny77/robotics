from dataclasses import dataclass
from math import cos, sin
from pathlib import Path

import mujoco
import yaml

from robotics.envs.so101.config import REPO_ROOT

PHYSICS_PATH = REPO_ROOT / "configs" / "envs" / "so101_physics.yaml"
TASK_SCENE_XML = REPO_ROOT / "data/models/so101/task_place_x.xml"
HOME_CTRL = (0.0, -1.8, 1.07, 1.2, -1.57, 0.3)


@dataclass
class TaskLayout:
    table_z: float = 0.0091
    cube_xy: tuple[float, float] = (0.22, 0.07)
    cube_yaw: float = 0.0
    cylinder_xy: tuple[float, float] = (0.22, 0.0)
    x_xy: tuple[float, float] = (0.22, -0.07)
    cube_present: bool = True
    cylinder_present: bool = True
    cube_rgb: tuple[float, float, float] = (0.78, 0.13, 0.15)
    cylinder_rgb: tuple[float, float, float] = (0.55, 0.35, 0.18)


ABSENT_CUBE_XY = (3.0, 3.0)
ABSENT_CYLINDER_XY = (3.0, -3.0)


def load_physics(path: Path = PHYSICS_PATH) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    return dict(data["nominal"])


def load_ranges(path: Path = PHYSICS_PATH) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    return dict(data["ranges"])


def _merged_physics(physics: dict | None) -> dict:
    merged = load_physics()
    if physics:
        merged.update(physics)
    return merged


def _fmt(values) -> str:
    return " ".join(f"{float(v):.5f}" for v in values)


def _rgba(rgb) -> str:
    return " ".join(f"{float(v):.3f}" for v in rgb) + " 1"


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2))


def build_task_scene_xml(layout: TaskLayout | None = None, physics: dict | None = None) -> str:
    layout = layout or TaskLayout()
    p = _merged_physics(physics)
    side = float(p["cube_side"])
    cube_half = side / 2
    cyl_r = float(p["cylinder_radius"])
    cyl_half = float(p["cylinder_height"]) / 2
    tf = float(p["table_friction"])
    to = float(p["torsional_friction"])
    ro = float(p["rolling_friction"])
    of = float(p["object_friction"])
    solref = " ".join(str(x) for x in p["solref"])
    solimp = " ".join(str(x) for x in p["solimp"])
    tz = layout.table_z
    cx, cy = layout.cube_xy if layout.cube_present else ABSENT_CUBE_XY
    cube_z = tz + cube_half
    cyl_x, cyl_y = layout.cylinder_xy if layout.cylinder_present else ABSENT_CYLINDER_XY
    cyl_z = tz + cyl_half
    xx, xy = layout.x_xy
    marker_z = tz + 0.0005
    cq = _yaw_quat(layout.cube_yaw)
    cube_mass = float(p["cube_mass"])
    cylinder_mass = float(p["cylinder_mass"])
    q_arm = HOME_CTRL
    q_cube = (cx, cy, cube_z, cq[0], cq[1], cq[2], cq[3])
    q_cyl = (cyl_x, cyl_y, cyl_z, 1.0, 0.0, 0.0, 0.0)
    qpos = _fmt([*q_arm, *q_cube, *q_cyl])
    ctrl = _fmt(q_arm)
    c45 = cos(0.39269908169872414)
    s45 = sin(0.39269908169872414)
    return f"""<mujoco model="task_place_x">
  <include file="so101.xml"/>
  <option timestep="{p["timestep"]}" integrator="{p["integrator"]}" cone="{p["cone"]}"
    impratio="{p["impratio"]}" o_solref="{solref}" o_solimp="{solimp}"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>
    <geom name="table" type="plane" size="1 1 0.05" pos="0 0 {tz:.4f}" rgba="0.8 0.8 0.75 1"
      friction="{tf} {to} {ro}" condim="3" solref="{solref}" solimp="{solimp}"/>
    <body name="cube" pos="{cx:.4f} {cy:.4f} {cube_z:.4f}"
      quat="{cq[0]:.5f} {cq[1]:.5f} {cq[2]:.5f} {cq[3]:.5f}">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="{cube_half:.5f} {cube_half:.5f} {cube_half:.5f}"
        mass="{cube_mass:.5f}" rgba="{_rgba(layout.cube_rgb)}" friction="{of} {to} {ro}" condim="4"
        solref="{solref}" solimp="{solimp}"/>
    </body>
    <body name="cylinder" pos="{cyl_x:.4f} {cyl_y:.4f} {cyl_z:.4f}" quat="1 0 0 0">
      <freejoint name="cylinder_free"/>
      <geom name="cylinder" type="cylinder" size="{cyl_r:.5f} {cyl_half:.5f}"
        mass="{cylinder_mass:.5f}" rgba="{_rgba(layout.cylinder_rgb)}" friction="{of} {to} {ro}"
        condim="4" solref="{solref}" solimp="{solimp}"/>
    </body>
    <body name="x_marker" pos="{xx:.4f} {xy:.4f} {marker_z:.5f}">
      <geom name="x_bar1" type="box" size="0.0212 0.003 0.0005" quat="{c45:.5f} 0 0 {s45:.5f}"
        rgba="0 0 0 1" contype="0" conaffinity="0"/>
      <geom name="x_bar2" type="box" size="0.0212 0.003 0.0005" quat="{c45:.5f} 0 0 {-s45:.5f}"
        rgba="0 0 0 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <keyframe>
    <key name="start" qpos="{qpos}" ctrl="{ctrl}"/>
  </keyframe>
</mujoco>
"""


def write_task_scene(
    path: Path | str, layout: TaskLayout | None = None, physics: dict | None = None
) -> Path:
    path = Path(path)
    path.write_text(build_task_scene_xml(layout, physics))
    return path


def apply_physics(model: mujoco.MjModel, physics: dict) -> None:
    if not physics:
        return
    if "joint_damping_scale" in physics:
        scale = float(physics["joint_damping_scale"])
        model.dof_damping[:6] *= scale
    if "actuator_kp_scale" in physics or "actuator_forcerange" in physics:
        kp_scale = float(physics.get("actuator_kp_scale", 1.0))
        for i in range(5):
            if "actuator_kp_scale" in physics:
                model.actuator_gainprm[i, 0] *= kp_scale
                model.actuator_biasprm[i, 1] *= kp_scale
            if "actuator_forcerange" in physics:
                fr = float(physics["actuator_forcerange"])
                model.actuator_forcerange[i] = (-fr, fr)
    if "gripper_kp" in physics or "gripper_forcerange" in physics:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        if gid >= 0:
            if "gripper_kp" in physics:
                kp = float(physics["gripper_kp"])
                model.actuator_gainprm[gid, 0] = kp
                model.actuator_biasprm[gid, 1] = -kp
            if "gripper_forcerange" in physics:
                fr = float(physics["gripper_forcerange"])
                model.actuator_forcerange[gid] = (-fr, fr)
    if "jaw_shift" in physics:
        shift = float(physics["jaw_shift"])
        jaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        for i in range(model.ngeom):
            if model.geom_bodyid[i] == jaw_bid and model.geom_contype[i]:
                model.geom_pos[i, 0] += shift
    if "pad_friction" in physics:
        pad = float(physics["pad_friction"])
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if name.startswith("fixed_jaw") or name.startswith("moving_jaw"):
                model.geom_friction[i, 0] = pad
    for label, key in (("cube", "cube_mass"), ("cylinder", "cylinder_mass")):
        if key not in physics:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, label)
        if bid < 0:
            continue
        old = float(model.body_mass[bid])
        new = float(physics[key])
        if old > 0:
            model.body_inertia[bid] *= new / old
        model.body_mass[bid] = new


def load_task_model(
    layout: TaskLayout | None = None,
    physics: dict | None = None,
    xml_path: Path | str = TASK_SCENE_XML,
) -> mujoco.MjModel:
    nominal = _merged_physics(physics)
    write_task_scene(xml_path, layout, nominal)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    apply_physics(model, nominal)
    return model


def randomized_physics(rng=None, extreme=None, ranges=None, nominal=None):
    # rng: uniform sample in the ranges; extreme: dict key -> 0 (low) or 1 (high), rest nominal.
    ranges = ranges or load_ranges()
    physics = dict(nominal or load_physics())
    base = dict(physics)
    for key, (low, high) in ranges.items():
        if extreme is not None:
            if key not in extreme:
                continue
            value = (low, high)[extreme[key]]
        elif rng is not None:
            value = float(rng.uniform(low, high))
        else:
            continue
        if key == "cube_mass_scale":
            physics["cube_mass"] = base["cube_mass"] * value
        elif key == "cylinder_mass_scale":
            physics["cylinder_mass"] = base["cylinder_mass"] * value
        elif key == "object_size_jitter":
            physics["cube_side"] = base["cube_side"] + 2 * value
            physics["cylinder_radius"] = base["cylinder_radius"] + value
            physics["cylinder_height"] = base["cylinder_height"] + 2 * value
        else:
            physics[key] = value
    return physics
