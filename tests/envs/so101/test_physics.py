import math
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robotics.envs.so101.scripted import GRIPPER_CLOSED, ScriptedArm, pick_and_place
from robotics.envs.so101.task_scene import (
    TaskLayout,
    load_physics,
    load_ranges,
    load_task_model,
    randomized_physics,
)

MODEL_PATH = Path(__file__).resolve().parents[3] / "data/models/so101/so101.xml"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="run scripts/so101_fetch_model.py to download the model"
)

G = 9.81
TIP_HEIGHT_M = 0.06
TIP_RADIUS_M = 0.015
TORQUE_LEVER_M = 0.03


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _reset_start(model, data):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)


def _body_pos(data, bid):
    return data.xpos[bid].copy()


def _up_z(data, bid):
    return float(data.xmat[bid][8])


def _tilt_rad(data, bid):
    return math.acos(min(1.0, max(-1.0, _up_z(data, bid))))


def _cube_in_gripper(data, cube_bid, grip_bid):
    gmat = data.xmat[grip_bid].reshape(3, 3)
    return gmat.T @ (data.xpos[cube_bid] - data.xpos[grip_bid])


def _linvel(data, bid):
    return data.cvel[bid, 3:6].copy()


def _qpos_finite(data):
    return bool(np.isfinite(data.qpos).all())


def new_scene(physics=None):
    layout = TaskLayout()
    model = load_task_model(layout, physics)
    data = mujoco.MjData(model)
    _reset_start(model, data)
    arm = ScriptedArm(model, data)
    return layout, model, data, arm


def run_pick_and_place(physics=None):
    layout, model, data, arm = new_scene(physics)
    cube_bid = _body_id(model, "cube")
    cyl_bid = _body_id(model, "cylinder")
    grip_bid = arm.gripper_body
    cyl0 = _body_pos(data, cyl_bid)

    nominal = load_physics()
    if physics:
        nominal = {**nominal, **physics}
    cube_half = float(nominal["cube_side"]) / 2

    metrics = {
        "layout": layout,
        "model": model,
        "data": data,
        "arm": arm,
        "cube_half": cube_half,
        "cylinder_disp_m": 0.0,
        "hold_max_cube_z": -1e9,
        "cube_start_z": float(data.xpos[cube_bid][2]),
    }
    hold_track = {"active": False}
    orig_run = arm.run

    def tracked_run(seconds):
        if not hold_track["active"]:
            orig_run(seconds)
            return
        dt = model.opt.timestep
        steps = max(1, round(seconds / dt))
        for _ in range(steps):
            arm.step(1)
            metrics["hold_max_cube_z"] = max(
                metrics["hold_max_cube_z"], float(data.xpos[cube_bid][2])
            )

    arm.run = tracked_run

    def on_phase(name):
        if name == "lift":
            metrics["lift_cube_z"] = float(data.xpos[cube_bid][2])
        elif name == "hold":
            hold_track["active"] = True
            metrics["hold_gripper_rad"] = float(data.qpos[model.joint("gripper").qposadr[0]])
            metrics["hold_start_world"] = _body_pos(data, cube_bid)
            metrics["hold_start_grip"] = _cube_in_gripper(data, cube_bid, grip_bid)
            metrics["hold_max_cube_z"] = float(data.xpos[cube_bid][2])
        elif name == "carry":
            hold_track["active"] = False
            metrics["carry_start_world"] = _body_pos(data, cube_bid)
            metrics["carry_start_grip"] = _cube_in_gripper(data, cube_bid, grip_bid)
        elif name == "done":
            metrics["cube_final"] = _body_pos(data, cube_bid)
            metrics["cube_up_z"] = _up_z(data, cube_bid)
            metrics["cylinder_final"] = _body_pos(data, cyl_bid)
            metrics["cylinder_disp_m"] = float(
                np.linalg.norm(metrics["cylinder_final"][:2] - cyl0[:2])
            )
            metrics["arm_max_penetration"] = arm.max_penetration
            metrics["qpos_finite"] = _qpos_finite(data)
            lin = _linvel(data, cube_bid)
            metrics["cube_final_speed"] = float(np.linalg.norm(lin))

    pick_and_place(
        arm,
        layout.cube_xy,
        layout.x_xy,
        layout.table_z,
        on_phase=on_phase,
    )
    arm.run = orig_run
    return metrics


def _cylinder_scene():
    layout, model, data, arm = new_scene()
    cyl_bid = _body_id(model, "cylinder")
    return layout, model, data, arm, cyl_bid


def _analytic_f_tip(model, data, cyl_bid):
    m = float(model.body_mass[cyl_bid])
    return m * G * TIP_RADIUS_M / TIP_HEIGHT_M


def _apply_tip_force(data, cyl_bid, force_x):
    data.xfrc_applied[:] = 0
    tz = force_x * TORQUE_LEVER_M
    data.xfrc_applied[cyl_bid] = [force_x, 0, 0, 0, tz, 0]


def test_rest_no_drift():
    _layout, model, data, arm = new_scene()
    cube_bid = _body_id(model, "cube")
    cyl_bid = _body_id(model, "cylinder")
    dt = model.opt.timestep
    steps_5 = max(1, round(5.0 / dt))
    steps_1 = max(1, round(1.0 / dt))
    steps_tail = max(1, round(2.0 / dt))

    pos_cube_1 = pos_cyl_1 = None
    max_vel = 0.0
    for i in range(steps_5):
        arm.step(1)
        if i == steps_1 - 1:
            pos_cube_1 = _body_pos(data, cube_bid)
            pos_cyl_1 = _body_pos(data, cyl_bid)
        if i >= steps_5 - steps_tail:
            max_vel = max(
                max_vel,
                float(np.linalg.norm(_linvel(data, cube_bid))),
                float(np.linalg.norm(_linvel(data, cyl_bid))),
            )

    pos_cube_5 = _body_pos(data, cube_bid)
    pos_cyl_5 = _body_pos(data, cyl_bid)
    assert pos_cube_1 is not None
    assert np.linalg.norm(pos_cube_5 - pos_cube_1) < 0.001
    assert np.linalg.norm(pos_cyl_5 - pos_cyl_1) < 0.001
    assert max_vel < 1e-4
    assert _qpos_finite(data)


def test_pick_and_place_nominal():
    m = run_pick_and_place()
    layout = m["layout"]
    lift_above = m["hold_max_cube_z"] - m["cube_start_z"]
    assert lift_above >= 0.09

    grip_slip = float(np.linalg.norm(m["carry_start_grip"] - m["hold_start_grip"]))
    world_slip = float(np.linalg.norm(m["carry_start_world"] - m["hold_start_world"]))
    assert grip_slip < 0.003
    assert world_slip < 0.003

    final = m["cube_final"]
    tx, ty = layout.x_xy
    assert abs(final[0] - tx) < 0.005
    assert abs(final[1] - ty) < 0.005
    target_z = layout.table_z + 0.015
    assert abs(final[2] - target_z) < 0.0003
    assert m["cube_up_z"] > 0.999

    assert m["cylinder_disp_m"] < 0.0005
    cyl_bid = _body_id(m["model"], "cylinder")
    assert _up_z(m["data"], cyl_bid) > 0.999

    assert m["arm_max_penetration"] < 0.002
    assert m["cube_final_speed"] < 1e-3
    assert m["qpos_finite"]


def test_hold_angle_matches_lab_measurement():
    # Lab 2026-11-27: gripper settles at -45.7 deg real (-41.9 .. -47.3) on the 3 cm cube.
    m = run_pick_and_place()
    hold_model_rad = m["hold_gripper_rad"]
    offset = math.radians(45.0)
    real_deg = math.degrees((hold_model_rad - offset) / 0.846)
    assert -47.3 <= real_deg <= -43.5


def test_cylinder_tipping_force_matches_analytic():
    layout, model, data, arm, cyl_bid = _cylinder_scene()
    physics = load_physics()
    mu = float(physics["object_friction"])
    m = float(model.body_mass[cyl_bid])
    f_tip = _analytic_f_tip(model, data, cyl_bid)
    assert f_tip < mu * m * G

    dt = model.opt.timestep
    ramp = 0.02
    force = 0.0
    found_f = None
    found_tilt = None
    for _ in range(500_000):
        _apply_tip_force(data, cyl_bid, force)
        mujoco.mj_step(model, data)
        tilt = math.degrees(_tilt_rad(data, cyl_bid))
        if tilt > 5.0 and found_f is None:
            found_f = force
            found_tilt = tilt
            break
        force += ramp * dt
        if not _qpos_finite(data):
            break

    assert found_f is not None, "cylinder did not reach 5 deg tilt"
    print(f"F_tip analytic={f_tip:.4f} N found={found_f:.4f} N tilt={found_tilt:.2f} deg")
    assert found_f == pytest.approx(f_tip, rel=0.25)


def test_cylinder_light_brush_does_not_topple():
    layout, model, data, arm, cyl_bid = _cylinder_scene()
    f_tip = _analytic_f_tip(model, data, cyl_bid)
    cyl0 = _body_pos(data, cyl_bid)
    dt = model.opt.timestep
    pulse_steps = max(1, round(0.1 / dt))
    run_steps = max(1, round(2.0 / dt))
    f_pulse = 0.5 * f_tip

    max_tilt = 0.0
    for _ in range(pulse_steps):
        _apply_tip_force(data, cyl_bid, f_pulse)
        mujoco.mj_step(model, data)
        max_tilt = max(max_tilt, math.degrees(_tilt_rad(data, cyl_bid)))

    for _ in range(run_steps):
        _apply_tip_force(data, cyl_bid, 0.0)
        mujoco.mj_step(model, data)
        max_tilt = max(max_tilt, math.degrees(_tilt_rad(data, cyl_bid)))

    final_tilt = math.degrees(_tilt_rad(data, cyl_bid))
    xy_disp = float(np.linalg.norm(_body_pos(data, cyl_bid)[:2] - cyl0[:2]))
    assert max_tilt < 5.0
    assert final_tilt < 0.5
    assert xy_disp < 0.002


def test_cylinder_firm_push_topples():
    layout, model, data, arm, cyl_bid = _cylinder_scene()
    f_tip = _analytic_f_tip(model, data, cyl_bid)
    dt = model.opt.timestep
    settle_steps = max(1, round(2.0 / dt))
    f_push = 2.0 * f_tip

    for _ in range(round(2.0 / dt)):
        _apply_tip_force(data, cyl_bid, f_push)
        mujoco.mj_step(model, data)
        if math.degrees(_tilt_rad(data, cyl_bid)) > 35.0:
            break

    for _ in range(settle_steps):
        _apply_tip_force(data, cyl_bid, 0.0)
        mujoco.mj_step(model, data)

    final_tilt = math.degrees(_tilt_rad(data, cyl_bid))
    assert final_tilt > 60.0
    assert _qpos_finite(data)


def test_arm_push_topples_cylinder():
    layout, model, data, arm = new_scene()
    cyl_bid = _body_id(model, "cylinder")
    cx, cy = layout.cylinder_xy
    z = layout.table_z + 0.052
    yaw = math.atan2(cy, cx) + math.pi / 2
    approach = np.array([cx, cy + 0.06, z], float)
    target = np.array([cx, cy - 0.06, z], float)

    arm.settle_gripper(GRIPPER_CLOSED)
    q, _, _ = arm.solve(arm.data.ctrl[:5].copy(), approach, yaw)
    arm.joint_move(q, 2.0)
    arm.move_to(target, yaw, 2.0)

    final_tilt = math.degrees(_tilt_rad(data, cyl_bid))
    assert final_tilt > 60.0, f"cylinder tilt {final_tilt:.1f} deg after arm push"


def test_speed():
    layout, model, data, arm = new_scene()
    cube_bid = _body_id(model, "cube")
    cyl_bid = _body_id(model, "cylinder")
    dt = model.opt.timestep
    n = 5000
    t0 = time.perf_counter()
    for _ in range(n):
        mujoco.mj_step(model, data)
    elapsed = time.perf_counter() - t0
    rtf = n * dt / elapsed
    print(f"real-time factor: {rtf:.1f}")
    assert rtf > 20
    assert _qpos_finite(data)
    assert np.isfinite(data.xpos[cube_bid]).all()
    assert np.isfinite(data.xpos[cyl_bid]).all()


def _assert_dr_metrics(m, slip_mm=3.0, xy_tol_m=0.008):
    layout = m["layout"]
    assert m["qpos_finite"]
    final = m["cube_final"]
    tx, ty = layout.x_xy
    assert math.hypot(final[0] - tx, final[1] - ty) < xy_tol_m
    grip_slip = float(np.linalg.norm(m["carry_start_grip"] - m["hold_start_grip"]))
    assert grip_slip < slip_mm * 0.001
    assert m["cylinder_disp_m"] < 0.001
    assert m["arm_max_penetration"] < 0.002
    assert m["cube_up_z"] > 0.999


_SINGLE_EXTREMES = [
    ("object_friction_low", {"object_friction": 0}),
    ("object_friction_high", {"object_friction": 1}),
    ("table_friction_low", {"table_friction": 0}),
    ("table_friction_high", {"table_friction": 1}),
    ("pad_friction_low", {"pad_friction": 0}),
    ("pad_friction_high", {"pad_friction": 1}),
    ("cube_mass_scale_low", {"cube_mass_scale": 0}),
    ("cube_mass_scale_high", {"cube_mass_scale": 1}),
    ("joint_damping_scale_low", {"joint_damping_scale": 0}),
    ("joint_damping_scale_high", {"joint_damping_scale": 1}),
    ("actuator_kp_scale_low", {"actuator_kp_scale": 0}),
    ("actuator_kp_scale_high", {"actuator_kp_scale": 1}),
    ("gripper_forcerange_low", {"gripper_forcerange": 0}),
    ("gripper_forcerange_high", {"gripper_forcerange": 1}),
    ("actuator_forcerange_low", {"actuator_forcerange": 0}),
    ("jaw_shift_low", {"jaw_shift": 0}),
    ("jaw_shift_high", {"jaw_shift": 1}),
    ("object_size_jitter_low", {"object_size_jitter": 0}),
    ("object_size_jitter_high", {"object_size_jitter": 1}),
]


def _corner_physics(name):
    ranges = load_ranges()
    base = load_physics()
    if name == "weak":
        base["pad_friction"] = ranges["pad_friction"][0]
        base["object_friction"] = ranges["object_friction"][0]
        base["gripper_forcerange"] = ranges["gripper_forcerange"][0]
        base["cube_mass"] = base["cube_mass"] * ranges["cube_mass_scale"][1]
        return base
    if name == "heavy":
        base["joint_damping_scale"] = ranges["joint_damping_scale"][1]
        base["actuator_kp_scale"] = ranges["actuator_kp_scale"][0]
        base["cube_mass"] = base["cube_mass"] * ranges["cube_mass_scale"][1]
        return base
    raise ValueError(name)


@pytest.mark.parametrize("case_name,extreme", _SINGLE_EXTREMES)
def test_domain_randomization_single_extreme(case_name, extreme):
    physics = randomized_physics(extreme=extreme)
    m = run_pick_and_place(physics)
    try:
        _assert_dr_metrics(m)
    except AssertionError:
        pytest.fail(f"{case_name} physics={physics}")


@pytest.mark.parametrize("corner", ["weak", "heavy"])
def test_domain_randomization_corner(corner):
    physics = _corner_physics(corner)
    m = run_pick_and_place(physics)
    try:
        _assert_dr_metrics(m)
    except AssertionError:
        pytest.fail(f"corner {corner} physics={physics}")


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_domain_randomization_seeded_samples(seed):
    rng = np.random.default_rng(seed)
    physics = randomized_physics(rng=rng)
    m = run_pick_and_place(physics)
    try:
        _assert_dr_metrics(m)
    except AssertionError:
        pytest.fail(f"seed {seed} physics={physics}")
