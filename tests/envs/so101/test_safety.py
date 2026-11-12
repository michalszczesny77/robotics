import pytest

from robotics.envs.so101.safety import (
    JogController,
    clamp_to_ranges,
    describe_violations,
    is_acceptable_move,
    limit_step,
)

RANGES = {"a": (-90.0, 90.0), "b": (0.0, 100.0)}


def make_jog(initial=None, pose_margins=None, max_step=2.0, speed=10.0):
    return JogController(
        initial_deg=initial or {"a": 0.0, "b": 50.0},
        ranges_deg=RANGES,
        range_margin_deg=5.0,
        max_step_deg=max_step,
        jog_speed_deg_s=speed,
        deadman_s=0.25,
        pose_margins=pose_margins,
    )


def test_clamp_to_ranges_applies_margin():
    out = clamp_to_ranges({"a": 100.0, "b": -3.0}, RANGES, margin_deg=5.0)
    assert out == {"a": 85.0, "b": 5.0}


def test_clamp_to_ranges_keeps_current_outside_band_but_never_further():
    current = {"a": 88.0, "b": 50.0}
    out = clamp_to_ranges({"a": 87.0, "b": 50.0}, RANGES, margin_deg=5.0, current=current)
    assert out == {"a": 87.0, "b": 50.0}
    out = clamp_to_ranges({"a": 89.5, "b": 99.0}, RANGES, margin_deg=5.0, current=current)
    assert out == {"a": 88.0, "b": 95.0}


def test_clamp_to_ranges_narrow_range_uses_midpoint():
    assert clamp_to_ranges({"x": 7.0}, {"x": (0.0, 4.0)}, margin_deg=5.0) == {"x": 2.0}


def test_limit_step():
    out = limit_step({"a": 0.0, "b": 10.0}, {"a": 5.0, "b": 9.0}, max_step_deg=2.0)
    assert out == {"a": 2.0, "b": 9.0}


def test_no_press_holds():
    jog = make_jog()
    assert jog.tick(0.0, jog.target) is None
    assert jog.tick(0.1, jog.target) is None
    assert jog.target == {"a": 0.0, "b": 50.0}


def test_press_moves_at_jog_speed():
    jog = make_jog()
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    goal = jog.tick(0.1, {"a": 0.0, "b": 50.0})
    assert goal["a"] == pytest.approx(1.0)
    assert goal["b"] == 50.0


def test_deadman_expiry_holds_target():
    jog = make_jog()
    jog.tick(0.0, jog.target)
    jog.press("a", -1, 0.0)
    jog.tick(0.1, {"a": 0.0, "b": 50.0})
    held = jog.target
    assert jog.tick(0.3, {"a": -1.0, "b": 50.0}) is None
    assert jog.tick(0.4, {"a": -1.0, "b": 50.0}) is None
    assert jog.target == held


def test_step_limited_relative_to_measured():
    jog = make_jog(speed=100.0)
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    goal = jog.tick(0.2, {"a": 0.0, "b": 50.0})
    assert goal["a"] == pytest.approx(2.0)


def test_never_moves_against_pressed_direction():
    jog = make_jog(initial={"a": 10.0, "b": 50.0})
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    assert jog.tick(0.05, {"a": 0.0, "b": 50.0}) is None
    assert jog.target["a"] == 10.0


def test_target_clamped_to_range_minus_margin():
    jog = make_jog(initial={"a": 84.5, "b": 50.0})
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    goal = jog.tick(0.2, {"a": 84.5, "b": 50.0})
    assert goal["a"] == pytest.approx(85.0)
    jog.press("a", +1, 0.2)
    assert jog.tick(0.3, {"a": 85.0, "b": 50.0}) is None


def test_target_outside_band_does_not_snap_but_can_return():
    jog = make_jog(initial={"a": 88.0, "b": 50.0})
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    assert jog.tick(0.1, {"a": 88.0, "b": 50.0}) is None
    jog.press("a", -1, 0.1)
    goal = jog.tick(0.2, {"a": 88.0, "b": 50.0})
    assert goal["a"] == pytest.approx(87.0)


def table_margins(table_z_of_b, range_hi_b=100.0):
    return lambda target: {"table": table_z_of_b(target["b"]), "b": range_hi_b - target["b"]}


def test_safe_to_unsafe_rejected():
    jog = make_jog(pose_margins=table_margins(lambda b: 50.5 - b))
    jog.tick(0.0, jog.target)
    jog.press("b", +1, 0.0)
    assert jog.tick(0.1, {"a": 0.0, "b": 50.0}) is None
    assert jog.rejected
    assert jog.target["b"] == 50.0
    jog.press("b", -1, 0.1)
    goal = jog.tick(0.2, {"a": 0.0, "b": 50.0})
    assert goal["b"] == pytest.approx(49.0)
    assert not jog.rejected


def test_unsafe_start_improving_move_accepted():
    jog = make_jog(pose_margins=table_margins(lambda b: b - 60.0))
    jog.tick(0.0, jog.target)
    jog.press("b", +1, 0.0)
    goal = jog.tick(0.1, {"a": 0.0, "b": 50.0})
    assert goal["b"] == pytest.approx(51.0)
    assert not jog.rejected


def test_unsafe_start_worsening_move_rejected():
    jog = make_jog(pose_margins=table_margins(lambda b: b - 60.0))
    jog.tick(0.0, jog.target)
    jog.press("b", -1, 0.0)
    assert jog.tick(0.1, {"a": 0.0, "b": 50.0}) is None
    assert jog.rejected
    assert jog.target["b"] == 50.0


def test_unsafe_start_neutral_move_rejected():
    jog = make_jog(pose_margins=table_margins(lambda b: b - 60.0))
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    assert jog.tick(0.1, {"a": 0.0, "b": 50.0}) is None
    assert jog.rejected


def test_improving_clearance_must_not_push_joint_further_out_of_range():
    jog = make_jog(pose_margins=table_margins(lambda b: b - 60.0, range_hi_b=45.0))
    jog.tick(0.0, jog.target)
    jog.press("b", +1, 0.0)
    assert jog.tick(0.1, {"a": 0.0, "b": 50.0}) is None
    assert jog.rejected


def test_is_acceptable_move():
    assert is_acceptable_move({"table": -1.0, "j": 2.0}, {"table": 1.0, "j": 2.0})
    assert is_acceptable_move({"table": -1.0, "j": 2.0}, {"table": -0.5, "j": 1.0})
    assert not is_acceptable_move({"table": -1.0, "j": 2.0}, {"table": -0.5, "j": -0.1})
    assert not is_acceptable_move({"table": -1.0, "j": -2.0}, {"table": -0.5, "j": -3.0})
    assert is_acceptable_move({"table": -1.0, "j": -2.0}, {"table": -1.0, "j": -1.0})
    assert not is_acceptable_move({"table": 1.0}, {"table": -0.1})


def test_is_acceptable_move_tolerates_noise_on_violated_constraints():
    assert is_acceptable_move({"table": -0.01, "j": -2.0}, {"table": -0.0105, "j": -1.5})
    assert not is_acceptable_move({"table": -0.01, "j": -2.0}, {"table": -0.012, "j": -1.5})
    assert is_acceptable_move({"table": -0.01, "j": -2.0}, {"table": -0.005, "j": -2.15})
    assert not is_acceptable_move({"table": -0.01, "j": -2.0}, {"table": -0.005, "j": -2.3})
    assert not is_acceptable_move({"table": 0.0, "j": -2.0}, {"table": -0.0005, "j": -1.0})
    assert not is_acceptable_move({"table": -0.01, "j": -2.0}, {"table": -0.0105, "j": -2.1})


def test_describe_violations():
    margins = {"table": -0.0034, "shoulder_pan": 10.0, "gripper": -8.4}
    assert describe_violations(margins) == (
        "table clearance 3.4 mm below margin, gripper 8.4 deg outside model range"
    )
    assert describe_violations({"table": 0.01}) == ""


def test_reset_to_clears_presses():
    jog = make_jog()
    jog.tick(0.0, jog.target)
    jog.press("a", +1, 0.0)
    jog.reset_to({"a": 3.0, "b": 40.0})
    assert jog.target == {"a": 3.0, "b": 40.0}
    assert jog.tick(0.1, {"a": 3.0, "b": 40.0}) is None


def test_press_validation():
    jog = make_jog()
    with pytest.raises(KeyError):
        jog.press("zzz", 1, 0.0)
    with pytest.raises(ValueError):
        jog.press("a", 2, 0.0)


def test_missing_range_rejected():
    with pytest.raises(ValueError):
        JogController({"c": 0.0}, RANGES, 5.0, 2.0, 10.0, 0.25)
