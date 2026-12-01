import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.policy_runner import (
    DEFAULT_MAX_LEAD_DEG,
    MAX_LEAD_DEG,
    ROLL_LIMIT_DEG,
    home_real_deg,
)

from .fixtures import MAX_STEP_DEG, RecordedTry, try_dirs, try_id

TRIES = try_dirs()
MARGIN_TOL = 1e-6
STEP_TOL_DEG = 1e-3


def _margins(twin, row):
    return twin.safety_margins(dict(zip(JOINTS, (float(v) for v in row), strict=True)))


def _violations(twin, rows):
    return [i for i, row in enumerate(rows) if min(_margins(twin, row).values()) < -MARGIN_TOL]


needs_runs = pytest.mark.skipif(not TRIES, reason="no recorded runs in outputs/runs")


@needs_runs
@pytest.mark.parametrize("path", TRIES, ids=try_id)
def test_logged_commands_respect_table_and_joint_ranges(path, twin):
    rec = RecordedTry(path)
    bad = _violations(twin, rec.command)
    if rec.status != "unsafe":
        worst = [(i, _margins(twin, rec.command[i])) for i in bad[:3]]
        assert not bad, f"{len(bad)} unsafe commands in a {rec.status} try, first {worst}"
        return
    # The safety layer rejected a target and the runner held the arm: the rejected target is
    # still in the log and must violate a margin, every earlier command must have been safe.
    target_margins = _margins(twin, rec.target[-1])
    assert min(target_margins.values()) < 0, "unsafe try but the last target violates nothing"
    assert np.allclose(rec.command[-1], rec.measured[-1]), "arm was not held after the rejection"
    assert set(bad) <= {len(rec.command) - 1}, f"unsafe commands before the rejection: {bad[:5]}"


@needs_runs
@pytest.mark.parametrize("path", TRIES, ids=try_id)
def test_logged_command_steps_and_roll_window(path, twin):
    rec = RecordedTry(path)
    # run_real_episode logs the measured pose as the command on the closing tick of an unsafe or
    # missed-grasp stop (a hold, not a step).
    end = -1 if rec.status in ("unsafe", "missed_grasp") else len(rec.command)
    command, measured = rec.command[:end], rec.measured[:end]
    steps = np.abs(np.diff(command, axis=0))
    lead = np.array([MAX_LEAD_DEG.get(j, DEFAULT_MAX_LEAD_DEG) for j in JOINTS])
    gap = np.abs(command[1:] - measured[1:])
    # A step above the speed limit is only allowed when the lead clamp pulled the command back
    # toward a lagging measurement (command - measured sits exactly on the lead limit).
    over = (steps > MAX_STEP_DEG + STEP_TOL_DEG) & (gap < lead - 1e-3)
    assert not over.any(), (
        f"command step above {MAX_STEP_DEG:.1f} deg/tick without lead clamp at ticks "
        f"{np.nonzero(over.any(axis=1))[0][:5].tolist()}"
    )
    home_roll = float(home_real_deg(twin)[JOINTS.index("wrist_roll")])
    roll = command[:, JOINTS.index("wrist_roll")]
    assert np.abs(roll - home_roll).max() <= ROLL_LIMIT_DEG + 1e-3, "wrist roll cable window"


def test_safety_flags_a_synthetic_table_violation(twin):
    rec_rows = np.array(
        [
            [-5.0, -2.9, -8.5, 0.1, -6.0, -64.0],
            [-5.0, 60.0, -8.5, 0.1, -6.0, -64.0],
        ]
    )
    assert _violations(twin, rec_rows) == [1]
