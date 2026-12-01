import numpy as np
import pytest

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.expert import PHASE_TIMEOUT_STEPS
from robotics.envs.so101.expert_policy import ExpertPolicy
from robotics.envs.so101.policy_runner import load_objects_yaml, real_obs_for_policy, safe_command
from robotics.envs.so101.task_gen import scene_vector
from robotics.envs.so101.wrist_refine import combine_views, refine_cube

from .fixtures import MAX_STEP_DEG, RANGE_MARGIN_DEG, RUNS, SUCCESS_RUNS, RecordedTry, require

CORE_PHASES = [
    "reach",
    "descend",
    "grasp",
    "lift",
    "carry",
    "place",
    "release",
    "retreat",
    "home",
    "done",
]
REFINE_VIEWS = 3
GRASP_TICK_TOLERANCE = 15


class Replay:
    def __init__(self, path, cfg, twin, wrist_cam, refiner):
        self.rec = RecordedTry(path)
        self.twin = twin
        self.tick = 0
        self.refiner_calls = []
        self.wrist_cam = wrist_cam
        self.cfg = cfg
        wrist_times = self.rec.frame_times("wrist")
        self._wrist_times = wrist_times
        layout = load_objects_yaml(path / "objects.yaml")
        self.scene = scene_vector(layout)
        self.policy = ExpertPolicy(
            twin=twin,
            grasp_point_m=cfg["twin"].get("grasp_point_m"),
            wrist_refiner=self._recorded_refiner if refiner == "recorded" else refiner,
            print_fn=lambda *_: None,
        )

    def _recorded_refiner(self, joints, prior_xy, prior_yaw):
        t = self.rec.time[self.tick]
        nearest = np.argsort(np.abs(self._wrist_times - t))[:REFINE_VIEWS]
        results = [
            refine_cube(
                self.rec.frame_rgb(int(k)),
                joints,
                self.cfg,
                self.twin,
                cam=self.wrist_cam,
                prior_xy=prior_xy,
            )
            for k in nearest
        ]
        estimate = combine_views(results, prior_xy, prior_yaw)
        self.refiner_calls.append((self.tick, estimate))
        return estimate

    def run(self):
        rec, twin = self.rec, self.twin
        ranges = twin.model_ranges_deg()
        previous = dict(zip(JOINTS, (float(v) for v in rec.measured[0]), strict=True))
        self.policy.reset()
        phases, targets, commands, rejected, statuses = [], [], [], [], set()
        for self.tick, measured in enumerate(rec.measured):
            target = self.policy.act(real_obs_for_policy(measured), self.scene)
            phase = self.policy.expert.phase
            if not phases or phases[-1][0] != phase:
                phases.append((phase, self.tick))
            statuses.add(self.policy.status)
            measured_d = dict(zip(JOINTS, (float(v) for v in measured), strict=True))
            target_d = dict(zip(JOINTS, (float(v) for v in target), strict=True))
            command = safe_command(
                measured_d, target_d, ranges, RANGE_MARGIN_DEG, MAX_STEP_DEG, twin, previous
            )
            if command is None:
                rejected.append((self.tick, phase))
                continue
            targets.append(target)
            commands.append((measured_d, previous, command))
            previous = command
        return phases, commands, rejected, statuses


def _core_sequence(phases):
    out = []
    for name, _ in phases:
        if name != "refine" and (not out or out[-1] != name):
            out.append(name)
    return out


def _run_lengths(phases, total):
    ends = [tick for _, tick in phases[1:]] + [total]
    return [(name, end - start) for (name, start), end in zip(phases, ends, strict=True)]


@pytest.fixture(scope="module", params=SUCCESS_RUNS)
def replayed(request, cfg, twin, wrist_cam):
    path = RUNS / request.param / "run_1_try1"
    require(path / "arm_log.npz")
    replay = Replay(path, cfg, twin, wrist_cam, "recorded")
    return replay, replay.run()


def test_shadow_expert_reaches_the_same_phases(replayed):
    replay, (phases, _, _, statuses) = replayed
    assert replay.rec.status == "returned_home"
    assert _core_sequence(phases) == CORE_PHASES, phases
    assert replay.policy.status == "done"
    assert not any(s.startswith("refused") or s == "gave_up" for s in statuses), statuses


def test_shadow_expert_does_not_stall(replayed):
    replay, (phases, _, _, _) = replayed
    lengths = _run_lengths(phases, len(replay.rec.time))
    stalled = [(n, k) for n, k in lengths if n not in ("home", "done") and k >= PHASE_TIMEOUT_STEPS]
    assert not stalled, f"phase hit its timeout: {stalled}"


def test_shadow_grasp_closes_where_the_real_run_closed(replayed):
    replay, (phases, _, _, _) = replayed
    real_close = int(np.argmax(replay.rec.target[:, JOINTS.index("gripper")] < -35.0))
    shadow_close = dict(phases)["grasp"]
    assert abs(shadow_close - real_close) <= GRASP_TICK_TOLERANCE, (shadow_close, real_close)


def test_shadow_wrist_refinement_applied_and_points_outward(replayed):
    replay, _ = replayed
    log = replay.policy.expert.refine_log
    assert log and log[0]["applied"], log
    prior = np.asarray(replay.policy.env.layout.cube_xy)
    first_estimate = next(e for _, e in replay.refiner_calls if e is not None)
    shift = np.asarray(first_estimate["xy"]) - prior
    assert shift @ (prior / np.linalg.norm(prior)) > 0


def test_shadow_commands_respect_the_safety_layer(replayed, twin):
    replay, (_, commands, rejected, _) = replayed
    assert not rejected, f"safe_command rejected shadow targets at {rejected[:5]}"
    # The first command is excluded from the step check: the home pose lies past the model joint
    # range, so it snaps to the range edge (by design) from the measured start pose.
    for measured, previous, command in commands[1:]:
        margins = twin.safety_margins(command)
        assert min(margins.values()) >= -1e-6, margins
        for joint in JOINTS:
            step = abs(command[joint] - previous[joint])
            lead_limited = abs(command[joint] - measured[joint]) >= 15.0 - 1e-3
            assert step <= MAX_STEP_DEG + 1e-3 or lead_limited, (joint, step)


def test_shadow_falls_back_to_top_estimate_when_wrist_sees_nothing(cfg, twin, wrist_cam):
    path = RUNS / SUCCESS_RUNS[0] / "run_1_try1"
    require(path / "arm_log.npz")
    replay = Replay(path, cfg, twin, wrist_cam, lambda *_: None)
    phases, _, _, statuses = replay.run()
    log = replay.policy.expert.refine_log
    assert log and not log[0]["applied"] and "wrist" in log[0]["reason"]
    assert "descend" in [name for name, _ in phases]
    assert not any(s.startswith("refused") or s == "gave_up" for s in statuses)
