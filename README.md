# SO-101 Real2Sim / Sim2Real

A calibrated real-to-simulation pipeline and a simulation-trained manipulation policy for the low-cost
SO-101 robot arm in MuJoCo.

![SO-101 Pipeline](docs/pipeline.svg)

## What it is

This repository is an engineering study of the full robot learning loop on a single SO-101 follower arm:

- **Real2sim**: calibrate the arm, a static top camera and a wrist camera; scan the real table with the
  robot's own cameras and reconstruct the objects into a MuJoCo scene.
- **Simulation task**: pick a 3 cm cube, place it on a taped X, and never touch a 3x6 cm cylinder that may
  block the path, sit off the path or be absent. Without a cube the arm must stay still.
- **Learning**: a scripted expert using damped least squares IK generates demonstrations over scrambled
  Sobol layouts; a state-based behaviour-cloning policy predicts chunks of 16 joint targets at 25 Hz.
- **Real deployment**: top-camera perception estimates object poses, the expert additionally refines the cube
  pose with the wrist camera, and a watch loop runs the policy behind range, speed and table-clearance
  safety limits. Every real episode can record both cameras and the arm log.

The task is geometric, not language-driven: the policy receives object poses and joint angles, not pixels
or instructions.

## Verified results

### Simulation

| Area | Result | Source |
|---|---|---|
| Calibration (lab) | Wrist intrinsics 0.24 px rms, top 0.35 px; wrist hand-eye 5.5 mm / 1.5 deg; top vs wrist 3.0 mm / 0.3 deg | `configs/calib/so101_lab/`, `notes/so101-real2sim.md` |
| Real2sim scan | Best scan finds 3/3 objects with 2-4 mm xy error vs gripper-tip touches | `scene04`, `notes/so101-real2sim.md` |
| Physics | Pick and place: lift 10.2 cm, 0.28 mm slip during a 3 s hold, final cube 1.3 mm from X centre; physics runs 145x real time | `notes/so101-physics.md` |
| Scripted expert | 94.4% success (9,453 of 10,016 episodes kept); 50/50 on the 5 lab layouts | dataset v1, random layouts |
| BC policy | 88.3% on 300 held-out random layouts; 84.0% with a 60 deg/s command limit; 100% stays still with no cube; 76% / 80% on 5 lab layouts x 10 | seed 424242; 13M parameter MLP |
| Camera to policy | 79% on 100 visible random layouts; 62% on 5 lab layouts x 10 (ground-truth poses: 85% / 80%) | `scripts/so101_eval_e2e.py`, success judged on true scene |
| Perception (sim render) | Median xy error: cube 0.35 cm, cylinder 0.30 cm, X 0.40 cm; cube yaw 2.7 deg; presence 95% cube, 95% cylinder, 100% X | `notes/so101-step1-policy.md` |

### Real hardware

| Area | Result | Source |
|---|---|---|
| Top camera vs hand touches | Cube xy mean error 0.50 cm (n=5); X xy mean error 0.36 cm (n=5) | 2026-12-01 real scenes, `outputs/cam_vs_touch/d1` (local data) |
| Scripted expert (real) | 2 full pick-and-place runs recorded: 22.0 s and 23.1 s, cube 27-28 cm from base, returned home | 2026-12-01; top-camera perception, wrist refine, clear view |
| Learned BC policy (real) | Grasps the cube but does not yet release it reliably | individual lab runs; no measured success rate |
| 5x10 real protocol | Not yet measured (about 30 min in the lab) | checklist in `notes/so101-step1-policy.md` |

The two real runs above are individual recorded runs, not a statistically valid success rate. The full
5 layouts x 10 trials real evaluation is still open work.

## Quickstart (simulation only, no hardware)

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). On macOS MuJoCo viewers must run under
`mjpython`; on Linux use `python` instead.

```bash
uv sync
uv run python scripts/so101_fetch_model.py          # SO-101 MuJoCo model -> data/models/so101
uv run pytest -q

# Inspect the task scene and a scripted pick and place
uv run mjpython scripts/so101_task_view.py --replay

# Run one simulated episode with the scripted expert
uv run python scripts/so101_run_policy.py --sim --expert --eval-layout L1_blocked_far_cube
```

Generate demonstrations, train a policy and evaluate it in closed loop:

```bash
uv run python scripts/so101_gen_data.py --episodes 2000 --workers 8 --out outputs/datasets/demo.npz
uv run python scripts/so101_train_policy.py --data outputs/datasets/demo.npz \
  --out outputs/policies/demo --epochs 20 --hidden 1024 --layers 4
uv run python scripts/so101_eval_policy.py --policy outputs/policies/demo/policy.pt --random 100 --workers 8
```

Every script in `scripts/so101_*.py` has `--help`. The final lab policy in `notes/so101-step1-policy.md`
was trained on more data (v1 + left + v4 + one DAgger round) than this small demo.

## Hardware setup (short)

Hardware is optional for the simulation workflow. For a complete walkthrough, safety rules and
troubleshooting see [notes/hardware-setup.md](notes/hardware-setup.md).

```bash
# Lab calibration committed in the repo (values are specific to this arm and desk)
cp configs/envs/so101_twin.local.example.yaml configs/envs/so101_twin.local.yaml
mkdir -p outputs/calib && cp configs/calib/so101_lab/* outputs/calib/

# Write your own camera USB ids and names into the local config
uv run python scripts/so101_cameras.py --names top,wrist
uv run python scripts/so101_setup.py
uv run python scripts/so101_session_check.py

# Read-only dry run, then a confirmed real run (operator types yes at the prompt)
uv run python scripts/so101_run_policy.py --real --expert --dry-run
uv run python scripts/so101_run_policy.py --real --expert --confirm --speed-limit-deg-s 60
```

Safety notes: never run LeRobot calibration or write servo EEPROM; torque off makes the arm fall; every
motion needs an operator present; `--allow-move` and the `yes` prompt are typed by the operator.

## Repository layout

- `src/robotics/envs/so101/` - 37 modules: hardware and calibration, twin and sim control, real2sim
  (`hull.py`, `recon.py`, `primitives.py`), task physics and scripted expert, datagen, BC policy,
  evaluation, perception, wrist refine, watch loop, safety and real runner.
- `scripts/` - 37 command line entry points (`so101_*.py`).
- `configs/envs/` - twin, physics, evaluation layouts, lab overrides; `configs/calib/so101_lab/` -
  committed lab calibration (intrinsics, extrinsics, joint offsets, table touches).
- `tests/` - 35 test files, 370 test functions; unit tests, physics checks and replay tests on recorded
  real runs.
- `notes/` - technical notes: project guide, real2sim, physics, policy and hardware setup.
- `docs/` - pipeline diagram.
- `outputs/`, `data/` - local data, ignored by git.

## Tests

```bash
uv run pytest -q
```

The suite has 370 test functions. Tests that need the MuJoCo model or recorded lab data skip cleanly
when those files are missing, so a fresh clone without `data/` or `outputs/` stays green. The replay
suite in `tests/envs/so101/replay/` reads recordings from `outputs/` by default; set
`SO101_REPLAY_OUTPUTS` to point to another recordings directory.

## Data and checkpoints

No scans, datasets or trained weights are committed (the local `outputs/` directory is over 1.6 GB).
The small lab calibration files are in `configs/calib/so101_lab/`; everything else is reproducible:

- **MuJoCo model**: `scripts/so101_fetch_model.py` downloads the SO-101 model from MuJoCo Menagerie.
- **Simulated datasets**: `scripts/so101_gen_data.py` generates demonstrations with the scripted expert
  (8 workers, about 10k episodes in 40 min on a laptop CPU).
- **Policy**: `scripts/so101_train_policy.py` saves `policy.pt` into `--out`; select checkpoints by
  closed-loop success with `scripts/so101_select_policy.py`.
- **Real data**: scan recordings, real run videos/logs and the full calibration history stay local under
  `outputs/`. Tests that depend on them skip when they are absent.

## Limitations

- The 5 layouts x 10 trials protocol on the real arm has not been run yet; real numbers are individual
  runs only.
- The learned BC policy grasps but does not yet release reliably on the real arm. It is trained on
  static object poses and does not see the cube slip or drop.
- Real-image perception is validated on 5 hand-touched scenes (2026-12-01). The top camera has an
  occluded band, so objects must be placed in the visible left half (`y >= 0.05 m`); blocked layouts
  only fit at its corners. Beyond about 29 cm the wrist correction is not reachable yet.
- Policy speed sensitivity: 60 deg/s is the validated speed; lower limits degrade the success in
  simulation (the gripper shares the same speed limit).
- Contact physics (friction, masses, gripper force) are partly assumed and partly measured; the wrist
  hand-eye transform has the largest calibration residual (5.5 mm).
- The weakest simulation cell is layout L3 (X close to the base, 1-3 of 10): the policy often holds the
  cube above the X instead of releasing it.

## License

MIT - see [LICENSE](LICENSE).

## Acknowledgments

- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) for the SO-101 MuJoCo model
  (Apache-2.0), downloaded by `scripts/so101_fetch_model.py`.
- [LeRobot](https://github.com/huggingface/lerobot) for the SO-101 hardware control stack.
- Feetech for the STS3215 servo documentation used to derive the physics parameters.

## Technical notes

- [Project guide](notes/guide.md)
- [Real2sim and calibration](notes/so101-real2sim.md)
- [Task physics](notes/so101-physics.md)
- [Policy, perception and sim2real](notes/so101-step1-policy.md)
- [Hardware setup](notes/hardware-setup.md)
