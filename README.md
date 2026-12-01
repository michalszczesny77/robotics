# robotics

Robot learning on an SO-101 arm: real2sim (scan the real table into MuJoCo), simulation data,
policies and sim2real evaluation.

## Overview

Project guide (goal, status, how to reproduce, code map): [notes/guide.md](notes/guide.md).

- **Step 0 (done on hardware):** calibrated SO-101 + wrist and top cameras; the arm scans the table
  with its own cameras and a MuJoCo scene with the objects is built from the scan (2-4 mm object
  position error). Calibration values, results and known issues:
  [notes/so101-real2sim.md](notes/so101-real2sim.md).
- **Step 1 (done in simulation):** task "pick the cube, place it on a taped X, never touch the
  cylinder"; tuned physics, scripted expert, ~16k simulated episodes, state-based policy (88% on
  held-out sim layouts), top-camera perception, real-mode runner with safety limits and a 30-minute
  lab protocol: [notes/so101-step1-policy.md](notes/so101-step1-policy.md), physics:
  [notes/so101-physics.md](notes/so101-physics.md).
- **Step 1 on hardware (2026-11-27):** the scripted expert driven by top-camera perception picks the
  cube and places it on the X on the real arm (0.5-1.1 cm from the X centre), avoids the cylinder
  and stays still without a cube (`scripts/so101_run_policy.py --real --expert`). Every real episode
  is recorded (both cameras and arm log) under `outputs/runs/`. The learned policy grasps but does not
  yet release on the real arm.
- **Real arm, 2026-12-01:** the top camera matches hand touches to 5 mm on average; the misses came
  from the grasp point (2 mm clearance to the fixed jaw) and the missing close-range correction.
  Now the expert hovers above the cube, re-measures it with the wrist camera (xy and yaw, up to 2
  rounds) and aims a real-arm grasp point (`grasp_point_m`). After a failed try the arm lifts
  straight up before going home, refusals end the try at once, and when the arm hides the cube from
  the top camera it turns aside to look (`--no-clear-view` to disable). Two full pick-and-place runs
  in 22-23 s at 27-28 cm reach; beyond about 29 cm the wrist correction is not reachable yet.
  `tests/envs/so101/replay` replays the recorded real runs through the live code paths.

## Setup

```bash
uv sync
uv run python scripts/so101_fetch_model.py    # MuJoCo model of the SO-101 into data/models/so101
uv run pytest -q
cp configs/envs/so101_twin.local.example.yaml configs/envs/so101_twin.local.yaml   # lab calibration
mkdir -p outputs/calib && cp configs/calib/so101_lab/* outputs/calib/                # camera calibration
```

The lab calibration of 2026-11-27 (joint offsets, camera intrinsics and extrinsics, table touches) is
in git. Scans, datasets and trained policies are not; they are shared as a separate data archive and
go under `outputs/` (`outputs/scans`, `outputs/datasets`, `outputs/policies/best/policy.pt`). Simulated datasets can be regenerated with
`scripts/so101_gen_data.py`. Tests that need the model or lab data skip when it is missing.

## Main commands

```bash
uv run python scripts/so101_setup.py                     # hardware doctor (arm + cameras)
uv run python scripts/so101_session_check.py             # start of every lab session (board on table)
uv run python scripts/so101_object_touch.py --name S --labels a,b,c   # ground-truth touches
uv run python scripts/so101_scan.py --name S             # hand-guided scan (torque off)
uv run python scripts/so101_reconstruct.py --name S --view   # scan -> MuJoCo scene
uv run mjpython scripts/so101_sim_control.py --allow-move    # move the real arm from the sim
uv run mjpython scripts/so101_task_view.py --replay       # step 1 task scene + scripted pick and place
uv run python scripts/so101_run_policy.py --real --dry-run --policy outputs/policies/best/policy.pt   # perception check
```

Hardware setup, safety rules and troubleshooting: [notes/hardware-setup.md](notes/hardware-setup.md).

## Layout

- `src/robotics/envs/so101/` - arm, cameras, twin, calibration, scan reconstruction, task scene and
  physics, expert, policy, perception, real-mode runner
- `scripts/` - entry points (`so101_*`, each has `--help`)
- `configs/envs/` - twin config, physics, evaluation layouts, lab calibration example
- `notes/` - technical notes
- `tests/` - tests
- `outputs/`, `data/` - local data, not in git
