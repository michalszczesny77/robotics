# SO-101 project guide (read this first)

A short map of the whole project: what it does, where things are and how to reproduce every step.
Details live in the step notes linked below.

## Goal

The robot builds its own simulation of the workspace (real2sim), a policy is trained in that
simulation, and the policy is then run on the real arm (sim2real), with the success rate measured in
both worlds on the same layouts.

```
real table --(wrist + top camera, calibrated)--> scan --> MuJoCo scene (real2sim, step 0)
MuJoCo scene + tuned physics --> random layouts --> scripted expert --> demonstrations (step 1)
demonstrations --> policy (behaviour cloning) --> evaluation in simulation (step 1)
top camera --> perception (object poses) --> policy --> real arm, 5 layouts x 10 trials (sim2real, step 1)
```

## Status

| Step | What | State | Notes |
|---|---|---|---|
| 0 | Calibration + table scan -> MuJoCo scene | done on hardware | [so101-real2sim.md](so101-real2sim.md) |
| 1a | Task physics (cube, cylinder, gripper) | done in simulation | [so101-physics.md](so101-physics.md) |
| 1b | Data, policy, perception, real-mode runner | done in simulation; real runner, top-camera perception and wrist-camera refine exercised on the real arm (2026-11-27 and 2026-12-01) | [so101-step1-policy.md](so101-step1-policy.md) |
| 2 | sim2real measurement (5 layouts x 10 trials) | not yet measured on hardware (about 30 min in the lab); ad hoc real runs only | lab checklist at the top of so101-step1-policy.md |

## The step 1 task

Pick a 3 cm cube and place it on a black tape X (flat on the table). An upright cylinder (d 3 cm,
h 6 cm) may stand on the path, off the path, or be absent; touching it is a failure. Without a cube
the arm must not move. When the path is clear the arm should carry the cube low and direct; when it is
blocked it should go over the cylinder. The robot finds all objects with its own camera; nobody types
coordinates.

## Key numbers (simulation)

- Calibration (lab): wrist chain 3.2 mm, top vs wrist camera 3.0 mm; scan object position error 2-4 mm.
- Scripted expert: 94% success on random layouts; 50/50 on the 5 lab layouts.
- Policy on 300 held-out random layouts: 88% (84% with the 60 deg/s speed limit used on the real arm).
  No cube: 100% stays still. Blocked path: lifts 7.7 cm; clear path: lifts 2 cm and is 2-2.5 s faster.
- 5 lab layouts x 10 trials: 76-80%; layout L3 (X close to the base) is weak (1-3/10).
- Camera -> perception -> policy, all in simulation: 79% random, 62% on the 5 lab layouts.

## Key numbers (real arm, 2026-11-27 and 2026-12-01)

- Top camera vs hand touches (2026-12-01, 5 scenes): cube xy mean error 0.50 cm, X xy mean error 0.36 cm.
- Scripted expert with top-camera perception, wrist-camera refine and clear view: 2 full pick-and-place
  runs recorded on 2026-12-01, 22.0 s and 23.1 s, cube 27-28 cm from the base, returned home.
- Learned BC policy on the real arm: grasps the cube but does not yet release it reliably.
- The full 5 layouts x 10 trials protocol on the real arm has not been run yet.

## How to reproduce

1. Setup: `uv sync`, `uv run python scripts/so101_fetch_model.py`, `uv run pytest -q`.
   For hardware, copy the lab calibration:
   `cp configs/envs/so101_twin.local.example.yaml configs/envs/so101_twin.local.yaml`,
   `mkdir -p outputs/calib && cp configs/calib/so101_lab/* outputs/calib/`, then replace the
   camera `unique_id` placeholders in the local config with your own USB ids
   (`uv run python scripts/so101_cameras.py --names top,wrist`).
2. Lab data (optional; not in git): put the scan recordings under `outputs/scans/` (needed for step 0
   reconstruction) and the full `outputs/calib/` history under `outputs/calib/`. Simulation-only
   work and the test suite do not need them; tests skip when the data is missing.
3. Look at the task: `uv run mjpython scripts/so101_task_view.py --replay` (macOS needs `mjpython`;
   use `python` on Linux).
4. Generate demonstrations: `uv run python scripts/so101_gen_data.py --help` (8 processes, about
   10k episodes in 40 min on a laptop CPU).
5. Train: `uv run python scripts/so101_train_policy.py --help` (writes `policy.pt` into `--out`).
   Select by closed-loop success: `scripts/so101_select_policy.py`. Evaluate:
   `scripts/so101_eval_policy.py`, camera loop: `scripts/so101_eval_e2e.py`.
6. The trained policy used for the lab is `outputs/policies/best/policy.pt` (not in git; regenerate it
   with steps 4-5 or keep it locally).
7. Lab: follow the 30-minute checklist in [so101-step1-policy.md](so101-step1-policy.md). Results are
   written to `outputs/sim2real/<date>.jsonl`; summary with `scripts/so101_sim2real_summary.py`.

## Code map

- `src/robotics/envs/so101/`
  - hardware and calibration: `arm.py`, `cameras.py`, `calibration.py`, `calib_verify.py`,
    `kinematics_fit.py`, `session_check.py`, `table_touch.py`, `twin.py`, `config.py`
  - sim control and live view: `sim_control.py`, `live.py`, `keyboard.py`, `safety.py`
  - real2sim: `hull.py`, `recon.py`, `primitives.py`
  - task and physics: `task_scene.py`, `task_gen.py`, `task_env.py`, `expert.py`, `scripted.py`
  - learning: `datagen.py`, `rollout.py`, `bc_policy.py`, `evaluation.py`, `expert_policy.py`
  - real runs: `perception.py`, `wrist_refine.py`, `place_guide.py`, `watch.py`,
    `policy_runner.py`, `episode_recorder.py`, `sim2real_log.py`
- `scripts/so101_*.py` - command line entry points (each has `--help`)
- `configs/envs/` - twin config, physics nominal values and randomization ranges, the 5 lab layouts

## Diagnosing sim2real failures (do it bottom-up)

| Check | How | If it fails, the cause is |
|---|---|---|
| Calibration | `so101_session_check.py`, all < 5 mm | camera post / brackets moved, then camera |
| Perception | dry run, compare with gripper-tip touches, < 1 cm | overlay shows: glare (light), blur (camera), wrong mask (software) |
| Policy alone | touch fallback (`so101_touch_layout.py`) instead of the camera | control / gripper / speed (software or arm) |
| Arm tracking | runner logs commanded vs measured joints | servo backlash, gripper force, speed, or sim physics |
| Full loop | 5 layouts x 10 trials | if all above pass: sensitivity to small perception error |

Running the scripted expert on the real arm next to the policy separates the causes: if both fail,
it is perception or hardware; if only the policy fails, it is learning.
