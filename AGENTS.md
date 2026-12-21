# AGENTS.md

Public handoff for anyone (human or coding agent) picking up this repository. This is a **public
open-source repository** - keep every commit, file, config, test and note free of secrets, personal
data, private notes, local paths, machine-local agent directories and real hardware or camera USB
unique ids.

## What is this repo?

SO-101 real2sim / sim2real in MuJoCo: calibrate a real SO-101 arm and two USB cameras, scan the table
into a MuJoCo scene, tune task physics, generate scripted-expert demonstrations over Sobol layouts,
train a state-based behaviour-cloning policy, and run it on the real arm behind perception, wrist-camera
refinement and safety limits. The task is: pick a 3 cm cube, place it on a taped X, never touch a 3x6 cm
cylinder; stay still if there is no cube.

## Where did it stop? (status as of 2026-12-01)

- **Simulation**: complete and measured. Scripted expert 94.4% (9,453 of 10,016 episodes); BC policy
  88.3% on 300 held-out random layouts, 84.0% at 60 deg/s; camera-to-policy 79% random / 62% fixed.
- **Real arm**: calibration, scan, top-camera perception, scripted expert, wrist refine, clear view and
  the safe watch runner work. The scripted expert completed 2 recorded pick-and-place runs (22.0 s and
  23.1 s, cube 27-28 cm from the base). Top camera matches hand touches to 0.50 cm mean on cube xy (5
  scenes). The learned BC policy grasps but does not yet release reliably.
- **Open work**: run the full 5 layouts x 10 trials real protocol and record real success rates; fix
  learned-policy release on the real arm; improve layout L3; widen the visible workspace.

Read [notes/guide.md](notes/guide.md) first, then the specific note for your area.

## Repository map

- `src/robotics/envs/so101/`
  - hardware + calibration: `arm.py`, `cameras.py`, `calibration.py`, `calib_verify.py`,
    `kinematics_fit.py`, `session_check.py`, `table_touch.py`, `twin.py`, `config.py`
  - sim control + live view: `sim_control.py`, `live.py`, `keyboard.py`, `safety.py`
  - real2sim: `hull.py`, `recon.py`, `primitives.py`
  - task + physics: `task_scene.py`, `task_gen.py`, `task_env.py`, `expert.py`, `scripted.py`
  - learning: `datagen.py`, `rollout.py`, `bc_policy.py`, `evaluation.py`, `expert_policy.py`
  - real runs: `perception.py`, `wrist_refine.py`, `place_guide.py`, `watch.py`, `policy_runner.py`,
    `episode_recorder.py`, `sim2real_log.py`, `clear_view.py`
- `scripts/` - CLI entry points (`so101_*.py`, each supports `--help`).
- `configs/envs/` - twin config, physics nominal values and randomization ranges, 5 evaluation layouts.
  `configs/calib/so101_lab/` - committed lab calibration for this arm (copy to `outputs/calib/`).
- `tests/` - unit, physics and replay tests; tests skip when the model or recordings are missing.
- `notes/` - technical notes and lab checklists.
- `docs/pipeline.svg` - pipeline diagram shown in the README.
- `outputs/`, `data/` - local generated data (ignored by git, never committed).

## Dev, simulation and test commands

```bash
uv sync
uv run python scripts/so101_fetch_model.py
uv run pytest -q

# Viewer and scripted task replay (macOS needs mjpython; use python on Linux)
uv run mjpython scripts/so101_task_view.py --replay

# One simulated episode (pass exactly one of --expert or --policy)
uv run python scripts/so101_run_policy.py --sim --expert --eval-layout L1_blocked_far_cube

# Data, training and evaluation
uv run python scripts/so101_gen_data.py --help
uv run python scripts/so101_train_policy.py --help
uv run python scripts/so101_eval_policy.py --help
uv run python scripts/so101_eval_e2e.py --help
```

Replay tests read recordings from `outputs/`; set `SO101_REPLAY_OUTPUTS` to use another directory.

## Hardware commands (operator present)

```bash
uv run python scripts/so101_setup.py
uv run python scripts/so101_session_check.py
uv run python scripts/so101_run_policy.py --real --expert --dry-run
uv run python scripts/so101_run_policy.py --real --expert --confirm --speed-limit-deg-s 60
```

See [notes/hardware-setup.md](notes/hardware-setup.md) for calibration, scanning and troubleshooting.

## Rules for contributors and agents

- Never commit `outputs/` or `data/` (scans, datasets, policies, videos, recordings, generated models).
- Never commit real camera USB unique ids or machine-specific values: use placeholders in
  `configs/envs/so101_twin.yaml` and put your own values in gitignored
  `configs/envs/so101_twin.local.yaml`.
- Never commit credentials, API keys, private emails or local absolute paths.
- Keep docs, comments and commits in English. Use plain hyphens, not typographic dashes.
- Do not change the physics or safety limits to make a test pass. If a safety check rejects a motion,
  keep the limit and fix the cause.
- Hardware motion always requires an operator: never write servo EEPROM, never run LeRobot calibration,
  and never pass `--allow-move` or type `yes` without explicit approval.
- Run `uv run pytest -q` before finishing a change. Tests must stay green (skips are expected without
  the model or recorded lab data).
