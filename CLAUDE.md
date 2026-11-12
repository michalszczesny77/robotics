# robotics

Research repo for robot learning: world models, VLA (vision-language-action) policies, simulation, evaluation.
Owner: Michał Szczesny. Remote: github.com/michalszczesny77/robotics (private).
Agent onboarding and SO-101 setup: see AGENTS.md

## Working model (IMPORTANT)
- Main session = ORCHESTRATOR, not implementer. Plan, split work, dispatch subagents, review results, integrate.
- Keep main context compact: delegate reading large code/papers/logs to subagents; ask them for short summaries only.
- Subagents do not know about each other or this conversation: every brief must be self-contained
  (goal, files, constraints, acceptance criteria, expected report format).
- Run independent subagents in parallel (single message, multiple Agent calls). Sequential only on real dependencies.
- Parallel agents that edit code: use separate git worktrees or disjoint file sets.
- Proactively propose a new subagent / skill / hook when a task repeats 2+ times. Prefer automation over manual repetition.
- No custom agents/skills yet - create one only when a concrete, repeated need is proven and Michał agrees (no speculative tooling).
- Hooks: `.claude/hooks/` + `.claude/settings.json` (guard_git: blocks private files; ruff_format: formats edited .py).

## Goal
Learn physical AI by doing: reproduce 3D World Simulator, then connect it to a real SO-101 arm.

## Entry point
Work starts from 3D World Simulator (links in README.md): project page, arXiv 2611.04492, github.com/jwang771/3d-world-simulator.

## Layout
- `src/robotics/world_models/` - learned dynamics / video / latent world models
- `src/robotics/vla/` - vision-language-action policies
- `src/robotics/data/` - datasets, loaders, transforms (LeRobot, Open X-Embodiment, own demos)
- `src/robotics/envs/` - simulator and real-robot env wrappers
- `src/robotics/envs/so101/` - SO-101 digital twin: arm bus, MuJoCo twin, cameras, sim control app, calibration (config `configs/envs/so101_twin.yaml`, scripts `scripts/so101_*.py`)
- `src/robotics/training/` - training loops, optimization, logging
- `src/robotics/evaluation/` - rollouts, metrics, benchmarks
- `src/robotics/utils/` - shared helpers
- `configs/` - experiment configs (yaml), one subdir per area
- `scripts/` - CLI entry points (train/eval/download)
- `notebooks/` - exploration only; reusable code moves to `src/`
- `notes/` - paper breakdowns and learning notes
- `tests/` - pytest

## Commands
- `uv sync` - install env (Python 3.11, uv-managed `.venv`)
- `uv add <pkg>` / `uv add --dev <pkg>` - add deps (never pip install directly)
- `uv run pytest -q` - tests
- `uv run mjpython scripts/so101_sim_control.py [--allow-move]` - SO-101 sim control app (macOS needs mjpython); full setup in AGENTS.md
- `uv run ruff check . && uv run ruff format .` - lint/format (hook runs format automatically on edited .py)

## Conventions
- Large artifacts never in git: data/, checkpoints/, outputs/, runs/, wandb/, *.pt, *.safetensors etc. are gitignored.
- Heavy deps (torch, mujoco, transformers...) added only when the first code needing them lands.
- Configs over hardcoded hyperparameters. Seed everything in experiments.
- Specs/plans/notes from AI go to `.claude/docs/` (superpowers: `.claude/docs/superpowers/{specs,plans}/`).

## Git rules (repo-specific exception to global rules)
- In THIS repo `CLAUDE.md` and `.claude/` ARE committed and pushed. AI co-author lines in commits are allowed.
- NEVER commit private files: `.env*`, keys, credentials, tokens, `.claude/settings.local.json`
  (gitignored + blocked by guard_git hook). Stage explicit paths, never `git add -f`.
- Commit/push only when asked.
