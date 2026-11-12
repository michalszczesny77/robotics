# robotics

Research workspace for robot learning: world models, VLA policies, simulation and evaluation.

## Entry point

We start from **3D World Simulator**:

- Project page: https://jwang771.github.io/3dworldsimulator/
- Paper: https://arxiv.org/pdf/2611.04492
- Code: https://github.com/jwang771/3d-world-simulator

## SO-101 digital twin (quick start)

MuJoCo twin of an SO-101 arm with live control of the real arm and 2 USB cameras (macOS Apple Silicon).

```bash
uv sync && uv run python scripts/so101_fetch_model.py
uv run mjpython scripts/so101_sim_control.py --allow-move
```

Full agent-driven setup, safety rules and troubleshooting: [AGENTS.md](AGENTS.md).

## Setup

```bash
uv sync
uv run pytest -q
```

## Layout

- `src/robotics/` - `world_models`, `vla`, `data`, `envs`, `training`, `evaluation`, `utils`
- `configs/` - experiment configs
- `scripts/` - entry points
- `notebooks/` - exploration
- `notes/` - paper and learning notes
- `tests/` - tests
