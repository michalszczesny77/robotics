# robotics

Research workspace for robot learning: world models, VLA policies, simulation and evaluation.

## Entry point

We start from **3D World Simulator**:

- Project page: https://jwang771.github.io/3dworldsimulator/
- Paper: https://arxiv.org/pdf/2611.04492
- Code: https://github.com/jwang771/3d-world-simulator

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
