"""View the SO-101 pick-and-place task scene in MuJoCo. On macOS run with:
uv run mjpython scripts/so101_task_view.py [--replay] [--randomize SEED]
On Linux: uv run python scripts/so101_task_view.py
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from robotics.envs.so101.scripted import ScriptedArm, pick_and_place
from robotics.envs.so101.task_scene import TaskLayout, load_task_model, randomized_physics

SYNC_EVERY = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Passive MuJoCo viewer for the SO-101 task scene")
    parser.add_argument("--replay", action="store_true", help="run scripted pick-and-place")
    parser.add_argument("--randomize", type=int, metavar="SEED", default=None)
    parser.add_argument("--realtime", action="store_true", default=True)
    parser.add_argument("--no-realtime", dest="realtime", action="store_false")
    return parser.parse_args()


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)


def bind_realtime_step(arm: ScriptedArm, viewer, realtime: bool) -> None:
    original = arm.step
    wall0 = time.monotonic()
    sim0 = arm.data.time

    def step(n: int = 1) -> None:
        left = n
        while left > 0:
            chunk = min(left, SYNC_EVERY)
            original(chunk)
            viewer.sync()
            if realtime:
                target = wall0 + (arm.data.time - sim0)
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            left -= chunk

    arm.step = step  # type: ignore[method-assign]


def idle_view(model: mujoco.MjModel, data: mujoco.MjData, viewer, realtime: bool) -> None:
    wall0 = time.monotonic()
    sim0 = data.time
    while viewer.is_running():
        with viewer.lock():
            mujoco.mj_step(model, data)
        viewer.sync()
        if realtime:
            target = wall0 + (data.time - sim0)
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        else:
            time.sleep(0)


def hold_viewer(viewer) -> None:
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)


def main() -> None:
    args = parse_args()
    layout = TaskLayout()
    physics = (
        randomized_physics(rng=np.random.default_rng(args.randomize))
        if args.randomize is not None
        else None
    )
    model = load_task_model(layout, physics)
    data = mujoco.MjData(model)
    reset_scene(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if args.replay:
            arm = ScriptedArm(model, data)
            bind_realtime_step(arm, viewer, args.realtime)
            pick_and_place(arm, layout.cube_xy, layout.x_xy, layout.table_z)
            hold_viewer(viewer)
        else:
            idle_view(model, data, viewer, args.realtime)


if __name__ == "__main__":
    main()
