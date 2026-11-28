import numpy as np

from robotics.envs.so101.expert import Expert
from robotics.envs.so101.task_env import CONTROL_HZ, TaskEnv
from robotics.envs.so101.task_gen import layout_category, scene_vector
from robotics.envs.so101.task_scene import TaskLayout

EXPERT_MAX_STEPS = 500
POLICY_MAX_STEPS = 750
IDLE_STEPS = 100
POLICY_TAIL_STEPS = 3
EXPERT_TAIL_STEPS = 5
NOISE_DECAY = 0.9
NOISY_PHASES = ("reach", "lift", "carry", "retreat")


def run_episode(
    env: TaskEnv,
    layout: TaskLayout,
    physics: dict | None = None,
    policy=None,
    beta: float = 0.0,
    label: bool = True,
    noise_rad: float = 0.0,
    rng: np.random.Generator | None = None,
    max_steps: int | None = None,
    on_step=None,
    start_noise_rad: float = 0.0,
    scene: np.ndarray | None = None,
    exec_speed_deg_s: float | None = None,
) -> dict:
    """Run one episode. policy None: the expert acts. policy given: it acts, with probability
    beta per step the expert acts instead; label=True also records the expert target as label."""
    rng = rng or np.random.default_rng(0)
    env.reset(layout, physics, start_noise_rad, rng)
    scene = scene_vector(layout) if scene is None else scene
    expert = Expert(env) if (policy is None or label) else None
    if policy is not None:
        policy.reset()
    if max_steps is None:
        max_steps = EXPERT_MAX_STEPS if policy is None else POLICY_MAX_STEPS
    joints, labels = [], []
    noise = np.zeros(6)
    tail = 0
    for step in range(max_steps):
        obs = env.joints_deg()
        cmd = expert.act() if expert is not None else None
        if policy is None or rng.random() < beta:
            exec_cmd = cmd.copy()
            if exec_speed_deg_s:
                step_limit = exec_speed_deg_s / CONTROL_HZ
                wanted = env.model_to_real(cmd)
                limited = obs + np.clip(wanted - obs, -step_limit, step_limit)
                exec_cmd = env.real_to_model(limited)
            if noise_rad > 0 and expert.phase in NOISY_PHASES:
                noise = NOISE_DECAY * noise + rng.normal(0.0, noise_rad, 6)
                noise[5] = 0.0
                exec_cmd = exec_cmd + noise
        else:
            exec_cmd = env.real_to_model(policy.act(obs, scene))
        joints.append(obs)
        if label:
            labels.append(env.model_to_real(cmd))
        env.step(exec_cmd)
        if on_step is not None:
            on_step(env, step)
        if env.unstable:
            break
        if not layout.cube_present:
            if step + 1 >= IDLE_STEPS:
                break
            continue
        if policy is None:
            if expert.phase == "done":
                tail += 1
                if tail >= EXPERT_TAIL_STEPS:
                    break
        elif env.done_step is not None and env.at_home():
            tail += 1
            if tail >= POLICY_TAIL_STEPS:
                break
    info = env.outcome()
    info["category"] = layout_category(layout)
    info["phase"] = expert.phase if expert is not None else None
    info["high_path"] = bool(expert.high) if expert is not None else None
    return {
        "joints": np.asarray(joints, np.float32),
        "labels": np.asarray(labels, np.float32) if label else None,
        "scene": scene,
        "info": info,
    }
