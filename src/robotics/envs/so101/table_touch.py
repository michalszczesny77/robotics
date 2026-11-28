import statistics

from robotics.envs.so101.config import update_local_config

MIN_TOUCHES = 3
MAX_SPREAD_M = 0.015


def summarize_touches(samples_m):
    if len(samples_m) < MIN_TOUCHES:
        raise ValueError(f"need at least {MIN_TOUCHES} touches, got {len(samples_m)}")
    spread = max(samples_m) - min(samples_m)
    return {
        "table_z": statistics.median(samples_m),
        "spread_m": spread,
        "mismatch": spread > MAX_SPREAD_M,
    }


def write_table_z(path, table_z):
    return update_local_config(path, {"twin": {"table_z": round(float(table_z), 4)}})
