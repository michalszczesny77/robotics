from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "envs" / "so101_twin.yaml"
REQUIRED_SECTIONS = ("arm", "twin", "safety")


def _resolve(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def local_config_path(path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    path = _resolve(path)
    return path.with_name(f"{path.stem}.local{path.suffix}")


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict:
    return (yaml.safe_load(path.read_text()) if path.exists() else None) or {}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, use_local: bool = True) -> dict:
    # A "cameras" section in the local file replaces the committed one instead of merging,
    # so another machine does not inherit camera names that do not exist there.
    committed = _read_yaml(_resolve(path))
    local = _read_yaml(local_config_path(path)) if use_local else {}
    config = deep_merge(committed, local)
    if "cameras" in local:
        config["cameras"] = local["cameras"]
    missing = [name for name in REQUIRED_SECTIONS if not config.get(name)]
    if missing:
        raise ValueError(f"Config {path} is missing sections: {missing}")
    config["cameras"] = config.get("cameras") or {}
    config["twin"]["model_path"] = str(_resolve(config["twin"]["model_path"]))
    return config


def update_local_config(path: str | Path, updates: dict) -> Path:
    local_path = local_config_path(path)
    merged = deep_merge(_read_yaml(local_path), updates)
    if "cameras" in updates:
        merged["cameras"] = updates["cameras"]
    local_path.write_text(yaml.safe_dump(merged, sort_keys=False, default_flow_style=None))
    return local_path


def save_cameras(path: str | Path, cameras: dict) -> Path:
    return update_local_config(path, {"cameras": cameras or {}})
