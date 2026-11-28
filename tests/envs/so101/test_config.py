from pathlib import Path

import yaml

from robotics.envs.so101.config import (
    DEFAULT_CONFIG_PATH,
    REPO_ROOT,
    load_config,
    local_config_path,
    save_cameras,
    update_local_config,
)


def test_default_config_loads():
    config = load_config()
    assert config["arm"]["port"] == "auto"
    assert isinstance(config["cameras"], dict)
    assert config["safety"]["deadman_s"] == 0.45
    assert set(config["twin"]["joint_map"]) == {
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    }


def test_model_path_resolved_against_repo_root():
    model_path = Path(load_config()["twin"]["model_path"])
    assert model_path.is_absolute()
    assert model_path == REPO_ROOT / "data/models/so101/scene.xml"


def test_relative_config_path_resolves_against_repo_root():
    assert load_config("configs/envs/so101_twin.yaml")["arm"]["telemetry_hz"] == 50


def test_save_cameras_rewrites_only_cameras_section(tmp_path):
    path = tmp_path / "twin.yaml"
    path.write_text(DEFAULT_CONFIG_PATH.read_text())
    committed = path.read_text()
    cameras = {
        "left": {"index": 1, "unique_id": "abc", "width": 640, "height": 480, "fps": 30},
        "wrist": {"index": 3, "unique_id": None, "width": 640, "height": 480, "fps": 30},
    }
    save_cameras(path, cameras)

    assert path.read_text() == committed
    local = tmp_path / "twin.local.yaml"
    assert yaml.safe_load(local.read_text()) == {"cameras": cameras}
    assert load_config(path)["cameras"] == cameras

    save_cameras(path, {"top": {"index": 0}})
    assert load_config(path)["cameras"] == {"top": {"index": 0}}
    assert path.read_text() == committed


def _write_base(tmp_path):
    path = tmp_path / "twin.yaml"
    path.write_text(DEFAULT_CONFIG_PATH.read_text())
    return path


def test_local_override_deep_merges(tmp_path):
    path = _write_base(tmp_path)
    (tmp_path / "twin.local.yaml").write_text(
        "arm: {port: /dev/x}\ntwin: {table_z: 0.01}\ncameras: {a: {index: 2}}\n"
    )
    config = load_config(path)
    assert config["arm"] == {"port": "/dev/x", "telemetry_hz": 50}
    assert config["twin"]["table_z"] == 0.01
    assert config["twin"]["table_margin_m"] == 0.02
    assert "shoulder_pan" in config["twin"]["joint_map"]
    assert config["cameras"] == {"a": {"index": 2}}


def test_update_local_config_preserves_other_local_keys(tmp_path):
    path = _write_base(tmp_path)
    update_local_config(path, {"arm": {"port": "/dev/x"}})
    update_local_config(path, {"twin": {"table_z": 0.5}})
    save_cameras(path, {"top": {"index": 1}})
    local = yaml.safe_load((tmp_path / "twin.local.yaml").read_text())
    assert local == {
        "arm": {"port": "/dev/x"},
        "twin": {"table_z": 0.5},
        "cameras": {"top": {"index": 1}},
    }
    assert load_config(path)["twin"]["table_z"] == 0.5


def test_local_config_path():
    assert local_config_path(DEFAULT_CONFIG_PATH).name == "so101_twin.local.yaml"


def test_use_local_false_ignores_local_file(tmp_path):
    committed = tmp_path / "so101_twin.yaml"
    committed.write_text(
        "arm: {port: auto}\ntwin: {model_path: m.xml, table_z: 0.0}\nsafety: {max_step_deg: 2}\n"
    )
    local_config_path(committed).write_text("twin: {table_z: 0.02}\n")
    assert load_config(committed)["twin"]["table_z"] == 0.02
    assert load_config(committed, use_local=False)["twin"]["table_z"] == 0.0
