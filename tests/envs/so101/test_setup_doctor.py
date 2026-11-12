import importlib.util
import sys

import pytest

from robotics.envs.so101.config import DEFAULT_CONFIG_PATH, REPO_ROOT

spec = importlib.util.spec_from_file_location(
    "so101_setup", REPO_ROOT / "scripts" / "so101_setup.py"
)
setup = importlib.util.module_from_spec(spec)
sys.modules["so101_setup"] = setup
spec.loader.exec_module(setup)


def test_config_check_reports_local_override(tmp_path):
    path = tmp_path / "twin.yaml"
    path.write_text(DEFAULT_CONFIG_PATH.read_text())
    cfg, (status, detail, _) = setup.load_checked_config(path)
    assert status == setup.PASS and "no local override" in detail and cfg
    (tmp_path / "twin.local.yaml").write_text("twin: {table_z: 0.1}\n")
    cfg, (status, detail, _) = setup.load_checked_config(path)
    assert status == setup.PASS and "twin.local.yaml" in detail
    assert cfg["twin"]["table_z"] == 0.1


def test_config_check_fails_on_bad_config(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("arm: {}\n")
    cfg, (status, _, hint) = setup.load_checked_config(path)
    assert cfg is None and status == setup.FAIL and hint


def test_model_missing_fails_with_hint(tmp_path):
    cfg = {"twin": {"model_path": str(tmp_path / "scene.xml")}}
    status, _, hint = setup.check_model(cfg, fetch=False)
    assert status == setup.FAIL and "so101_fetch_model.py" in hint


def test_model_check_skipped_without_config():
    assert setup.check_model(None, fetch=False)[0] == setup.SKIP


def test_imports_pass():
    assert setup.check_imports()[0] == setup.PASS


def test_no_hardware_run_skips_hardware(capsys):
    args = type("Args", (), {"no_hardware": True, "fetch": False, "config": DEFAULT_CONFIG_PATH})()
    ok = setup.run_checks(args)
    out = capsys.readouterr().out
    assert out.count("[SKIP]") == 3
    assert "[FAIL]" not in out or not ok


def test_sim_control_command_flags_exist():
    text = (REPO_ROOT / "scripts" / "so101_sim_control.py").read_text()
    assert "--allow-move" in text and "mjpython" in setup.SIM_CONTROL_COMMAND


@pytest.mark.parametrize("name", ["--no-hardware", "--fetch"])
def test_flags_defined(name):
    assert name in (REPO_ROOT / "scripts" / "so101_setup.py").read_text()
