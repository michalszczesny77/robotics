import pytest
import yaml

from robotics.envs.so101.table_touch import summarize_touches, write_table_z

YAML = (
    "arm:\n  port: auto\ntwin:\n  model_path: x.xml\n"
    "  table_z: 0.0           # model base plane; refine\n"
    "  table_margin_m: 0.02\nother:\n  table_z: 9\n"
)


def test_median_and_spread():
    result = summarize_touches([-0.02, -0.01, -0.03, -0.015])
    assert result["table_z"] == pytest.approx(-0.0175)
    assert result["spread_m"] == pytest.approx(0.02)
    assert result["mismatch"]


def test_small_spread_no_warning():
    assert not summarize_touches([-0.010, -0.012, -0.011])["mismatch"]


def test_too_few_touches():
    with pytest.raises(ValueError):
        summarize_touches([0.0, 0.1])


def test_write_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(YAML)
    local = write_table_z(path, 0.00123)
    assert local == tmp_path / "c.local.yaml"
    assert path.read_text() == YAML
    assert yaml.safe_load(local.read_text()) == {"twin": {"table_z": 0.0012}}
