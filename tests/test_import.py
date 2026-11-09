import importlib

import pytest

SUBPACKAGES = ["world_models", "vla", "data", "envs", "training", "evaluation", "utils"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"robotics.{name}")
