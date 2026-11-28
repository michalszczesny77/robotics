import importlib

import pytest

SUBPACKAGES = ["envs", "envs.so101"]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"robotics.{name}")
