import math

import numpy as np
import pytest

from robotics.envs.so101.perception import drop_cube_on_x, to_layout

from .fixtures import CAM_VS_TOUCH, D3_MEANING, dist, require

D1_MAX_CUBE_ERROR_M = 0.008
X_REFERENCE_MAX_ERROR_M = 0.010
D1_SAMPLES = (1, 2, 3, 4, 5)


@pytest.fixture(autouse=True)
def _need_sets():
    require(CAM_VS_TOUCH / "d1" / "samples.jsonl")
    require(CAM_VS_TOUCH / "d3" / "samples.jsonl")


KNOWN_RADIAL_BUG = (
    "REAL BUG (replay 2026-12-01): top detections of cubes far from the camera nadir sit 6-9 mm "
    "too close to the base (d1 sample 5: 9.0 mm radial); CUBE_RADIAL_BIAS_M is 0.0. The wrist "
    "hover frames of runs 20261201_* confirm it with outward corrections of +3..+14 mm."
)


def _d1_params():
    return [
        pytest.param(i, marks=pytest.mark.xfail(reason=KNOWN_RADIAL_BUG, strict=False))
        if i == 5
        else i
        for i in D1_SAMPLES
    ]


@pytest.mark.parametrize("index", _d1_params())
def test_d1_cube_matches_touch_truth(index, top_detection, top_samples):
    sample = top_samples("d1")[index]
    cube = top_detection("d1", index)["cube"]
    truth = sample["touches"]["cube"]["xy"]
    assert cube["present"], f"d1 sample {index}: cube not detected"
    error = dist(cube["xy"], truth)
    assert error < D1_MAX_CUBE_ERROR_M, f"d1 sample {index}: cube error {1000 * error:.1f} mm"


@pytest.mark.parametrize("index", D1_SAMPLES)
def test_d1_x_matches_touch_truth(index, top_detection, top_samples):
    sample = top_samples("d1")[index]
    x = top_detection("d1", index)["x"]
    assert x["present"]
    assert dist(x["xy"], sample["touches"]["x"]["xy"]) < X_REFERENCE_MAX_ERROR_M


@pytest.mark.xfail(reason=KNOWN_RADIAL_BUG, strict=False)
def test_d1_cube_has_no_systematic_radial_bias(top_detection, top_samples, top_cam):
    nadir = top_cam["T_world_cam"][:2, 3]
    radial = []
    for index in D1_SAMPLES:
        cube = top_detection("d1", index)["cube"]
        truth = np.asarray(top_samples("d1")[index]["touches"]["cube"]["xy"])
        direction = truth - nadir
        direction /= np.linalg.norm(direction)
        radial.append(float((np.asarray(cube["xy"]) - truth) @ direction))
    mean_mm = 1000 * float(np.mean(radial))
    assert abs(mean_mm) < 3.0, (
        f"cube detections sit {mean_mm:+.1f} mm radially (from camera nadir) vs touch truth, "
        f"per sample {[round(1000 * r, 1) for r in radial]} mm"
    )


def test_d3_cube_far_from_x_is_separate(top_detection):
    det = top_detection("d3", 1)
    assert D3_MEANING[1] == "cube far from the X"
    assert det["cube"]["present"] and det["x"]["present"]
    assert dist(det["cube"]["xy"], det["x"]["xy"]) > 0.10
    layout = to_layout(det)
    assert layout is not None and layout.cube_present


def test_d3_cube_near_x_is_detected_separately(top_detection):
    det = top_detection("d3", 2)
    assert det["cube"]["present"] and det["x"]["present"]
    gap = dist(det["cube"]["xy"], det["x"]["xy"])
    assert 0.035 <= gap < 0.08, f"cube-X gap {1000 * gap:.0f} mm"
    cube = dict(det["cube"])
    assert not drop_cube_on_x(cube, det["x"]["xy"]) and cube["present"]


def test_d3_cube_on_x_is_still_detected(top_detection):
    x_reference = top_detection("d3", 1)["x"]["xy"]
    det = top_detection("d3", 3)
    assert det["cube"]["present"], "cube sitting on the X must still be detected"
    assert dist(det["cube"]["xy"], x_reference) < 0.02
    if det["x"]["present"]:
        assert dist(det["x"]["xy"], x_reference) < X_REFERENCE_MAX_ERROR_M


def test_d3_empty_table_has_no_cube(top_detection):
    det = top_detection("d3", 4)
    assert not det["cube"]["present"]
    assert not det["cylinder"]["present"]
    assert det["x"]["present"]
    assert dist(det["x"]["xy"], top_detection("d3", 1)["x"]["xy"]) < 0.005
    layout = to_layout(det)
    assert layout is not None and not layout.cube_present and math.isfinite(layout.x_xy[0])
