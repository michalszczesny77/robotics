import numpy as np
import pytest

from robotics.envs.so101.primitives import plane_from_touches, snap_to_known
from robotics.envs.so101.recon import Box, match_report

KNOWN = [
    {"name": "cube", "shape": "box", "side_m": 0.03, "height_m": 0.03},
    {"name": "cylinder", "shape": "cylinder", "side_m": 0.03, "height_m": 0.06},
]


def make_box(x, y, half):
    return Box(np.array([x, y, half[2]]), np.array(half), 0.3, 100)


def test_match_report_is_one_to_one_and_flags_missing():
    boxes = [make_box(0.20, 0.0, (0.015,) * 3)]
    truth = [
        {"label": "a", "xyz_m": [0.21, 0.0, 0.03]},
        {"label": "b", "xyz_m": [0.205, 0.0, 0.03]},
    ]
    with pytest.warns(UserWarning, match="found 1 of 2"):
        rows = match_report(boxes, truth)
    assert [r["status"] for r in rows].count("found") == 1
    assert [r["status"] for r in rows].count("not found") == 1


def test_match_report_rejects_far_box():
    boxes = [make_box(0.20, 0.0, (0.015,) * 3)]
    with pytest.warns(UserWarning):
        rows = match_report(boxes, [{"label": "a", "xyz_m": [0.30, 0.0, 0.03]}])
    assert rows[0]["box"] is None


def test_snap_to_known_picks_cube_and_cylinder_and_keeps_raw():
    boxes = [make_box(0.2, 0.0, (0.018, 0.014, 0.012)), make_box(0.3, 0.0, (0.012, 0.016, 0.026))]
    info = [{}, {}]
    snapped = snap_to_known(boxes, info, KNOWN, table_z=0.01)
    assert [b.shape for b in snapped] == ["box", "cylinder"]
    assert snapped[1].half_size[2] == pytest.approx(0.03)
    assert snapped[0].center[2] == pytest.approx(0.01 + 0.015)
    assert info[0]["raw_size_m"][2] == pytest.approx(0.024)


def test_snap_to_known_leaves_unmatched_object():
    boxes = [make_box(0.2, 0.0, (0.025, 0.012, 0.045))]
    snapped = snap_to_known(boxes, [{}], KNOWN, table_z=0.0)
    assert snapped[0] is boxes[0]


def test_plane_from_touches_uses_known_heights():
    truth = [
        {"label": "red", "xyz_m": [0, 0, 0.042]},
        {"label": "blue", "xyz_m": [0, 0, 0.072]},
        {"label": "other", "xyz_m": [0, 0, 0.5]},
    ]
    plane = plane_from_touches(truth, {"red": 0.03, "blue": 0.06})
    assert plane == pytest.approx(0.012)
    assert plane_from_touches(truth[:1], {"red": 0.03}) is None
