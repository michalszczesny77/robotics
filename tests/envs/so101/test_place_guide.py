import numpy as np
import pytest

from robotics.envs.so101 import place_guide as pg
from robotics.envs.so101.task_scene import TaskLayout


def _det(cube=None, x=None, cylinder=None):
    def item(xy):
        return {"present": xy is not None, "xy": xy or (0.0, 0.0)}

    return {"cube": item(cube), "x": item(x), "cylinder": item(cylinder)}


def _rows(det, layout):
    return {name: (text, ok) for name, text, ok in pg.object_status(det, layout)}


def test_object_status_present_on_target():
    layout = TaskLayout()
    det = _det(cube=layout.cube_xy, x=layout.x_xy, cylinder=layout.cylinder_xy)
    rows = _rows(det, layout)
    assert all(ok for _, ok in rows.values())
    assert rows["cube"][0].startswith("0.0 cm")


def test_object_status_off_target_and_not_seen():
    layout = TaskLayout()
    det = _det(
        cube=(layout.cube_xy[0] + 0.05, layout.cube_xy[1]), x=None, cylinder=layout.cylinder_xy
    )
    rows = _rows(det, layout)
    assert rows["cube"][1] is False
    assert rows["cube"][0].startswith("5.0 cm")
    assert rows["x"] == ("not seen", False)
    assert rows["cylinder"][1] is True


def test_object_status_absent_cylinder_wrong_when_detected():
    layout = TaskLayout(cylinder_present=False)
    ok_rows = _rows(_det(cube=layout.cube_xy, x=layout.x_xy), layout)
    assert ok_rows["cylinder"] == ("absent OK", True)
    bad_rows = _rows(_det(cube=layout.cube_xy, x=layout.x_xy, cylinder=(0.2, 0.0)), layout)
    assert bad_rows["cylinder"] == ("remove it", False)


class FakeStream:
    def __init__(self):
        self.calls = 0

    def latest(self):
        self.calls += 1
        if self.calls == 1:
            return None, 0.0
        return np.zeros((4, 4, 3), np.uint8), 0.0


@pytest.mark.parametrize(
    "keys,expected",
    [([-1, 13], "placed"), ([-1, ord("s")], "skip"), ([-1, ord("q")], "quit"), ([27], "quit")],
)
def test_guide_until_placed_returns_key_result(monkeypatch, keys, expected):
    shown = []
    key_iter = iter(keys)
    monkeypatch.setattr(pg.time, "sleep", lambda _s: None)
    monkeypatch.setattr(pg.P, "undistort_image", lambda frame, cam: frame)
    monkeypatch.setattr(pg.P, "detect_scene", lambda *a, **k: _det())
    monkeypatch.setattr(pg, "annotate", lambda frame, *a, **k: (frame, [], False))
    monkeypatch.setattr(pg.cv2, "imshow", lambda window, img: shown.append(window))
    monkeypatch.setattr(pg.cv2, "waitKey", lambda _ms: next(key_iter))
    result = pg.guide_until_placed(
        FakeStream(), {}, None, {}, 0.0, TaskLayout(), "layout_1", window="win"
    )
    assert result == expected
    assert shown and set(shown) == {"win"}
