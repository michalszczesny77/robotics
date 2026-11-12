import json
import logging
import subprocess
import time

import numpy as np
import pytest

from robotics.envs.so101 import cameras
from robotics.envs.so101.cameras import (
    CameraInfo,
    CameraStream,
    detected_cameras,
    list_cameras,
    resolve_cameras,
)

SWIFT_OUT = (
    "6C707041-05AC-0010-000C-000000000001\tMacBook Air Camera\tMacBook Air Camera\n"
    "0x112000010bb2b08\tUSB Camera\tUVC Camera VendorID_4283 ProductID_11016\n"
    "7A75665A-4633-4650-8B91-AEF500000001\tkomórka michał Camera\tiPhone16,1\n"
    "0x111000010bb2b08\tUSB Camera\tUVC Camera VendorID_4283 ProductID_11016\n"
)

PROFILER = {
    "SPCameraDataType": [
        {
            "_name": "MacBook Air Camera",
            "spcamera_model-id": "MacBook Air Camera",
            "spcamera_unique-id": "6C707041-05AC-0010-000C-000000000001",
        },
        {
            "_name": "USB Camera",
            "spcamera_model-id": "UVC Camera VendorID_1 ProductID_2",
            "spcamera_unique-id": "0x1420000000010002",
        },
        {
            "_name": "USB Camera",
            "spcamera_model-id": "UVC Camera VendorID_1 ProductID_2",
            "spcamera_unique-id": "0x1410000000010002",
        },
    ]
}


class FakeCapture:
    def __init__(self, opened=True, frames=None):
        self.opened = opened
        self.frames = list(frames or [])
        self.props = {}
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def read(self):
        if self.frames:
            frame = self.frames.pop(0)
            return frame is not None, frame
        time.sleep(0.002)
        return False, None

    def release(self):
        self.released = True


class EndlessCapture(FakeCapture):
    def read(self):
        time.sleep(0.005)
        return True, np.full((4, 6, 3), (1, 2, 3), dtype=np.uint8)


def patch_capture(monkeypatch, factory):
    monkeypatch.setattr(cameras.cv2, "VideoCapture", lambda index, backend: factory(index))


def patch_subprocess(monkeypatch, swift=None, profiler=None):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd[0])
        result = {"swift": swift, "system_profiler": profiler}[cmd[0]]
        if result is None:
            raise FileNotFoundError(cmd[0])
        if isinstance(result, Exception):
            raise result
        stdout = result if isinstance(result, str) else json.dumps(result)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(cameras.subprocess, "run", fake_run)
    return calls


def forbid_capture(monkeypatch):
    def fail(index, backend):
        pytest.fail(f"VideoCapture({index}) opened a camera")

    monkeypatch.setattr(cameras.cv2, "VideoCapture", fail)


def bgr(value):
    return np.full((4, 6, 3), value, dtype=np.uint8)


def test_list_cameras_default_usb_only_without_opening(monkeypatch):
    forbid_capture(monkeypatch)
    calls = patch_subprocess(monkeypatch, swift=SWIFT_OUT)

    cams = list_cameras()

    assert [(c.index, c.unique_id) for c in cams] == [
        (0, "0x111000010bb2b08"),
        (1, "0x112000010bb2b08"),
    ]
    assert all(c.is_usb for c in cams)
    assert calls == ["swift"]


def test_list_cameras_include_builtin_maps_indices_by_sorted_unique_id(monkeypatch):
    forbid_capture(monkeypatch)
    patch_subprocess(monkeypatch, swift=SWIFT_OUT)

    cams = list_cameras(include_builtin=True)

    assert [(c.index, c.name) for c in cams] == [
        (0, "USB Camera"),
        (1, "USB Camera"),
        (2, "MacBook Air Camera"),
        (3, "komórka michał Camera"),
    ]
    assert cams[3].model_id == "iPhone16,1"
    assert [c.is_usb for c in cams] == [True, True, False, False]


def test_list_cameras_falls_back_to_system_profiler(monkeypatch):
    forbid_capture(monkeypatch)
    calls = patch_subprocess(
        monkeypatch, swift=subprocess.CalledProcessError(1, "swift"), profiler=PROFILER
    )

    cams = list_cameras(include_builtin=True)

    assert calls == ["swift", "system_profiler"]
    assert [c.unique_id for c in cams] == [
        "0x1410000000010002",
        "0x1420000000010002",
        "6C707041-05AC-0010-000C-000000000001",
    ]
    assert [c.index for c in cams] == [0, 1, 2]
    assert cams[2].name == "MacBook Air Camera"


def test_list_cameras_no_mapping_refuses_to_probe_by_default(monkeypatch):
    forbid_capture(monkeypatch)
    patch_subprocess(monkeypatch, profiler=subprocess.TimeoutExpired("system_profiler", 20))

    assert list_cameras() == []
    assert detected_cameras() is None


def test_list_cameras_missing_unique_id_is_unreliable(monkeypatch):
    forbid_capture(monkeypatch)
    payload = {"SPCameraDataType": [{"_name": "USB Camera", "spcamera_unique-id": "0x1"}, {}]}
    patch_subprocess(monkeypatch, profiler=payload)

    assert detected_cameras() is None
    assert list_cameras() == []


def test_list_cameras_no_cameras(monkeypatch):
    forbid_capture(monkeypatch)
    patch_subprocess(monkeypatch, swift="")

    assert detected_cameras() == []
    assert list_cameras(include_builtin=True) == []


def test_list_cameras_include_builtin_probes_when_mapping_unknown(monkeypatch):
    created = []

    def factory(index):
        created.append(FakeCapture(opened=index < 3))
        return created[-1]

    patch_capture(monkeypatch, factory)
    patch_subprocess(monkeypatch)

    cams = list_cameras(max_index=4, include_builtin=True)

    assert cams == [CameraInfo(i, None, None) for i in range(3)]
    assert cams[0].is_usb is None
    assert len(created) == 4 and all(c.released for c in created)


def test_stream_delivers_rgb_frames_and_stops(monkeypatch):
    patch_capture(monkeypatch, lambda index: EndlessCapture())
    stream = CameraStream("left", 0).start()
    try:
        deadline = time.time() + 2
        while stream.latest()[0] is None and time.time() < deadline:
            time.sleep(0.01)
        frame, stamp = stream.latest()
        assert frame is not None
        assert tuple(frame[0, 0]) == (3, 2, 1)
        assert stamp > 0
        assert stream.connected
        time.sleep(0.1)
        assert stream.actual_fps > 0
    finally:
        stream.stop()
    assert not stream._thread.is_alive()
    assert not stream.connected


def test_stream_latest_does_not_block_before_frames(monkeypatch):
    patch_capture(monkeypatch, lambda index: FakeCapture(frames=[]))
    stream = CameraStream("top", 0, disconnect_after_s=10).start()
    start = time.monotonic()
    assert stream.latest() == (None, 0.0)
    assert time.monotonic() - start < 0.05
    stream.stop()
    assert not stream._thread.is_alive()


def test_stream_disconnect_keeps_last_frame_and_logs_once(monkeypatch, caplog):
    cap = FakeCapture(frames=[bgr(10), bgr(20)])
    patch_capture(monkeypatch, lambda index: cap)
    caplog.set_level(logging.WARNING, logger=cameras.__name__)

    stream = CameraStream("wrist", 3, disconnect_after_s=0.05).start()
    stream._thread.join(2)

    assert not stream._thread.is_alive()
    frame, stamp = stream.latest()
    assert frame is not None and frame[0, 0, 0] == 20
    assert time.time() - stamp >= 0.05
    assert not stream.connected
    warnings = [r for r in caplog.records if "stopped delivering frames" in r.getMessage()]
    assert len(warnings) == 1
    assert cap.released
    stream.stop()


def test_stream_opened_without_frames_logs_permission_hint(monkeypatch, caplog):
    patch_capture(monkeypatch, lambda index: FakeCapture(frames=[]))
    caplog.set_level(logging.WARNING, logger=cameras.__name__)

    stream = CameraStream("left", 0, disconnect_after_s=0.05).start()
    stream._thread.join(2)

    assert stream.latest() == (None, 0.0)
    assert any("no frames" in r.getMessage() for r in caplog.records)


def test_stream_open_failure(monkeypatch, caplog):
    patch_capture(monkeypatch, lambda index: FakeCapture(opened=False))
    caplog.set_level(logging.ERROR, logger=cameras.__name__)

    stream = CameraStream("left", 7).start()
    stream._thread.join(2)

    assert stream.latest() == (None, 0.0)
    assert any("failed to open" in r.getMessage() for r in caplog.records)


def test_stream_configures_capture(monkeypatch):
    cap = EndlessCapture()
    patch_capture(monkeypatch, lambda index: cap)
    stream = CameraStream("left", 0, width=1280, height=720, fps=15).start()
    time.sleep(0.05)
    stream.stop()
    assert cap.props[cameras.cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert cap.props[cameras.cv2.CAP_PROP_FRAME_HEIGHT] == 720
    assert cap.props[cameras.cv2.CAP_PROP_FPS] == 15


AVAILABLE = [
    CameraInfo(0, "USB Camera", "0x1410000000010002"),
    CameraInfo(1, "USB Camera", "0x1420000000010002"),
    CameraInfo(2, "MacBook Air Camera", "6C707041-05AC-0010-000C-000000000001"),
]


def test_resolve_prefers_unique_id_over_stale_index():
    cfg = {"left": {"index": 0, "unique_id": "0x1420000000010002", "width": 320}}

    resolved = resolve_cameras(cfg, available=AVAILABLE)

    assert resolved == {
        "left": {"name": "left", "index": 1, "width": 320, "height": 480, "fps": 30}
    }


def test_resolve_skips_unique_id_not_connected():
    cfg = {
        "left": {"index": 0, "unique_id": "0x9999000000010002"},
        "right": {"index": 5, "unique_id": "0x1410000000010002"},
    }

    resolved = resolve_cameras(cfg, available=AVAILABLE)

    assert list(resolved) == ["right"]
    assert resolved["right"]["index"] == 0


def test_resolve_falls_back_to_index_without_ids():
    cfg = {"top": {"index": 2}, "wrist": {"index": 4, "unique_id": "0x1410000000010002"}}
    unreliable = [CameraInfo(i, None, None) for i in range(5)]

    resolved = resolve_cameras(cfg, available=unreliable)

    assert {name: c["index"] for name, c in resolved.items()} == {"top": 2, "wrist": 4}


def test_resolve_does_not_list_when_no_unique_ids(monkeypatch):
    monkeypatch.setattr(cameras, "detected_cameras", lambda: pytest.fail("listed"))

    resolved = resolve_cameras({"top": {"index": 1}, "empty": None})

    assert list(resolved) == ["top"]


def test_resolve_unique_ids_without_opening_any_camera(monkeypatch):
    forbid_capture(monkeypatch)
    patch_subprocess(monkeypatch, swift=SWIFT_OUT)

    resolved = resolve_cameras(
        {
            "left": {"index": 0, "unique_id": "0x112000010bb2b08"},
            "front": {"unique_id": "6C707041-05AC-0010-000C-000000000001"},
        }
    )

    assert {name: c["index"] for name, c in resolved.items()} == {"left": 1, "front": 2}


def test_resolve_falls_back_to_index_when_mapping_unknown(monkeypatch):
    forbid_capture(monkeypatch)
    patch_subprocess(monkeypatch)

    resolved = resolve_cameras({"left": {"index": 1, "unique_id": "0x112000010bb2b08"}})

    assert resolved["left"]["index"] == 1


def test_resolve_duplicate_index_raises():
    with pytest.raises(ValueError):
        resolve_cameras({"a": {"index": 1}, "b": {"index": 1}}, available=[])


def test_resolve_empty():
    assert resolve_cameras(None) == {}


def test_grab_frame_returns_last_rgb(monkeypatch):
    patch_capture(monkeypatch, lambda index: FakeCapture(frames=[bgr(1), bgr(2), None]))

    opened, frame = cameras.grab_frame(0, warmup_frames=3)

    assert opened and frame[0, 0, 0] == 2


def test_grab_frame_not_opened(monkeypatch):
    patch_capture(monkeypatch, lambda index: FakeCapture(opened=False))

    assert cameras.grab_frame(0) == (False, None)


def test_contact_sheet_layout():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tiles = [("[0] komórka michał Camera", frame), ("[1] x", None), ("[2] y", frame), ("[3]", None)]

    sheet = cameras.contact_sheet(tiles, tile_size=(160, 120), columns=3)

    assert sheet.shape == (240, 480, 3)
    assert cameras.ascii_label("komórka michał") == "komorka michal"
