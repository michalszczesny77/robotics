import json
import time

import numpy as np
import pytest

from robotics.envs.so101.episode_recorder import EpisodeRecorder, write_run_meta
from robotics.envs.so101.task_scene import TaskLayout


class FakeStream:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def latest(self):
        return self.rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), time.time()


class FakeArm:
    def read_telemetry(self):
        return {"gripper": {"position_deg": 3.0, "load_pct": 1.5, "current_ma": 20.0}}


def test_recorder_writes_frames_and_times_for_two_cameras(tmp_path):
    recorder = EpisodeRecorder(tmp_path, {"top": FakeStream(0), "wrist": FakeStream(1)}, hz=50)
    recorder.start()
    time.sleep(0.4)
    recorder.stop()
    assert not recorder._thread.is_alive()
    for name in ("top", "wrist"):
        frames = sorted((tmp_path / name).glob("*.jpg"))
        times = (tmp_path / name / "times.txt").read_text().split()
        assert len(frames) >= 3
        assert frames[0].name == "00000.jpg"
        assert len(times) == len(frames) == recorder.counts[name]
        stamps = [float(t) for t in times]
        assert stamps == sorted(stamps)


def test_stop_without_start_is_safe(tmp_path):
    EpisodeRecorder(tmp_path, {"top": FakeStream(0)}).stop()


def test_write_run_meta(tmp_path):
    recorder = EpisodeRecorder(tmp_path, {"top": FakeStream(0)})
    recorder.counts["top"] = 7
    path = write_run_meta(
        tmp_path,
        policy="expert",
        outcome={"status": "timeout", "seconds": 1.23456},
        layout=TaskLayout(),
        recorder=recorder,
        arm=FakeArm(),
    )
    meta = json.loads(path.read_text())
    assert meta["policy"] == "expert"
    assert meta["status"] == "timeout"
    assert meta["frames"] == {"top": 7}
    assert meta["gripper_tail"]["load_pct"] == pytest.approx(1.5)
    assert "dirty" in meta["git"]
    assert "cube_xy" in meta["layout"] or meta["layout"]
