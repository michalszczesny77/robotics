import json
import subprocess
import threading
import time
from pathlib import Path

import cv2


class EpisodeRecorder:
    def __init__(self, run_dir, streams: dict, hz: float = 10.0, jpeg_quality: int = 90):
        self.run_dir = Path(run_dir)
        self.streams = dict(streams)
        self.period = 1.0 / float(hz)
        self.jpeg_quality = int(jpeg_quality)
        self.counts = {name: 0 for name in self.streams}
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self
        for name in self.streams:
            (self.run_dir / name).mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="episode-recorder", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        time_files = {name: open(self.run_dir / name / "times.txt", "a") for name in self.streams}
        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now < next_tick:
                    self._stop.wait(next_tick - now)
                    continue
                next_tick = max(next_tick + self.period, now)
                for name, stream in self.streams.items():
                    frame, _ts = stream.latest()
                    if frame is None:
                        continue
                    path = self.run_dir / name / f"{self.counts[name]:05d}.jpg"
                    if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), params):
                        continue
                    time_files[name].write(f"{time.monotonic():.6f}\n")
                    time_files[name].flush()
                    self.counts[name] += 1
        finally:
            for f in time_files.values():
                f.close()


def git_state() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        )
    except Exception:
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def gripper_tail(arm) -> dict | None:
    try:
        gripper = arm.read_telemetry()["gripper"]
    except Exception:
        return None
    return {
        "position_deg": gripper.get("position_deg"),
        "load_pct": gripper.get("load_pct"),
        "current_ma": gripper.get("current_ma"),
    }


def write_run_meta(run_dir, *, policy, outcome, layout, recorder=None, arm=None) -> Path:
    from robotics.envs.so101.task_gen import layout_to_dict

    meta = {
        "policy": str(policy),
        "status": outcome.get("status"),
        "seconds": round(float(outcome.get("seconds", 0.0)), 3),
        "layout": layout_to_dict(layout),
        "frames": dict(recorder.counts) if recorder is not None else {},
        "git": git_state(),
        "gripper_tail": gripper_tail(arm) if arm is not None else None,
    }
    path = Path(run_dir) / "meta.json"
    path.write_text(json.dumps(meta, indent=2, default=float))
    return path
