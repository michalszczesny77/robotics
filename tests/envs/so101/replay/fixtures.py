"""Index of the recorded real data the replay suite runs on (outputs/ is not in git).

Every helper skips the calling test when the data is missing, so the suite stays green on a
machine that never had the lab recordings.

Data sets (all recorded 2026-11-27 / 2026-12-01 with the real arm and cameras):
  outputs/runs/<stamp>/<run>_try<k>/   meta.json (status, layout), arm_log.npz (time, measured,
                                       target, command in real deg), top/ and wrist/ jpg frames
                                       with times.txt (monotonic s; log time = t - t[0]),
                                       objects.yaml (layout the policy was given)
  outputs/cam_vs_touch/d1              top frames + hand-touched cube/X centres (xy truth)
  outputs/cam_vs_touch/d2              hand-taught grasps: open gripper around the cube, joints
  outputs/cam_vs_touch/d3              cube far from / near / on the X, then the empty table
  outputs/wrist_views/w1               wrist frames + joints + touched cube centre (xy truth)
"""

import importlib.util
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUTS = Path(os.environ.get("SO101_REPLAY_OUTPUTS", REPO_ROOT / "outputs"))
RUNS = OUTPUTS / "runs"
CAM_VS_TOUCH = OUTPUTS / "cam_vs_touch"
WRIST_VIEWS = OUTPUTS / "wrist_views"
RUN_SCRIPT = REPO_ROOT / "scripts" / "so101_run_policy.py"

# What each recorded sample shows (index is 1-based, as in samples.jsonl).
D3_MEANING = {1: "cube far from the X", 2: "cube near the X", 3: "cube on the X", 4: "empty table"}

# Real runs (status returned_home) the shadow expert is replayed against.
SUCCESS_RUNS = ("20261201_182342", "20261201_183016")

MAX_STEP_DEG = 60.0 / 25.0  # scripts/so101_run_policy.py defaults: 60 deg/s at 25 Hz
RANGE_MARGIN_DEG = 5.0
HOVER_STILL_DEG = 0.3
HOVER_MIN_TICKS = 6


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def require(path) -> Path:
    path = Path(path)
    if not path.exists():
        pytest.skip(f"missing recorded data: {path}")
    return path


def read_samples(dataset: Path) -> dict[int, dict]:
    lines = require(dataset / "samples.jsonl").read_text().splitlines()
    return {json.loads(line)["index"]: json.loads(line) for line in lines if line.strip()}


def load_rgb(path) -> np.ndarray:
    """Frames are stored as BGR files; the live camera stream delivers RGB."""
    return cv2.cvtColor(cv2.imread(str(require(path))), cv2.COLOR_BGR2RGB)


def try_dirs(stamp_prefix="") -> list[Path]:
    if not RUNS.exists():
        return []
    return sorted(
        d.parent
        for d in RUNS.glob(f"{stamp_prefix}*/*/meta.json")
        if (d.parent / "arm_log.npz").exists()
    )


def try_id(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


class RecordedTry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.status = self.meta["status"]
        log = np.load(self.path / "arm_log.npz")
        self.time = log["time"]
        self.measured = log["measured"]
        self.target = log["target"]
        self.command = log["command"]

    def frame_times(self, camera="wrist") -> np.ndarray:
        times = np.loadtxt(self.path / camera / "times.txt")
        return times - times[0]

    def frame_rgb(self, index, camera="wrist") -> np.ndarray:
        return load_rgb(self.path / camera / f"{index:05d}.jpg")

    def joints_at(self, t, joint_names) -> dict:
        return {
            name: float(np.interp(t, self.time, self.measured[:, k]))
            for k, name in enumerate(joint_names)
        }

    def hover_window(self):
        """First stretch of >= HOVER_MIN_TICKS ticks where the arm stands still after tick 10
        (the wrist-camera hover). None if there is none."""
        speed = np.r_[9.0, np.abs(np.diff(self.measured, axis=0)).max(axis=1)]
        i = 10
        while i < len(speed) - HOVER_MIN_TICKS:
            if (speed[i : i + HOVER_MIN_TICKS] < HOVER_STILL_DEG).all():
                j = i
                while j < len(speed) and speed[j] < HOVER_STILL_DEG:
                    j += 1
                return i, j
            i += 1
        return None

    def never_moved(self) -> bool:
        window = self.hover_window()
        return window is not None and window[1] - window[0] > 0.8 * len(self.time)


def load_script_twin(cfg):
    """The twin exactly as scripts/so101_run_policy.py builds it (policy table margin)."""
    try:
        spec = importlib.util.spec_from_file_location("so101_run_policy_replay", RUN_SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.build_twin(cfg)
    except Exception:
        from robotics.envs.so101.twin import So101Twin

        twin = cfg["twin"]
        margin = cfg.get("safety", {}).get("policy_table_margin_m", -0.006)
        return So101Twin(
            twin["model_path"], twin.get("joint_map"), twin.get("table_z", 0.0), margin
        )
