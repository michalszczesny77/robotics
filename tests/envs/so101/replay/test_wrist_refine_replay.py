import json
import math
import time

import numpy as np
import pytest
import yaml

from robotics.envs.so101.arm import JOINTS
from robotics.envs.so101.wrist_refine import (
    MAX_SHIFT_M,
    WristRefiner,
    combine_views,
    refine_cube,
)

from .fixtures import WRIST_VIEWS, RecordedTry, load_rgb, require, try_dirs, try_id

HOVER_TRIES = [
    d
    for d in try_dirs("20261201_")
    if RecordedTry(d).hover_window() is not None and not RecordedTry(d).never_moved()
]
IDLE_TRIES = [d for d in try_dirs("20261201_") if RecordedTry(d).never_moved()]
MAX_VIEWS = 5
MAX_RADIAL_CORRECTION_M = 0.025


def _prior(rec):
    cube = yaml.safe_load((rec.path / "objects.yaml").read_text())["cube"]
    return np.array(cube["xy"], float), math.radians(float(cube["yaw_deg"]))


def _hover_frames(rec):
    start, stop = rec.hover_window()
    t0, t1 = rec.time[start], rec.time[stop - 1]
    times = rec.frame_times("wrist")
    inside = [k for k in range(len(times)) if t0 <= times[k] <= t1]
    keep = np.unique(np.linspace(0, len(inside) - 1, min(MAX_VIEWS, len(inside))).astype(int))
    return [(inside[i], times[inside[i]]) for i in keep]


def _refine_hover(rec, cfg, twin, wrist_cam, prior_xy):
    results = []
    for index, t in _hover_frames(rec):
        joints = rec.joints_at(t, JOINTS)
        results.append(
            refine_cube(rec.frame_rgb(index), joints, cfg, twin, cam=wrist_cam, prior_xy=prior_xy)
        )
    return results


@pytest.mark.skipif(not HOVER_TRIES, reason="no recorded 20261201 hover runs in outputs/runs")
@pytest.mark.parametrize("path", HOVER_TRIES, ids=try_id)
def test_hover_frames_find_the_cube_and_correct_outward(path, cfg, twin, wrist_cam):
    rec = RecordedTry(path)
    prior_xy, _ = _prior(rec)
    results = _refine_hover(rec, cfg, twin, wrist_cam, prior_xy)
    found = [r for r in results if r is not None]
    assert found, "wrist camera never found the cube at the hover"
    clean = [r for r in found if not r["clipped"] and r["score"] >= 0.6]
    assert clean, "no clean (unclipped, good silhouette) view at the hover"
    shift = np.median([r["xy"] for r in clean], axis=0) - prior_xy
    outward = prior_xy / np.linalg.norm(prior_xy)
    radial, tangential = float(shift @ outward), float(shift @ [-outward[1], outward[0]])
    assert 0.0 < radial < MAX_RADIAL_CORRECTION_M, (
        f"correction must point away from the base: radial {1000 * radial:+.1f} mm, "
        f"tangential {1000 * tangential:+.1f} mm"
    )
    assert np.linalg.norm(shift) < MAX_SHIFT_M


@pytest.mark.skipif(not IDLE_TRIES, reason="no recorded idle (cube not in view) tries")
@pytest.mark.parametrize("path", IDLE_TRIES, ids=try_id)
def test_cube_out_of_view_gives_no_correction(path, cfg, twin, wrist_cam):
    rec = RecordedTry(path)
    prior_xy, prior_yaw = _prior(rec)
    times = rec.frame_times("wrist")
    picks = np.linspace(0, len(times) - 1, 6).astype(int)
    results = [
        refine_cube(
            rec.frame_rgb(int(k)),
            rec.joints_at(times[k], JOINTS),
            cfg,
            twin,
            cam=wrist_cam,
            prior_xy=prior_xy,
        )
        for k in picks
    ]
    assert combine_views(results, prior_xy, prior_yaw) is None


def test_blank_frame_gives_no_cube(cfg, twin, wrist_cam):
    blank = np.zeros((480, 640, 3), np.uint8)
    home = {j: 0.0 for j in JOINTS}
    assert refine_cube(blank, home, cfg, twin, cam=wrist_cam) is None


class ReplayStream:
    """Stands in for CameraStream: latest() hands out recorded RGB frames with rising stamps."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = 0

    def latest(self):
        if not self.frames:
            return None, 0.0
        frame = self.frames[self.calls % len(self.frames)]
        self.calls += 1
        return frame, time.time() + 0.2 * self.calls


@pytest.mark.skipif(not HOVER_TRIES, reason="no recorded 20261201 hover runs in outputs/runs")
def test_wrist_refiner_class_on_recorded_hover(cfg, twin, wrist_cam):
    rec = RecordedTry(HOVER_TRIES[-1])
    prior_xy, prior_yaw = _prior(rec)
    frames = [rec.frame_rgb(i) for i, _ in _hover_frames(rec)[:3]]
    t = _hover_frames(rec)[1][1]
    refiner = WristRefiner(cfg, twin, ReplayStream(frames), frames=3, timeout_s=3.0)
    estimate = refiner(rec.joints_at(t, JOINTS), prior_xy, prior_yaw)
    assert estimate is not None and estimate["views"] >= 2
    shift = np.asarray(estimate["xy"]) - prior_xy
    assert shift @ (prior_xy / np.linalg.norm(prior_xy)) > 0


def test_wrist_refiner_falls_back_when_no_frames(cfg, twin, wrist_cam):
    refiner = WristRefiner(cfg, twin, ReplayStream([]), frames=3, timeout_s=0.1)
    assert refiner({j: 0.0 for j in JOINTS}, (0.25, 0.1), 0.0) is None


def test_w1_wrist_views_match_touched_cube_centres(cfg, twin, wrist_cam):
    samples = read_samples_w1()
    errors = []
    for cube in samples:
        centre = np.asarray(cube["centre_xyz"][:2])
        for view in cube["views"][::3]:
            result = refine_cube(
                load_rgb(WRIST_VIEWS / "w1" / view["image"]),
                view["joints_deg"],
                cfg,
                twin,
                cam=wrist_cam,
            )
            if result is not None and not result["clipped"] and result["score"] >= 0.6:
                errors.append(1000 * math.dist(result["xy"], centre))
    assert len(errors) >= 6, "too few clean wrist views in w1"
    assert max(errors) < 12.0, f"w1 wrist xy errors (mm): {np.round(errors, 1).tolist()}"
    assert float(np.mean(errors)) < 8.0


def read_samples_w1():
    path = require(WRIST_VIEWS / "w1" / "samples.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
