import colorsys
import math
import warnings
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import qmc

from robotics.envs.so101.config import REPO_ROOT
from robotics.envs.so101.task_scene import TaskLayout

EVAL_LAYOUTS_PATH = REPO_ROOT / "configs" / "envs" / "so101_eval_layouts.yaml"

CATEGORIES = ("no_cube", "blocked", "off_path", "no_cylinder")
NO_CUBE, BLOCKED, OFF_PATH, NO_CYLINDER = range(4)
CATEGORY_PROBS = (0.10, 0.495, 0.225, 0.18)

R_RANGE = (0.17, 0.28)
THETA_RANGE = (-math.radians(55), math.radians(55))
CUBE_X_DISTANCE = (0.10, 0.36)
OBJECT_SPACING_M = 0.10
BLOCK_CLEARANCE_M = 0.06
BLOCKED_OFFSET_M = 0.05
OFF_PATH_OFFSET_M = (0.065, 0.15)
BLOCKED_MIN_SPAN_M = 0.21

X_BINS = {"near": (0.0, 0.20), "mid": (0.20, 0.24), "far": (0.24, 1.0)}


def segment_distance(point, start, end) -> float:
    point, start, end = (np.asarray(v, float) for v in (point, start, end))
    seg = end - start
    t = np.clip((point - start) @ seg / (seg @ seg), 0.0, 1.0)
    return float(np.linalg.norm(point - (start + t * seg)))


def is_blocked(cube_xy, x_xy, cylinder_xy) -> bool:
    return segment_distance(cylinder_xy, cube_xy, x_xy) < BLOCK_CLEARANCE_M


def layout_category(layout: TaskLayout) -> int:
    if not layout.cube_present:
        return NO_CUBE
    if not layout.cylinder_present:
        return NO_CYLINDER
    return BLOCKED if is_blocked(layout.cube_xy, layout.x_xy, layout.cylinder_xy) else OFF_PATH


def x_bin(layout: TaskLayout) -> str:
    radius = math.hypot(*layout.x_xy)
    return next(name for name, (lo, hi) in X_BINS.items() if lo <= radius < hi)


def scene_vector(layout: TaskLayout) -> np.ndarray:
    cube = layout.cube_present
    cyl = layout.cylinder_present
    return np.array(
        [
            float(cube),
            *(layout.cube_xy if cube else (0.0, 0.0)),
            layout.cube_yaw if cube else 0.0,
            float(cyl),
            *(layout.cylinder_xy if cyl else (0.0, 0.0)),
            *layout.x_xy,
        ],
        dtype=np.float32,
    )


def _polar(r, theta):
    return (r * math.cos(theta), r * math.sin(theta))


def _lerp(low_high, value):
    return low_high[0] + value * (low_high[1] - low_high[0])


def _random_rgb(rng):
    return colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(0.55, 1.0), rng.uniform(0.55, 0.95))


class LayoutSampler:
    """Draws layouts with space-filling (Sobol) coverage of cube, X and cylinder positions."""

    DIMS = 8

    def __init__(self, seed: int = 0, probs=CATEGORY_PROBS, y_min: float | None = None):
        self.y_min = y_min
        self.rng = np.random.default_rng(seed)
        self.sobol = qmc.Sobol(d=self.DIMS, scramble=True, seed=seed)
        self.probs = np.asarray(probs, float) / np.sum(probs)
        self._buffer = np.empty((0, self.DIMS))

    def _point(self):
        if len(self._buffer) == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._buffer = self.sobol.random(256)
        point, self._buffer = self._buffer[0], self._buffer[1:]
        return point

    def sample(self, category: int | None = None) -> TaskLayout:
        if category is None:
            category = int(self.rng.choice(len(CATEGORIES), p=self.probs))
        while True:
            layout = self._try(category)
            if layout is not None and self._in_region(layout):
                return layout

    def _in_region(self, layout) -> bool:
        if self.y_min is None:
            return True
        points = [layout.x_xy]
        if layout.cube_present:
            points.append(layout.cube_xy)
        if layout.cylinder_present:
            points.append(layout.cylinder_xy)
        return all(p[1] >= self.y_min for p in points)

    def _try(self, category):
        u = self._point()
        r_range, theta_range = R_RANGE, THETA_RANGE
        if self.y_min is not None:
            theta_range = (math.radians(8), THETA_RANGE[1])
        theta_cube, theta_x = _lerp(theta_range, u[1]), _lerp(theta_range, u[3])
        r_cube, r_x = _lerp(r_range, u[0]), _lerp(r_range, u[2])
        if self.y_min is not None and category == BLOCKED:
            r_cube, r_x = 0.255 + 0.03 * u[0], 0.255 + 0.03 * u[2]
            near, far = (
                math.radians(10) + math.radians(8) * u[1],
                math.radians(46) + math.radians(10) * u[3],
            )
            theta_cube, theta_x = (near, far) if u[7] < 0.5 else (far, near)
        cube_xy = _polar(r_cube, theta_cube)
        x_xy = _polar(r_x, theta_x)
        span = float(np.hypot(cube_xy[0] - x_xy[0], cube_xy[1] - x_xy[1]))
        if not CUBE_X_DISTANCE[0] <= span <= CUBE_X_DISTANCE[1]:
            return None
        rng = self.rng
        cylinder_present = category != NO_CYLINDER and (category != NO_CUBE or u[7] < 0.5)
        layout = TaskLayout(
            cube_xy=cube_xy,
            x_xy=x_xy,
            cube_yaw=float(_lerp((-math.pi, math.pi), u[6])),
            cube_present=category != NO_CUBE,
            cylinder_present=cylinder_present,
            cube_rgb=_random_rgb(rng),
            cylinder_rgb=_random_rgb(rng),
        )
        if not cylinder_present:
            return layout
        cube, target = np.array(cube_xy), np.array(x_xy)
        along = (target - cube) / span
        normal = np.array([-along[1], along[0]])
        if category == BLOCKED:
            if span < BLOCKED_MIN_SPAN_M:
                return None
            margin = OBJECT_SPACING_M / span
            t = margin + u[4] * (1 - 2 * margin)
            cyl = cube + t * (target - cube) + (2 * u[5] - 1) * BLOCKED_OFFSET_M * normal
        elif category == OFF_PATH:
            side = 1.0 if u[7] < 0.5 else -1.0
            t = -0.2 + 1.4 * u[4]
            cyl = cube + t * (target - cube) + side * _lerp(OFF_PATH_OFFSET_M, u[5]) * normal
        else:
            cyl = np.array(_polar(_lerp(R_RANGE, u[4]), _lerp(THETA_RANGE, u[5])))
        layout.cylinder_xy = (float(cyl[0]), float(cyl[1]))
        return self._accept(layout, category)

    @staticmethod
    def _accept(layout, category):
        if layout.cylinder_present:
            cyl = np.array(layout.cylinder_xy)
            radius = float(np.hypot(*cyl))
            if not 0.13 <= radius <= 0.30 or abs(math.atan2(cyl[1], cyl[0])) > math.radians(65):
                return None
            if layout.cube_present:
                if np.linalg.norm(cyl - layout.cube_xy) < OBJECT_SPACING_M:
                    return None
            if np.linalg.norm(cyl - layout.x_xy) < OBJECT_SPACING_M:
                return None
        if layout_category(layout) != category:
            return None
        return layout


def layout_to_dict(layout: TaskLayout) -> dict:
    return {
        "cube_xy": [round(float(v), 4) for v in layout.cube_xy],
        "cube_yaw": round(float(layout.cube_yaw), 4),
        "cylinder_xy": [round(float(v), 4) for v in layout.cylinder_xy],
        "x_xy": [round(float(v), 4) for v in layout.x_xy],
        "cube_present": bool(layout.cube_present),
        "cylinder_present": bool(layout.cylinder_present),
    }


def layout_from_dict(entry: dict) -> TaskLayout:
    fields = dict(entry)
    for key in ("cube_xy", "cylinder_xy", "x_xy"):
        if key in fields:
            fields[key] = tuple(float(v) for v in fields[key])
    allowed = TaskLayout.__dataclass_fields__
    return TaskLayout(**{k: v for k, v in fields.items() if k in allowed})


def load_eval_layouts(path: Path | str = EVAL_LAYOUTS_PATH) -> list[tuple[str, TaskLayout]]:
    data = yaml.safe_load(Path(path).read_text())
    return [(entry["name"], layout_from_dict(entry)) for entry in data["layouts"]]
