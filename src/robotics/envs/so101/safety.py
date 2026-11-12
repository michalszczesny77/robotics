from collections.abc import Callable

TABLE_NOISE_M = 0.001
JOINT_NOISE_DEG = 0.2


def _clip(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def margin_range(lo: float, hi: float, margin_deg: float) -> tuple[float, float]:
    if hi - lo <= 2 * margin_deg:
        mid = (lo + hi) / 2
        return mid, mid
    return lo + margin_deg, hi - margin_deg


def clamp_to_ranges(
    target: dict[str, float],
    ranges: dict[str, tuple[float, float]],
    margin_deg: float,
    current: dict[str, float] | None = None,
) -> dict[str, float]:
    # With `current`, a joint already outside the safe band may stay there or move back toward it,
    # but is never pulled in on its own (e.g. a closed gripper resting near its limit).
    out = {}
    for joint, value in target.items():
        lo, hi = margin_range(*ranges[joint], margin_deg)
        if current is not None:
            lo, hi = min(lo, current[joint]), max(hi, current[joint])
        out[joint] = _clip(value, lo, hi)
    return out


def limit_step(
    current: dict[str, float], target: dict[str, float], max_step_deg: float
) -> dict[str, float]:
    return {
        joint: current[joint] + _clip(value - current[joint], -max_step_deg, max_step_deg)
        for joint, value in target.items()
    }


def _noise_tolerance(key: str) -> float:
    return TABLE_NOISE_M if key == "table" else JOINT_NOISE_DEG


def _worsens(key: str, current: float, proposed: float) -> bool:
    if current >= 0:
        return proposed < 0
    return proposed < current - _noise_tolerance(key)


def is_acceptable_move(current: dict[str, float], proposed: dict[str, float]) -> bool:
    # Margins per constraint, negative = violated. A safe pose is always fine; from an unsafe pose a
    # move is fine if no constraint is newly violated, no violated one gets worse beyond sensor
    # noise, and at least one violated constraint strictly improves.
    if all(value >= 0 for value in proposed.values()):
        return True
    if any(_worsens(key, current[key], proposed[key]) for key in proposed):
        return False
    return any(current[key] < 0 and proposed[key] > current[key] for key in proposed)


def describe_violations(margins: dict[str, float]) -> str:
    parts = []
    for key, value in margins.items():
        if value >= 0:
            continue
        if key == "table":
            parts.append(f"table clearance {-value * 1000:.1f} mm below margin")
        else:
            parts.append(f"{key} {-value:.1f} deg outside model range")
    return ", ".join(parts)


class JogController:
    def __init__(
        self,
        initial_deg: dict[str, float],
        ranges_deg: dict[str, tuple[float, float]],
        range_margin_deg: float,
        max_step_deg: float,
        jog_speed_deg_s: float,
        deadman_s: float,
        pose_margins: Callable[[dict], dict[str, float]] | None = None,
    ):
        missing = set(initial_deg) - set(ranges_deg)
        if missing:
            raise ValueError(f"No calibrated range for joints: {sorted(missing)}")
        self.ranges_deg = dict(ranges_deg)
        self.range_margin_deg = range_margin_deg
        self.max_step_deg = max_step_deg
        self.jog_speed_deg_s = jog_speed_deg_s
        self.deadman_s = deadman_s
        self.pose_margins = pose_margins
        self.rejected = False
        self.reset_to(initial_deg)

    @property
    def target(self) -> dict[str, float]:
        return dict(self._target)

    def reset_to(self, measured_deg: dict[str, float]) -> None:
        self._set_target(measured_deg)
        self._presses: dict[str, tuple[int, float]] = {}
        self._last_tick: float | None = None

    def _set_target(self, target: dict[str, float]) -> None:
        self._target = dict(target)
        self._margins = None if self.pose_margins is None else self.pose_margins(self._target)

    def press(self, joint: str, direction: int, now: float) -> None:
        if joint not in self._target:
            raise KeyError(f"Unknown joint: {joint}")
        if direction not in (1, -1):
            raise ValueError(f"direction must be +1 or -1, got {direction}")
        self._presses[joint] = (direction, now)

    def active_joints(self, now: float) -> dict[str, int]:
        return {
            joint: direction
            for joint, (direction, pressed_at) in self._presses.items()
            if 0 <= now - pressed_at <= self.deadman_s
        }

    def tick(self, now: float, measured_deg: dict[str, float]) -> dict[str, float] | None:
        dt = 0.0 if self._last_tick is None else _clip(now - self._last_tick, 0.0, self.deadman_s)
        self._last_tick = now
        self.rejected = False

        active = self.active_joints(now)
        self._presses = {joint: self._presses[joint] for joint in active}
        if not active or dt == 0.0:
            return None

        proposed = dict(self._target)
        for joint, direction in active.items():
            previous = self._target[joint]
            # A target already outside the safe band may only move back toward it, never snap.
            lo, hi = margin_range(*self.ranges_deg[joint], self.range_margin_deg)
            value = _clip(
                previous + direction * self.jog_speed_deg_s * dt,
                min(lo, previous),
                max(hi, previous),
            )
            value = measured_deg[joint] + _clip(
                value - measured_deg[joint], -self.max_step_deg, self.max_step_deg
            )
            # Never move against the pressed direction (e.g. when the servo lags under load).
            if direction * (value - previous) <= 0:
                value = previous
            proposed[joint] = value

        if proposed == self._target:
            return None
        if self.pose_margins is not None and not is_acceptable_move(
            self._margins, self.pose_margins(proposed)
        ):
            self.rejected = True
            return None
        self._set_target(proposed)
        return dict(proposed)
