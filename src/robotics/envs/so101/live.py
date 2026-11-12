import math
import threading
import time

import cv2
import rerun as rr
import rerun.blueprint as rrb

from robotics.envs.so101.arm import JOINTS, SYNC_READ_RETRIES
from robotics.envs.so101.keyboard import EXIT_KEY, HELP_TEXT, HOLD_KEY, JOG_KEYS
from robotics.envs.so101.safety import JogController

METRICS = ["position_deg", "velocity_deg_s", "load_pct", "current_ma", "voltage_v", "temperature_c"]
TIMELINE = "wall_time"
ROBOT_ROOT = "world/robot"
TARGET_ROOT = "world/target"
TARGET_RGBA = [0.2, 0.6, 1.0, 0.35]
CAMERA_LOG_HZ = 10.0
JPEG_QUALITY = 70
CAMERA_LOG_SCALE = 0.5
RERUN_MEMORY_LIMIT = "25%"
VIZ_DEFAULTS = {
    "rerun_hz": 15.0,
    "camera_log_hz": CAMERA_LOG_HZ,
    "camera_log_scale": CAMERA_LOG_SCALE,
    "jpeg_quality": JPEG_QUALITY,
    "viewer_fps": 30.0,
    "rerun_3d": True,
}
LIGHT_VIZ = {"rerun_3d": False, "camera_log_hz": 5.0, "rerun_hz": 10.0}
STATUS_PERIOD_S = 1.0
CAMERA_STOP_TIMEOUT_S = 1.0
BUS_ERRORS = (ConnectionError, OSError)
MAX_CONSECUTIVE_BUS_FAILURES = 25
BUS_WARN_PERIOD_S = 1.0


class StopLoop(Exception):
    pass


class BusFailures:
    """Tolerates transient serial errors; re-raises after too many in a row."""

    def __init__(
        self,
        what: str,
        print_fn=print,
        max_consecutive: int = MAX_CONSECUTIVE_BUS_FAILURES,
        warn_period_s: float = BUS_WARN_PERIOD_S,
    ):
        self.what = what
        self.print_fn = print_fn
        self.max_consecutive = max_consecutive
        self.warn_period_s = warn_period_s
        self.consecutive = 0
        self.last_ok: float | None = None
        self._since: float | None = None
        self._last_warn = -math.inf

    def failed(self, error: BaseException, now: float) -> None:
        self.consecutive += 1
        if self._since is None:
            self._since = self.last_ok if self.last_ok is not None else now
        if self.consecutive >= self.max_consecutive:
            self.print_fn(f"ERROR: {self.what} failed {self.consecutive} times in a row.")
            raise error
        if now - self._last_warn >= self.warn_period_s:
            self._last_warn = now
            self.print_fn(
                f"WARNING: {self.what} failed ({self.consecutive} in a row), skipping: {error}"
            )

    def succeeded(self, now: float) -> float:
        """Returns how long the bus was failing since the last success (0.0 if it was not)."""
        outage = 0.0 if self._since is None else now - self._since
        self.consecutive = 0
        self._since = None
        self.last_ok = now
        return outage


def viz_config(cfg: dict, light: bool = False) -> dict:
    viz = {**VIZ_DEFAULTS, **(cfg.get("viz") or {})}
    if light:
        viz.update(LIGHT_VIZ)
    return viz


class RateLimiter:
    """Decimates a faster loop to about `hz` on average; hz <= 0 or None means every call."""

    def __init__(self, hz: float | None):
        self.period = 1.0 / hz if hz and hz > 0 else 0.0
        self._next = -math.inf

    def ready(self, now: float) -> bool:
        # The quarter-period slack lets a loop running at exactly `hz` fire on every tick despite
        # clock jitter, while the accumulated schedule keeps the long-run average at `hz`.
        if now < self._next - 0.25 * self.period:
            return False
        self._next = max(self._next + self.period, now)
        return True


def make_blueprint(camera_names: list[str], show_3d: bool = True) -> rrb.Blueprint:
    camera_views = [rrb.Spatial2DView(origin=f"cameras/{name}", name=name) for name in camera_names]
    left = [rrb.Spatial3DView(origin="world", name="twin")] if show_3d else []
    if camera_views:
        left.append(rrb.Grid(*camera_views, grid_columns=2))
    plots = [rrb.TimeSeriesView(origin=f"telemetry/{metric}", name=metric) for metric in METRICS]
    if not left:
        return rrb.Blueprint(rrb.Grid(*plots, grid_columns=3), collapse_panels=True)
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(*left),
            rrb.Grid(*plots, grid_columns=2),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def log_series_names() -> None:
    for metric in METRICS:
        for joint in JOINTS:
            rr.log(f"telemetry/{metric}/{joint}", rr.SeriesLines(names=joint), static=True)


def log_telemetry(telemetry: dict[str, dict[str, float]]) -> None:
    for joint, values in telemetry.items():
        for metric in METRICS:
            if metric in values:
                rr.log(f"telemetry/{metric}/{joint}", rr.Scalars(values[metric]))


def downscale(rgb, scale: float):
    if scale >= 1.0:
        return rgb
    height, width = rgb.shape[:2]
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def encode_jpeg(rgb, quality: int = JPEG_QUALITY) -> rr.EncodedImage:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg")


def read_torque_enabled(arm) -> dict[str, bool]:
    raw = arm.bus.sync_read("Torque_Enable", JOINTS, normalize=False, num_retry=SYNC_READ_RETRIES)
    return {joint: bool(raw[joint]) for joint in JOINTS}


class CameraLogger:
    def __init__(
        self,
        cameras: dict,
        max_hz: float = CAMERA_LOG_HZ,
        scale: float = CAMERA_LOG_SCALE,
        quality: int = JPEG_QUALITY,
    ):
        self.cameras = cameras
        self.min_period = 1.0 / max_hz
        self.scale = scale
        self.quality = quality
        self._last_stamp = dict.fromkeys(cameras, 0.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll(self) -> int:
        logged = 0
        for name, camera in self.cameras.items():
            frame, stamp = camera.latest()
            if frame is None or stamp - self._last_stamp[name] < 0.9 * self.min_period:
                continue
            self._last_stamp[name] = stamp
            rr.set_time(TIMELINE, timestamp=stamp)
            rr.log(f"cameras/{name}", encode_jpeg(downscale(frame, self.scale), self.quality))
            logged += 1
        return logged

    @classmethod
    def from_viz(cls, cameras: dict, viz: dict) -> "CameraLogger":
        return cls(
            cameras,
            max_hz=float(viz["camera_log_hz"]),
            scale=float(viz["camera_log_scale"]),
            quality=int(viz["jpeg_quality"]),
        )

    def start(self) -> None:
        if not self.cameras:
            return
        self._thread = threading.Thread(target=self._run, name="camera-logger", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.wait(self.min_period / 3):
            self.poll()


def stop_cameras(camera_logger, cameras: dict, timeout_s: float = CAMERA_STOP_TIMEOUT_S) -> None:
    # Joins are bounded and a repeated Ctrl+C only abandons the join: the threads are daemons, and
    # the rest of the shutdown (arm disconnect) must still run.
    for stoppable in [camera_logger, *cameras.values()]:
        try:
            stoppable.stop(timeout_s)
        except KeyboardInterrupt:
            pass


class LiveSession:
    def __init__(
        self,
        cfg: dict,
        arm,
        cameras: dict,
        twin,
        key_source=None,
        input_fn=input,
        print_fn=print,
        clock=time.monotonic,
        sleep=time.sleep,
        max_ticks: int | None = None,
    ):
        self.cfg = cfg
        self.arm = arm
        self.cameras = cameras
        self.twin = twin
        self.key_source = key_source
        self.input_fn = input_fn
        self.print_fn = print_fn
        self.clock = clock
        self.sleep = sleep
        self.max_ticks = max_ticks
        self.viz = viz_config(cfg)
        self.rerun_limiter = RateLimiter(float(self.viz["rerun_hz"]))
        self._log_now = False
        self.last_measured: dict[str, float] | None = None
        self.jog: JogController | None = None
        self._rejected_reported = False
        self._sent_goal: dict[str, float] | None = None
        self.read_failures = BusFailures("telemetry read", print_fn)
        self.write_failures = BusFailures("goal write", print_fn)

    def run(self, jog: bool) -> None:
        rr.send_blueprint(make_blueprint(list(self.cameras), show_3d=self.viz["rerun_3d"]))
        log_series_names()
        if self.viz["rerun_3d"]:
            self.twin.log_static(ROBOT_ROOT)
        camera_logger = CameraLogger.from_viz(self.cameras, self.viz)
        try:
            for camera in self.cameras.values():
                camera.start()
            camera_logger.start()
            if jog:
                self._run_jog()
            else:
                self._run_monitor()
        except KeyboardInterrupt:
            self.print_fn("\nStopped.")
        finally:
            try:
                stop_cameras(camera_logger, self.cameras)
            finally:
                self.arm.disconnect()

    def _run_monitor(self) -> None:
        torque_on = [joint for joint, on in read_torque_enabled(self.arm).items() if on]
        if torque_on:
            self.print_fn(
                f"WARNING: torque is ON for {torque_on}. "
                "Disabling torque drops the arm under gravity."
            )
            self.input_fn("Support the arm and press Enter to disable torque, or Ctrl+C to quit: ")
            self.arm.disable_torque()
            self.print_fn("Torque disabled.")
        self.print_fn("Monitoring with torque off. Move the arm by hand. Ctrl+C to quit.")
        self._loop(step=None)

    def _run_jog(self) -> None:
        safety = self.cfg["safety"]
        self.print_fn("Jog mode safety settings:")
        for key, value in safety.items():
            self.print_fn(f"  {key}: {value}")
        answer = self.input_fn('Torque will be enabled and the arm will hold. Type "yes" to go: ')
        if answer.strip().lower() != "yes":
            self.print_fn("Not confirmed, torque untouched.")
            return

        torque_may_be_on = True
        try:
            self.arm.hold_and_enable_torque(
                int(safety["torque_limit"]), int(safety["acceleration"])
            )
            self.last_measured = self.arm.read_positions_deg()
            self._sent_goal = dict(self.last_measured)
            self.jog = JogController(
                initial_deg=self.last_measured,
                ranges_deg=self.arm.calibrated_ranges_deg(),
                range_margin_deg=safety["range_margin_deg"],
                max_step_deg=safety["max_step_deg"],
                jog_speed_deg_s=safety["jog_speed_deg_s"],
                deadman_s=safety["deadman_s"],
                pose_margins=self.twin.safety_margins,
            )
            if self.viz["rerun_3d"]:
                self.twin.log_static(TARGET_ROOT, rgba=TARGET_RGBA)
            self.print_fn(HELP_TEXT)
            with self.key_source:
                self._loop(step=self._jog_step)
        finally:
            if torque_may_be_on:
                self._hold_and_ask()

    def _jog_step(self, now: float, measured: dict[str, float]) -> None:
        for key in self.key_source.read_keys():
            key = key.lower()
            if key == EXIT_KEY:
                raise StopLoop
            if key == HOLD_KEY:
                self.jog.reset_to(measured)
                self._sent_goal = None
            elif key in JOG_KEYS:
                joint, direction = JOG_KEYS[key]
                self.jog.press(joint, direction, now)
        self.jog.tick(now, measured)
        # Comparing with the last goal that reached the bus retries a failed write next tick.
        target = self.jog.target
        if target != self._sent_goal and self._send_goal(target, now):
            self._sent_goal = target
        if self.jog.rejected and not self._rejected_reported:
            self.print_fn("Jog rejected: pose too close to the table or outside model joint range.")
        self._rejected_reported = self.jog.rejected
        if self._log_now and self.viz["rerun_3d"]:
            self.twin.set_joints_deg(self.jog.target)
            self.twin.log_pose(TARGET_ROOT)

    def _send_goal(self, goals: dict[str, float], now: float) -> bool:
        try:
            self.arm.set_goal_deg(goals)
        except BUS_ERRORS as e:
            self.write_failures.failed(e, now)
            return False
        self.write_failures.succeeded(now)
        return True

    def _read_telemetry(self, now: float) -> dict[str, dict[str, float]] | None:
        try:
            telemetry = self.arm.read_telemetry()
        except BUS_ERRORS as e:
            self.read_failures.failed(e, now)
            return None
        self.read_failures.succeeded(now)
        return telemetry

    def _hold_and_ask(self) -> None:
        try:
            hold = self.arm.read_positions_deg()
        except (Exception, KeyboardInterrupt) as e:
            self.print_fn(f"Could not read positions ({e!r}), holding last measured pose.")
            hold = self.last_measured
        if hold:
            try:
                self.arm.set_goal_deg(hold)
                self.print_fn("Holding current position.")
            except (Exception, KeyboardInterrupt) as e:
                self.print_fn(f"ERROR sending hold goal: {e}")
        try:
            answer = self.input_fn("Disable torque? Arm will fall, support it first [y/N]: ")
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if answer.strip().lower() in ("y", "yes"):
            self.arm.disable_torque()
            self.print_fn("Torque disabled.")
        else:
            self.print_fn("Torque left ON, arm holds position.")

    def _loop(self, step) -> None:
        period = 1.0 / float(self.cfg["arm"]["telemetry_hz"])
        ticks = 0
        window_ticks = 0
        window_start = next_tick = self.clock()
        max_temp = float("nan")
        while self.max_ticks is None or ticks < self.max_ticks:
            now = self.clock()
            telemetry = self._read_telemetry(now)
            if telemetry is not None:
                measured = {joint: telemetry[joint]["position_deg"] for joint in JOINTS}
                self.last_measured = measured
                self._log_now = self.rerun_limiter.ready(now)
                if self._log_now:
                    self._log_rerun(telemetry, measured)
                max_temp = max(
                    values.get("temperature_c", float("nan")) for values in telemetry.values()
                )
                if step is not None:
                    try:
                        step(now, measured)
                    except StopLoop:
                        break
                window_ticks += 1

            ticks += 1
            if now - window_start >= STATUS_PERIOD_S:
                self._print_status(window_ticks / (now - window_start), max_temp)
                window_start, window_ticks = now, 0

            next_tick += period
            delay = next_tick - self.clock()
            if delay > 0:
                self.sleep(delay)
            else:
                next_tick = self.clock()

    def _log_rerun(self, telemetry: dict, measured: dict[str, float]) -> None:
        rr.set_time(TIMELINE, timestamp=time.time())
        log_telemetry(telemetry)
        if self.viz["rerun_3d"]:
            self.twin.set_joints_deg(measured)
            self.twin.log_pose(ROBOT_ROOT)

    def _print_status(self, loop_hz: float, max_temp: float) -> None:
        cams = " ".join(
            f"{name} {getattr(camera, 'actual_fps', 0.0):.0f}"
            for name, camera in self.cameras.items()
        )
        self.print_fn(
            f"loop {loop_hz:5.1f} Hz | fps: {cams or 'no cameras'} | max temp {max_temp:.0f} C"
        )


def run_live(
    cfg: dict,
    arm,
    cameras: dict,
    twin,
    jog: bool = False,
    key_source=None,
    *,
    input_fn=input,
    print_fn=print,
    clock=time.monotonic,
    sleep=time.sleep,
    max_ticks: int | None = None,
) -> None:
    if jog and key_source is None:
        raise ValueError("jog mode needs a key_source")
    LiveSession(
        cfg,
        arm,
        cameras,
        twin,
        key_source=key_source,
        input_fn=input_fn,
        print_fn=print_fn,
        clock=clock,
        sleep=sleep,
        max_ticks=max_ticks,
    ).run(jog)
