import glob
import math
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.feetech.tables import MODEL_RESOLUTION

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MOTOR_MODEL = "sts3215"
PORT_PATTERNS = ("/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/tty.wchusbserial*")

# RAM (SRAM) registers only. Everything below Torque_Enable (address 40) is EEPROM.
WRITABLE_REGISTERS = frozenset(
    {"Torque_Enable", "Goal_Position", "Goal_Velocity", "Acceleration", "Torque_Limit", "Lock"}
)
ACKED_REGISTERS = frozenset({"Torque_Enable", "Acceleration", "Torque_Limit", "Lock"})

SYNC_READ_RETRIES = 2
POSITION_READ_ATTEMPTS = 5
FAST_TELEMETRY = {
    "velocity_deg_s": ("Present_Velocity", lambda raw: raw * 360 / 4096),
    "load_pct": ("Present_Load", lambda raw: raw / 10),
    "current_ma": ("Present_Current", lambda raw: raw * 6.5),
}
# Voltage and temperature change slowly; reading them every tick only adds bus traffic.
SLOW_TELEMETRY = {
    "voltage_v": ("Present_Voltage", lambda raw: raw / 10),
    "temperature_c": ("Present_Temperature", lambda raw: float(raw)),
}
SLOW_TELEMETRY_PERIOD_S = 0.5


class UnsafeWriteError(RuntimeError):
    pass


def find_arm_ports() -> list[str]:
    return sorted(port for pattern in PORT_PATTERNS for port in glob.glob(pattern))


def make_bus(port: str) -> FeetechMotorsBus:
    motors = {
        name: Motor(motor_id, MOTOR_MODEL, MotorNormMode.DEGREES)
        for motor_id, name in enumerate(JOINTS, start=1)
    }
    return FeetechMotorsBus(port=port, motors=motors)


def raw_to_deg(raw: float, range_min: int, range_max: int, resolution: int) -> float:
    mid = (range_min + range_max) / 2
    return (raw - mid) * 360 / (resolution - 1)


class So101Arm:
    def __init__(self, port: str, bus=None, clock=time.monotonic):
        self.port = port
        self.bus = bus if bus is not None else make_bus(port)
        self.clock = clock
        self.torque_enabled = False
        self._slow_telemetry: dict[str, dict[str, float]] | None = None
        self._slow_read_at = -math.inf

    @property
    def is_connected(self) -> bool:
        return bool(self.bus.is_connected)

    def connect(self) -> None:
        self.bus.connect()
        calibration = self.bus.read_calibration()
        missing = set(JOINTS) - set(calibration)
        if missing:
            raise RuntimeError(f"No calibration read for joints: {sorted(missing)}")
        flat = [j for j in JOINTS if calibration[j].range_min >= calibration[j].range_max]
        if flat:
            raise RuntimeError(f"Invalid EEPROM calibration (min >= max) for joints: {flat}")
        self.bus.calibration = calibration

    def _write(self, register: str, values: dict[str, float], normalize: bool = False) -> None:
        if register not in WRITABLE_REGISTERS:
            raise UnsafeWriteError(f"Refusing to write register '{register}' (not RAM allowlisted)")
        if register == "Lock" and any(v != 1 for v in values.values()):
            raise UnsafeWriteError("Lock may only be set to 1 (unlocking enables EEPROM writes)")
        unknown = set(values) - set(JOINTS)
        if unknown:
            raise ValueError(f"Unknown joints: {sorted(unknown)}")
        if register in ACKED_REGISTERS:
            for joint, value in values.items():
                self.bus.write(register, joint, value, normalize=normalize, num_retry=2)
        else:
            self.bus.sync_write(register, values, normalize=normalize)

    def _sync_read(self, register: str, normalize: bool = True) -> dict:
        return self.bus.sync_read(
            register, JOINTS, normalize=normalize, num_retry=SYNC_READ_RETRIES
        )

    def _read_converted(self, registers: dict) -> dict[str, dict[str, float]]:
        values = {joint: {} for joint in JOINTS}
        for key, (register, convert) in registers.items():
            raw = self._sync_read(register, normalize=False)
            for joint in JOINTS:
                values[joint][key] = float(convert(raw[joint]))
        return values

    def read_positions_deg(self) -> dict[str, float]:
        for attempt in range(POSITION_READ_ATTEMPTS):
            try:
                positions = self._sync_read("Present_Position")
                break
            except ConnectionError:
                if attempt == POSITION_READ_ATTEMPTS - 1:
                    raise
                time.sleep(0.01)
        return {joint: float(positions[joint]) for joint in JOINTS}

    def read_telemetry(self) -> dict[str, dict[str, float]]:
        telemetry = {
            joint: {"position_deg": deg} for joint, deg in self.read_positions_deg().items()
        }
        fast = self._read_converted(FAST_TELEMETRY)
        now = self.clock()
        if self._slow_telemetry is None or now - self._slow_read_at >= SLOW_TELEMETRY_PERIOD_S:
            self._slow_telemetry = self._read_converted(SLOW_TELEMETRY)
            self._slow_read_at = now
        for joint in JOINTS:
            telemetry[joint].update(fast[joint])
            telemetry[joint].update(self._slow_telemetry[joint])
        return telemetry

    def calibrated_ranges_deg(self) -> dict[str, tuple[float, float]]:
        if not self.bus.calibration:
            raise RuntimeError("Not connected: calibration not read yet")
        resolution = MODEL_RESOLUTION[MOTOR_MODEL]
        ranges = {}
        for joint in JOINTS:
            cal = self.bus.calibration[joint]
            ranges[joint] = (
                raw_to_deg(cal.range_min, cal.range_min, cal.range_max, resolution),
                raw_to_deg(cal.range_max, cal.range_min, cal.range_max, resolution),
            )
        return ranges

    def hold_and_enable_torque(self, torque_limit: int, acceleration: int) -> None:
        if not 0 <= torque_limit <= 1000:
            raise ValueError(f"torque_limit must be in 0..1000, got {torque_limit}")
        if not 0 <= acceleration <= 254:
            raise ValueError(f"acceleration must be in 0..254, got {acceleration}")
        self._write("Torque_Limit", dict.fromkeys(JOINTS, int(torque_limit)))
        self._write("Acceleration", dict.fromkeys(JOINTS, int(acceleration)))
        # Raw ticks avoid float round-trip truncation: goal is exactly the present position.
        present = self._sync_read("Present_Position", normalize=False)
        self._write("Goal_Position", {joint: int(present[joint]) for joint in JOINTS})
        self._write("Torque_Enable", dict.fromkeys(JOINTS, 1))
        self._write("Lock", dict.fromkeys(JOINTS, 1))
        self.torque_enabled = True

    def set_goal_deg(self, goals: dict[str, float]) -> None:
        ranges = self.calibrated_ranges_deg()
        clamped = {
            joint: min(ranges[joint][1], max(ranges[joint][0], float(value)))
            for joint, value in goals.items()
            if joint in ranges
        }
        unknown = set(goals) - set(clamped)
        if unknown:
            raise ValueError(f"Unknown joints: {sorted(unknown)}")
        self._write("Goal_Position", clamped, normalize=True)

    def disable_torque(self) -> None:
        self._write("Torque_Enable", dict.fromkeys(JOINTS, 0))
        self.torque_enabled = False

    def disconnect(self) -> None:
        if self.is_connected:
            self.bus.disconnect(disable_torque=False)
