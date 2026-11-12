import pytest
from lerobot.motors import MotorCalibration

from robotics.envs.so101 import arm as arm_module
from robotics.envs.so101.arm import JOINTS, So101Arm, UnsafeWriteError

RANGE_MIN, RANGE_MAX = 1000, 3000


class FakeBus:
    def __init__(self, raw_registers=None):
        self.is_connected = False
        self.calibration = {}
        self.log = []
        self.raw = {
            "Present_Position": dict.fromkeys(JOINTS, 2500),
            "Present_Velocity": dict.fromkeys(JOINTS, -1024),
            "Present_Load": dict.fromkeys(JOINTS, -250),
            "Present_Current": dict.fromkeys(JOINTS, 100),
            "Present_Voltage": dict.fromkeys(JOINTS, 121),
            "Present_Temperature": dict.fromkeys(JOINTS, 37),
        }
        self.raw.update(raw_registers or {})

    def connect(self):
        self.is_connected = True
        self.log.append(("connect",))

    def read_calibration(self):
        return {
            joint: MotorCalibration(
                id=i, drive_mode=0, homing_offset=0, range_min=RANGE_MIN, range_max=RANGE_MAX
            )
            for i, joint in enumerate(JOINTS, start=1)
        }

    def _deg(self, raw):
        return (raw - (RANGE_MIN + RANGE_MAX) / 2) * 360 / 4095

    def sync_read(self, register, motors=None, normalize=True, num_retry=0):
        self.log.append(("sync_read", register, num_retry))
        values = self.raw[register]
        if normalize and register == "Present_Position":
            return {joint: self._deg(v) for joint, v in values.items()}
        return dict(values)

    def sync_write(self, register, values, normalize=True):
        self.log.append(("sync_write", register, dict(values), normalize))

    def write(self, register, motor, value, normalize=True, num_retry=0):
        self.log.append(("write", register, motor, value))

    def disconnect(self, disable_torque=True):
        self.log.append(("disconnect", disable_torque))
        self.is_connected = False


@pytest.fixture
def arm():
    arm = So101Arm("/dev/fake", bus=FakeBus())
    arm.connect()
    return arm


def written_registers(bus):
    return [entry[1] for entry in bus.log if entry[0] in ("write", "sync_write")]


def test_connect_reads_calibration_without_writes(arm):
    assert set(arm.bus.calibration) == set(JOINTS)
    assert written_registers(arm.bus) == []


@pytest.mark.parametrize(
    "register",
    [
        "ID",
        "Homing_Offset",
        "Min_Position_Limit",
        "Max_Position_Limit",
        "Baud_Rate",
        "Max_Torque_Limit",
    ],
)
def test_allowlist_rejects_eeprom_registers(arm, register):
    with pytest.raises(UnsafeWriteError):
        arm._write(register, {"gripper": 0})
    assert written_registers(arm.bus) == []


def test_allowlist_rejects_unlock(arm):
    with pytest.raises(UnsafeWriteError):
        arm._write("Lock", {"gripper": 0})
    arm._write("Lock", {"gripper": 1})
    assert written_registers(arm.bus) == ["Lock"]


def test_hold_and_enable_torque_sets_goal_to_present_before_enable(arm):
    arm.hold_and_enable_torque(torque_limit=400, acceleration=20)
    log = [e for e in arm.bus.log if e[0] in ("write", "sync_write")]
    registers = [e[1] for e in log]

    goal_index = registers.index("Goal_Position")
    enable_index = registers.index("Torque_Enable")
    assert goal_index < enable_index
    assert registers.index("Torque_Limit") < enable_index
    assert registers.index("Acceleration") < enable_index
    assert registers.index("Lock") > enable_index

    _, _, goals, normalize = log[goal_index]
    assert goals == arm.bus.raw["Present_Position"]
    assert normalize is False
    assert all(e[3] == 1 for e in log if e[1] in ("Torque_Enable", "Lock"))
    assert {e[2] for e in log if e[1] == "Torque_Enable"} == set(JOINTS)
    assert arm.torque_enabled


@pytest.mark.parametrize("limit,accel", [(-1, 20), (1001, 20), (400, 255)])
def test_hold_and_enable_torque_validates_ranges(arm, limit, accel):
    with pytest.raises(ValueError):
        arm.hold_and_enable_torque(limit, accel)
    assert written_registers(arm.bus) == []


def test_disable_torque_writes_only_torque_enable(arm):
    arm.disable_torque()
    log = [e for e in arm.bus.log if e[0] == "write"]
    assert {e[1] for e in log} == {"Torque_Enable"}
    assert all(e[3] == 0 for e in log)


def test_disconnect_keeps_torque(arm):
    arm.disconnect()
    assert ("disconnect", False) in arm.bus.log


def test_telemetry_unit_conversion(arm):
    telemetry = arm.read_telemetry()
    assert set(telemetry) == set(JOINTS)
    t = telemetry["elbow_flex"]
    assert t["position_deg"] == pytest.approx(500 * 360 / 4095)
    assert t["velocity_deg_s"] == pytest.approx(-90.0)
    assert t["load_pct"] == pytest.approx(-25.0)
    assert t["current_ma"] == pytest.approx(650.0)
    assert t["voltage_v"] == pytest.approx(12.1)
    assert t["temperature_c"] == pytest.approx(37.0)


def test_calibrated_ranges_deg(arm):
    ranges = arm.calibrated_ranges_deg()
    half = 1000 * 360 / 4095
    for joint in JOINTS:
        lo, hi = ranges[joint]
        assert lo == pytest.approx(-half)
        assert hi == pytest.approx(half)


def test_set_goal_deg_clamps_to_calibrated_range(arm):
    arm.set_goal_deg({"shoulder_pan": 500.0, "gripper": 10.0})
    _, register, goals, normalize = arm.bus.log[-1]
    assert register == "Goal_Position" and normalize is True
    assert goals["shoulder_pan"] == pytest.approx(arm.calibrated_ranges_deg()["shoulder_pan"][1])
    assert goals["gripper"] == 10.0


def test_set_goal_deg_rejects_unknown_joint(arm):
    with pytest.raises(ValueError):
        arm.set_goal_deg({"elbow": 0.0})


def test_connect_rejects_invalid_calibration():
    bus = FakeBus()
    bus.read_calibration = lambda: {
        j: MotorCalibration(id=1, drive_mode=0, homing_offset=0, range_min=5, range_max=5)
        for j in JOINTS
    }
    with pytest.raises(RuntimeError):
        So101Arm("/dev/fake", bus=bus).connect()


def test_find_arm_ports(monkeypatch):
    found = {
        "/dev/tty.usbmodem*": ["/dev/tty.usbmodem2", "/dev/tty.usbmodem1"],
        "/dev/tty.usbserial*": ["/dev/tty.usbserial-A"],
    }
    monkeypatch.setattr(arm_module.glob, "glob", lambda pattern: found.get(pattern, []))
    assert arm_module.find_arm_ports() == [
        "/dev/tty.usbmodem1",
        "/dev/tty.usbmodem2",
        "/dev/tty.usbserial-A",
    ]


def reads(bus, register=None):
    return [e for e in bus.log if e[0] == "sync_read" and register in (None, e[1])]


def test_all_sync_reads_retry(arm):
    arm.read_telemetry()
    arm.read_positions_deg()
    arm.hold_and_enable_torque(torque_limit=400, acceleration=20)
    assert reads(arm.bus)
    assert all(e[2] == 2 for e in reads(arm.bus))


def test_slow_telemetry_read_at_most_every_half_second():
    t = [0.0]
    arm = So101Arm("/dev/fake", bus=FakeBus(), clock=lambda: t[0])
    arm.connect()
    voltages = []
    for now in (0.0, 0.1, 0.4, 0.5, 0.6, 0.99, 1.0):
        t[0] = now
        arm.bus.raw["Present_Voltage"] = dict.fromkeys(JOINTS, int(now * 100) + 100)
        voltages.append(arm.read_telemetry()["gripper"]["voltage_v"])
    assert voltages == pytest.approx([10.0, 10.0, 10.0, 15.0, 15.0, 15.0, 20.0])
    assert len(reads(arm.bus, "Present_Voltage")) == 3
    assert len(reads(arm.bus, "Present_Temperature")) == 3
    for register in ("Present_Position", "Present_Velocity", "Present_Load", "Present_Current"):
        assert len(reads(arm.bus, register)) == 7


def test_failed_slow_read_is_retried_next_call():
    t = [0.0]
    bus = FakeBus()
    arm = So101Arm("/dev/fake", bus=bus, clock=lambda: t[0])
    arm.connect()
    arm.read_telemetry()
    original = bus.sync_read

    def failing(register, *args, **kwargs):
        if register == "Present_Voltage":
            raise ConnectionError("no status packet")
        return original(register, *args, **kwargs)

    t[0] = 0.6
    bus.sync_read = failing
    with pytest.raises(ConnectionError):
        arm.read_telemetry()
    bus.sync_read = original
    t[0] = 0.62
    arm.read_telemetry()
    assert len(reads(bus, "Present_Voltage")) == 2


def test_telemetry_keys_unchanged(arm):
    keys = list(arm.read_telemetry()["shoulder_pan"])
    assert keys == [
        "position_deg",
        "velocity_deg_s",
        "load_pct",
        "current_ma",
        "voltage_v",
        "temperature_c",
    ]
