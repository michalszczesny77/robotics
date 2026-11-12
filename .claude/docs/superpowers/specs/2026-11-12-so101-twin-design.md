# SO-101 digital twin + live sensors (design)

## Status (2026-11-12)
Built beyond the original plan below (the plan text is kept as written):
- Sim control app `scripts/so101_sim_control.py` (`mjpython`): MuJoCo viewer with sliders; modes MIRROR (read only), FOLLOW (real arm follows sim, needs `--allow-move` + typed "yes"), HOLD. Keys: PageDown/F9 engage, Home/F10 hold. Sim is kinematic (no physics). Auto-HOLD on loop stall or sim jump. Rerun is optional (`--rerun`, off by default).
- Safety layer (`safety.py`): joint range clamp, step limit, table clearance; "Move rejected" messages.
- Gripper scale mapping in `joint_map` (`scale: 0.846`, real -65..65 to model -10..100).
- Table touch tool `scripts/so101_table_touch.py` (writes `twin.table_z`).
- Camera calibration tools: `so101_calib_board.py`, `so101_calib_intrinsics.py`, `so101_calib_extrinsics.py` (hand-eye, `--check` overlay).
- Camera naming tool `so101_cameras.py`; setup doctor `so101_setup.py`.
- Local config override `configs/envs/so101_twin.local.yaml` (gitignored, deep-merged; `cameras` replaces).
- Camera set is 2 (`top`, `wrist`), not 4 as in the original goal.
- Agent onboarding: `AGENTS.md`.

Worktree: `/Users/michalszczesny/orca/workspaces/robotics/so101-twin`, branch `so101-twin`.
Stack (installed via uv): lerobot 0.4.4 [feetech], rerun-sdk 0.26.2, mujoco 4.0.1, opencv-python 5.0, numpy 2.2. Python 3.11, macOS.

## Goal
One command opens a Rerun viewer showing: 4 USB cameras (3 static + wrist), a 3D MuJoCo twin of the
SO-101 follower mirroring the real joints live, live per-servo telemetry plots (position, velocity,
load, current, voltage, temperature). Mode A (default): torque off, move arm by hand. Mode B (`--jog`):
terminal keyboard jog with safety limits.

## Hardware facts
- Follower only (no leader). 6 Feetech STS3215 on one bus, IDs 1..6: shoulder_pan, shoulder_lift,
  elbow_flex, wrist_flex, wrist_roll, gripper. Port appears as `/dev/tty.usbmodem*` (or `cu.usbmodem*`).
- Arm calibrated by another person. Calibration lives in servo EEPROM (Homing_Offset, Min/Max_Position_Limit).
  We READ it from the motors. We NEVER run calibration and NEVER write EEPROM registers.
- Mac also exposes built-in camera and an iPhone Continuity camera; they must be excluded by mapping.
- Torque off = arm drops under gravity. Safe stop = hold present position (torque on, goal = present).

## Hard safety rules (code must enforce)
1. No EEPROM writes. Only RAM registers may be written: Torque_Enable, Goal_Position, Goal_Velocity,
   Acceleration, Torque_Limit (verify names/addresses in lerobot `motors/feetech/tables.py`; EEPROM is
   the region below the Lock register / address < 40 on STS3215). Writer asserts against an allowlist.
2. Before enabling torque: Goal_Position := Present_Position (no jump).
3. Jog targets: clamp to calibrated range minus margin, max step per command, twin table-clearance check
   (no arm geom below table z + margin), deadman (no key for >0.25 s -> hold current target).
4. Ctrl+C / exception in jog mode: hold position, then ask user before torque off (arm would fall).

## Layout (all new)
- `src/robotics/envs/so101/arm.py` - bus wrapper over lerobot FeetechMotorsBus
- `src/robotics/envs/so101/safety.py` - pure functions + JogController (deadman)
- `src/robotics/envs/so101/cameras.py` - enumeration + threaded capture
- `src/robotics/envs/so101/twin.py` - MuJoCo model, real->model joint map, table check, Rerun 3D logging
- `src/robotics/envs/so101/config.py` - load `configs/envs/so101_twin.yaml`
- `scripts/so101_probe.py` - read-only hardware check (ports, cameras + thumbnails, one servo read)
- `scripts/so101_cameras.py` - assign names to cameras -> writes camera section of config
- `scripts/so101_fetch_model.py` - downloads MuJoCo Menagerie `robotstudio_so101` to `data/models/so101/`
- `scripts/so101_twin.py` - main app (Rerun viewer, mode A / `--jog`)
- `tests/envs/so101/` - hardware-free tests

## Config `configs/envs/so101_twin.yaml`
```yaml
arm:
  port: auto            # or explicit /dev/tty.usbmodemXXXX
  telemetry_hz: 50
cameras:                # filled by scripts/so101_cameras.py
  # left:  {index: 1, unique_id: "...", width: 640, height: 480, fps: 30}
  # wrist: {...}
twin:
  model_path: data/models/so101/scene.xml
  table_z: 0.0
  table_margin_m: 0.02
  joint_map:            # model_rad = sign * radians(real_deg) + radians(offset_deg)
    shoulder_pan:  {sign: 1, offset_deg: 0}
    shoulder_lift: {sign: 1, offset_deg: 0}
    elbow_flex:    {sign: 1, offset_deg: 0}
    wrist_flex:    {sign: 1, offset_deg: 0}
    wrist_roll:    {sign: 1, offset_deg: 0}
    gripper:       {sign: 1, offset_deg: 0}
safety:
  range_margin_deg: 5
  max_step_deg: 2
  jog_speed_deg_s: 15
  deadman_s: 0.25
  torque_limit: 400     # RAM Torque_Limit, 0..1000
  acceleration: 20      # RAM Acceleration, 0..254
```

## Interfaces
```python
# arm.py
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
def find_arm_ports() -> list[str]
class So101Arm:
    def __init__(self, port: str)
    def connect(self) -> None                       # ping, read calibration from EEPROM, no writes
    def read_telemetry(self) -> dict[str, dict[str, float]]
        # {joint: {"position_deg","velocity","load","current","voltage","temperature"}}
    def read_positions_deg(self) -> dict[str, float]
    def calibrated_ranges_deg(self) -> dict[str, tuple[float, float]]
    def hold_and_enable_torque(self, torque_limit: int, acceleration: int) -> None
    def set_goal_deg(self, goals: dict[str, float]) -> None
    def disable_torque(self) -> None
    def disconnect(self) -> None
# safety.py
def clamp_to_ranges(target, ranges, margin_deg) -> dict
def limit_step(current, target, max_step_deg) -> dict
class JogController:  # holds target, applies key deltas, deadman; pure, time injected
# cameras.py
@dataclass CameraInfo(index: int, name: str, unique_id: str | None)
def list_cameras(max_index=10) -> list[CameraInfo]
class CameraStream:  # threaded; start(), latest() -> (rgb ndarray | None, t), stop()
# twin.py
class So101Twin:
    def __init__(self, model_path, joint_map, table_z, table_margin_m)
    def set_joints_deg(self, joints_deg: dict[str, float]) -> None
    def table_clearance_m(self, joints_deg) -> float   # min z of arm geoms minus table_z
    def is_pose_safe(self, joints_deg) -> bool
    def log_static(self, entity_root="world/robot") -> None  # meshes once
    def log_pose(self, entity_root="world/robot") -> None    # per-body Transform3D
```

## Testing
Hardware-free pytest: safety (clamp, step, deadman), config load, twin (load model, FK changes with joints,
table check), arm register allowlist (mocked bus). Manual hardware test: probe -> cameras naming -> twin
mode A (move by hand, verify cameras + plots + 3D follow) -> tune joint_map -> mode B jog small moves.
