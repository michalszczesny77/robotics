# SO-101 hardware setup

SO-101 follower arm with gripper (USB serial + power), a static `top` USB camera above the robot and a
`wrist` USB camera on the gripper. macOS on Apple Silicon, Python 3.11, `uv`.

## Safety (always)

- The arm is pre-calibrated. Never run lerobot calibration. Never write servo EEPROM. Only RAM
  registers are written: torque, goal position, velocity, acceleration, torque limit.
- Turning torque off makes the arm fall. Support the arm first.
- First motion test only with someone watching and a hand near the arm.
- Never move the arm without an explicit decision by the operator: `--allow-move` and the `yes`
  confirmation prompt are typed by the operator.
- Check flags with `uv run python scripts/<name>.py --help`.

## Prerequisites

- `git`, `uv` (`brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`).
- Camera permission for the terminal app: System Settings > Privacy & Security > Camera. Restart the
  terminal after granting.

## Setup steps

1. `uv sync`
2. `uv run python scripts/so101_fetch_model.py` (downloads the MuJoCo model to `data/models/so101`).
3. `uv run python scripts/so101_setup.py --no-hardware` (setup doctor; numbered PASS/FAIL/SKIP
   checklist with fix hints, exit 0 when required checks pass; `--fetch` downloads the model if
   missing). Fix every FAIL before continuing.
4. Plug in the arm (USB + power) and both cameras (prefer direct ports, avoid hubs).
5. `uv run python scripts/so101_setup.py` (full doctor: camera listing, arm port detection,
   read-only arm probe).
6. Cameras: run `uv run python scripts/so101_cameras.py --names top,wrist`. It lists USB cameras,
   opens a contact sheet in Preview, asks which is which and writes the names and USB unique ids to
   the local config. `--dry-run` only lists. `--include-builtin` also shows built-in/phone cameras
   (excluded by default). The committed `configs/envs/so101_twin.yaml` only has placeholder ids.
7. Live view smoke test (read-only, torque stays off, the arm is moved by hand):
   `uv run python scripts/so101_twin.py`. Flags: `--no-cameras`, `--light` (low-load Rerun),
   `--port PORT`, `--jog` (keyboard jog with torque ON, only with an explicit OK). Check that the twin
   mirrors the real arm and the cameras show.
8. Sim control, mirror only (no motion): `uv run mjpython scripts/so101_sim_control.py`. Must be
   `mjpython` on macOS. The real arm is only read.
9. Sim control with motion (someone watching, hand near the arm):
   `uv run mjpython scripts/so101_sim_control.py --allow-move`, type `yes` at the prompt, focus the
   MuJoCo window, press PageDown (fn+Down) to ENGAGE, move a slider a few degrees, then Home (fn+Left)
   to HOLD. Quit with Ctrl+C (the arm keeps holding; it asks about torque, answer only with the arm
   supported).
10. `uv run pytest -q`.

Other flags of `so101_sim_control.py`: `--config`, `--no-cameras`, `--rerun` (log to Rerun, off by
default), `--debug` (per-joint status line 1/s), `--port PORT`.
Read-only hardware probe: `uv run python scripts/so101_probe.py [--no-cameras]`.

## Machine-local settings

- `configs/envs/so101_twin.local.yaml` is gitignored and deep-merged over
  `configs/envs/so101_twin.yaml`. A `cameras:` section in the local file REPLACES the committed one
  (the committed file has placeholder ids, not your camera ids).
- Tools write there: camera naming, table touch (`twin.table_z`), camera calibration results.
- Do not edit the committed yaml for machine-specific values.

## Table height and camera calibration

- Table height: close the MuJoCo app first (it owns the serial port), then
  `uv run python scripts/so101_table_touch.py [--port PORT] [--config PATH]`. Read only; touch the
  table with the gripper tip by hand; the result is saved to the local config.
- Camera calibration (needs a printed board; arm torque is never enabled by these):
  1. `uv run python scripts/so101_calib_board.py [--out PNG] [--square-mm N ...]` writes a printable
     A4 board to `outputs/calib/`. Print at 100%, measure one square, pass it as `--square-mm`.
  2. `uv run python scripts/so101_calib_intrinsics.py --camera top` (and `--camera wrist`). Flags:
     `--views`, `--min-views`, `--no-auto`, `--images GLOB`. Keys: space grab, u undo, c calibrate,
     q quit.
  3. `uv run python scripts/so101_calib_extrinsics.py --camera top --mount static` (wrist:
     `--mount gripper`). Flags: `--samples`, `--no-auto`, `--solve-only`, `--check` (overlay twin on
     live image), `--port`. The arm is moved by hand (torque off, supported).
  Board flags (`--pattern --cols --rows --square-mm --marker-mm --dictionary`) are shared by all
  calibration scripts.

## Troubleshooting

- Port busy / cannot open serial port: another process holds it (another `so101_*` script, the
  MuJoCo app, lerobot, a serial monitor). Find it with `lsof /dev/tty.usbmodem*` and close it. Only
  one program at a time owns the arm.
- No arm port: replug USB, try another cable/port, check arm power. Pass
  `--port /dev/tty.usbmodemXXXX` if there are several.
- No cameras / black frames: grant the terminal Camera permission and restart it; plug cameras in
  directly (no hub, USB bandwidth); rerun `so101_cameras.py --names top,wrist`.
- MuJoCo window does not open / crashes: use `uv run mjpython ...` on macOS, not `python`.
- "Move rejected" messages: the safety layer blocked a target (table clearance or joint range). Move
  the slider back into range; do not loosen safety to bypass it.
- Laggy UI: Rerun is off by default (`--rerun` enables it); for `so101_twin.py` use `--light`; use
  `--no-cameras`.
- Real arm does not follow after ENGAGE: confirm the `yes` prompt was answered and `--allow-move` was
  passed; sim control falls back to HOLD on loop stalls or sim jumps (Backspace resets the sim: avoid).
