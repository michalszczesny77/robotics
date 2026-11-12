# AGENTS.md - agent onboarding

## Start here
- Repo: robot learning research (world models, VLA, sim). Python 3.11, `uv`, macOS Apple Silicon.
- Main working feature: SO-101 follower-arm digital twin (MuJoCo sim + real arm + 2 USB cameras `top` and `wrist`). Code: `src/robotics/envs/so101/`, scripts: `scripts/so101_*.py`, config: `configs/envs/so101_twin.yaml`, design: `.claude/docs/superpowers/specs/2026-11-12-so101-twin-design.md`.
- When the human says "start" / "review the repo and start": run the setup below end to end (unless told otherwise), then send the final message template.
- Never invent flags. Check `uv run python scripts/<name>.py --help`.

## SAFETY (read first, applies always)
- The arm is shared and pre-calibrated. NEVER run lerobot calibration. NEVER write servo EEPROM. Only RAM registers: torque, goal position, velocity, acceleration, torque limit.
- Turning torque off makes the arm fall. Ask the human to support the arm first.
- First motion test only with the human watching and a hand near the arm.
- Never move the arm without the human's explicit OK. Do not pass `--allow-move` or type "yes" at the confirm prompt on your own.

## Prerequisites
- macOS on Apple Silicon, `git`, `uv` (`brew install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`).
- Access to the private repo `github.com/michalszczesny77/robotics` (`gh auth login` or SSH key).
- Camera permission for the terminal app: System Settings > Privacy & Security > Camera. Restart the terminal after granting.
- Hardware: SO-101 follower with gripper (USB + power), static `top` camera above the robot, `wrist` camera on the arm.

## Setup steps
1. `git clone git@github.com:michalszczesny77/robotics.git && cd robotics` (or the https URL).
2. `uv sync`
3. `uv run python scripts/so101_fetch_model.py` (downloads the MuJoCo model to `data/models/so101`).
4. `uv run python scripts/so101_setup.py --no-hardware` (setup doctor; numbered PASS/FAIL/SKIP checklist with fix hints, exit 0 when required checks pass; `--fetch` downloads the model if missing). Fix every FAIL before continuing.
5. Ask the human to plug in the arm (USB + power) and both cameras (prefer direct ports, avoid hubs). Wait for confirmation.
6. `uv run python scripts/so101_setup.py` (full doctor: camera listing, arm port detection, read-only arm probe).
7. Cameras: if cameras do not resolve to `top` / `wrist`, run `uv run python scripts/so101_cameras.py --names top,wrist`. It lists USB cameras, opens a contact sheet in Preview, asks which is which, writes names to the local config. `--dry-run` only lists. `--include-builtin` also shows built-in/phone cameras (excluded by default).
8. Live view smoke test (read-only, torque stays off, human moves the arm by hand): `uv run python scripts/so101_twin.py`. Flags: `--no-cameras`, `--light` (low-load Rerun), `--port PORT`, `--jog` (keyboard jog with torque ON: do NOT use without explicit OK). Check the twin mirrors the real arm and cameras show.
9. Sim control, mirror only first (no motion): `uv run mjpython scripts/so101_sim_control.py`. Must be `mjpython` on macOS. The real arm is only read.
10. Sim control with motion (human watching, hand near arm, explicit OK): `uv run mjpython scripts/so101_sim_control.py --allow-move`, type `yes` at the prompt (the human types it), focus the MuJoCo window, press PageDown (fn+Down) to ENGAGE, move a slider a few degrees, then Home (fn+Left) to HOLD. Quit with Ctrl+C.
11. Run `uv run pytest -q`; report results.
12. Send the final message to the human (template below).

Other flags of `so101_sim_control.py`: `--config`, `--no-cameras`, `--rerun` (log to Rerun, off by default), `--debug` (per-joint status line 1/s), `--port PORT`.
Read-only hardware probe: `uv run python scripts/so101_probe.py [--no-cameras]`.

## Machine-local settings
- `configs/envs/so101_twin.local.yaml` is gitignored and deep-merged over `configs/envs/so101_twin.yaml`. A `cameras:` section in the local file REPLACES the committed one (the committed camera ids belong to another machine).
- Tools write there: camera naming, table touch (`twin.table_z`), camera calibration results.
- Never commit it. Do not edit the committed yaml for machine-specific values.

## Optional next steps
- Table height: close the MuJoCo app first (it owns the serial port), then `uv run python scripts/so101_table_touch.py [--port PORT] [--config PATH]`. Read only; human touches the table with the gripper tip by hand; result saved to the local config.
- Camera calibration (needs a printed board; arm torque is never enabled by these):
  1. `uv run python scripts/so101_calib_board.py [--out PNG] [--square-mm N ...]` writes a printable A4 board to `outputs/calib/`. Print at 100%, measure one square, pass it as `--square-mm`.
  2. `uv run python scripts/so101_calib_intrinsics.py --camera top` (and `--camera wrist`). Flags: `--views`, `--min-views`, `--no-auto`, `--images GLOB`. Keys: space grab, u undo, c calibrate, q quit.
  3. `uv run python scripts/so101_calib_extrinsics.py --camera top --mount static` (wrist: `--mount gripper`). Flags: `--samples`, `--no-auto`, `--solve-only`, `--check` (overlay twin on live image), `--port`. The human moves the arm by hand (torque off, supported).
  Board flags (`--pattern --cols --rows --square-mm --marker-mm --dictionary`) are shared by all calib scripts.

## Final message template for the human (5-8 lines)
```
Ready. To operate:
1. Plug in 2 cables: arm USB + arm power (cameras too, directly to the Mac).
2. Run: uv run mjpython scripts/so101_sim_control.py --allow-move   (type "yes" at the prompt)
3. Click the MuJoCo window. fn+Down (PageDown) = ENGAGE, arm follows the sliders. fn+Left (Home) = HOLD.
4. Sliders are in the MuJoCo right panel. Keep a hand near the arm.
5. Ctrl+C quits (arm keeps holding; it will ask about torque, answer only with the arm supported).
6. Problems: see Troubleshooting in AGENTS.md.
```

## Troubleshooting
- Port busy / cannot open serial port: another process holds it (another `so101_*` script, MuJoCo app, lerobot, a serial monitor). Find it with `lsof /dev/tty.usbmodem*` and close it. Only one program at a time owns the arm.
- No arm port: replug USB, try another cable/port, check arm power. Pass `--port /dev/tty.usbmodemXXXX` if several.
- No cameras / black frames: grant the terminal Camera permission and restart it; plug cameras directly (no hub, USB bandwidth); rerun `so101_cameras.py --names top,wrist`.
- MuJoCo window does not open / crashes: use `uv run mjpython ...` on macOS, not `python`.
- "Move rejected" messages: safety layer blocked a target (table clearance or joint range). Move the slider back into range; do not loosen safety to bypass.
- Laggy UI: Rerun is off by default (`--rerun` enables it); for `so101_twin.py` use `--light`; use `--no-cameras`.
- Real arm does not follow after ENGAGE: confirm the `yes` prompt was answered and `--allow-move` was passed; sim control falls back to HOLD on loop stalls or sim jumps (Backspace resets the sim: avoid).

## Git workflow
- `main` always works. One short-lived feature branch per change; optional worktree: `git worktree add ../<name> -b <branch>`.
- PR into `main`, delete the branch after merge.
- Never commit `.env*`, keys, tokens, `.claude/settings.local.json`, `configs/envs/so101_twin.local.yaml`, data/, outputs/. Stage explicit paths.
- Commit/push only when the human asks.
