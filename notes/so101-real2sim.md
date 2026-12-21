# SO-101 real2sim: scan the table with the robot's own cameras -> MuJoCo scene

Status (2026-11-23): step 0 done. The arm scans the table with its wrist camera (plus a static
top camera), and a MuJoCo scene with the table and the objects is built from the scan. Best scan
(`scene04`): 3/3 objects found, xy error 2-4 mm vs gripper-tip touches, objects snapped to known
primitives (3 cm cubes, 3x6 cm cylinder) with colours from the images.

## Hardware
- SO-101 follower clamped to the desk (USB serial `/dev/tty.usbmodem*`), motors calibrated in EEPROM.
- Wrist USB camera on the gripper (bottom-centre of its image is occluded by the jaws).
- Static USB camera on a post above the robot ("top").
- Cameras are matched by USB unique id (set in `configs/envs/so101_twin.local.yaml`; the committed
  yaml has placeholders), not by index.

## Frames and conventions
- World = robot base frame (model `so101.xml`, MuJoCo Menagerie). Table plane z = `twin.table_z`.
- `T_a_b` maps points from frame b to frame a. OpenCV camera frame (x right, y down, z forward).
- Wrist extrinsics: `T_gripper_camera` (eye-in-hand). Top extrinsics: `T_world_camera`.
- Joint mapping real deg -> model rad with per-joint sign/offset (`twin.joint_map`).
- Tool tip = model site `gripperframe` + `twin.tip_offset_m` (gripper body frame).

## Calibration (one-time per setup, then a 5 min check per session)
Order: intrinsics -> joint offsets -> wrist hand-eye -> top camera -> table -> verify.

| Step | Script | Result in the lab |
|---|---|---|
| Lens intrinsics | `so101_calib_intrinsics.py --camera wrist/top` | rms 0.24 / 0.35 px |
| Joint zero offsets | touches of board corners from different arm postures (`so101_object_touch.py --labels`), least-squares fit over FK | pan -5, lift -4.6, elbow -6.4, wrist_flex -2.4 deg |
| Wrist hand-eye | `so101_calib_extrinsics.py --camera wrist --samples 25` (still poses, vary wrist roll) | 5.5 mm / 1.5 deg residual |
| Top camera | `so101_session_check.py` re-solves it from the board lying on the table | top vs wrist 3 mm / 0.3 deg |
| Table height | `so101_table_touch.py` (touches logged with joints) and board plane | table_z 0.0091 m |
| Tool tip | board-corner touches vs camera-measured corners | (-25.6, -1.5, 1.5) mm |
| Verify | `so101_calib_verify.py` | all checks good |

Lab values: `configs/envs/so101_twin.local.example.yaml` (copy to `so101_twin.local.yaml`).
The lab calibration from 2026-11-27 (with the 2026-12-01 top-camera update) is in git under
`configs/calib/so101_lab/` and `configs/envs/so101_twin.local.example.yaml`; the full calibration
history and scans are not in git (see Data below).

Start of every session: `uv run python scripts/so101_setup.py`, board flat on the table, then
`uv run python scripts/so101_session_check.py`. Re-run it after any calibration change.

## Scan -> scene pipeline
1. Ground truth (optional, for evaluation): `so101_object_touch.py --name S --labels a,b,c`
   (touch the top centre of each object with the closed gripper; stores xyz + joints).
2. Scan: `so101_scan.py --name S` (hand-guided, torque off, 5 Hz, both cameras, live preview;
   `--still` saves one frame per stop). Writes `outputs/scans/S/frames.jsonl` (joints,
   `T_world_gripper`, image paths), `wrist/`, `top/`, `calib/` copy.
3. Reconstruct: `so101_reconstruct.py --name S [--view]`. Default method `hull`:
   foreground masks (objects vs light table, jaw mask) -> voxel space carving over all views with
   known camera poses -> connected components -> boxes/cylinders, colour from images, snapping to
   known primitives (`outputs/scans/objects_dimensions.yaml`). Writes
   `data/models/so101/scan_S_hull.xml` (robot + table + objects with freejoints + keyframe
   `scan_rest` with the real arm pose) and `outputs/scans/S/recon_hull.yaml` (vs touches).
4. `so101_fix_touches.py` recomputes stored touches with the current calibration.

Old method `--method depth` (monocular Depth Anything per frame) is kept for comparison; it gives
many false objects.

## Results
| Scan | Objects | xy err (cm) | Height vs ruler (cm, raw hull) |
|---|---|---|---|
| scene01 | 3/3 | 1.6, 0.6, 0.9 | -0.6, -0.4, -0.2 |
| scene01b | 3/3 | 2.0, 0.6, 1.1 | +0.2, -0.4, +0.6 |
| scene02 | 3/3 | 0.6, 0.3, 0.9 | -1.0, -0.2, -0.2 |
| scene03 | 3/3 | 0.7, 0.6, 0.5 | +0.2, +0.6, -1.2 |
| scene04 | 3/3 | 0.4, 0.3, 0.2 | -0.6, -0.6, -0.8 |
scene01/01b touches have no joints, so their tip correction is approximate. `chwytak01` is a
gripper open/close recording (no objects) for sim2real of the gripper.

## Scanning rules (learned)
- Remove the calibration board and clutter (laptop, bags) from both camera views.
- Objects 20-30 cm in front of the robot, at least 10 cm from the base, 5 cm apart.
- Move slowly around the objects from all 4 sides and at 2 heights.

## Grasp point (sim vs real)
`grasp_point_m` (twin config, gripper frame) is the jaw centre the scripted expert aims with.
Sim default `[0.009, 0, -0.088]`; real arm `[0.015, 0, -0.088]`, measured 2026-12-01 from
hand-taught grasps. Set in the local config (`configs/envs/so101_twin.local.yaml`); the sim keeps
the default, so sim datasets are unaffected. The missed-grasp note reports the error of this
point to the cube, not of the closed-jaw tip.

## Known issues
- Round vs box classification from the hull is weak; snapping to known primitives decides.
- Raw hull heights are 0.5-1 cm low (voxel tops); snapping fixes known objects.
- Physics parameters (friction, mass, gripper force) are defaults, not identified.
- Wrist hand-eye has the largest residual (5.5 mm).

## Data
Scans and the full calibration history (~830 MB) live outside git in `outputs/`. They are not
published with the repository; place them under `outputs/scans/` and `outputs/calib/` if you have
your own recordings.
