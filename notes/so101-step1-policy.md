# SO-101 step 1: pick the cube, place it on the X, never touch the cylinder (state-based policy)

Status: the simulation results below were measured in MuJoCo at 25 Hz. The real arm and real cameras were
exercised on 2026-11-27 and 2026-12-01 (top-camera perception, scripted expert, wrist-camera refine, safety
runner; see `notes/guide.md` for the real-run numbers). The learned policy grasps but does not yet release on
the real arm, and the 5 layouts x 10 trials protocol on hardware has not been run yet. The policy is a
state-based behaviour-cloning policy (object poses in, joint targets out); the camera step that produces the
object poses is separate (see "Perception").

## Lab checklist (30 minutes, read this first)

Everything is in `scripts/`. Close the MuJoCo app first (it owns the serial port). The arm must be in the
rest pose (folded, same as the sim `HOME_CTRL`, real degrees about pan 5, lift -95, elbow 68, wrist flex 71,
roll -93) before every run. Policy to use: `outputs/policies/best/policy.pt` (not in git; see "Results"
and `notes/guide.md` for how to regenerate or keep it locally).

1. (5 min) `uv run python scripts/so101_setup.py` then `uv run python scripts/so101_session_check.py`.
   Fix anything that is not PASS (table height, top camera extrinsics). Do not continue with a bad check.
2. (3 min) Perception dry run, arm does not move (no torque, no goals):
   `uv run python scripts/so101_run_policy.py --real --dry-run --policy outputs/policies/best/policy.pt`
   Place the cube, the cylinder (optional) and the taped X in the left half of the table as seen from the top
   camera (y >= 0.05 m, see "Where the camera can see"). The overlay window must show the right footprints
   and `cube`, `cylinder`, `x` labels. If the xy numbers printed are off by more than 1 cm check them against
   a ruler (base frame: x forward from the base, y to the left). If the overlay is wrong go to step 7 (touch
   fallback).
3. (5 min) First slow policy run, you confirm every run, hand near the arm:
   `uv run python scripts/so101_run_policy.py --real --confirm --speed-limit-deg-s 60 --policy outputs/policies/best/policy.pt`
   (60 deg/s is the lowest speed the policy was validated at, the default; below 45 the success collapses in
   simulation.) Type `yes` at the safety prompt. The robot waits for a static scene (2 s), shows the detections, you press
   Enter to run. Enter or Esc stops. Watch the first grasp. Only continue if the arm moves smoothly and the
   gripper closes around the cube.
4. (15 min) Evaluation protocol, 5 layouts x 10 trials, results are logged automatically:
   `uv run python scripts/so101_run_policy.py --real --protocol --policy outputs/policies/best/policy.pt`
   The script prints where to place the objects for each layout (`configs/envs/so101_eval_layouts.yaml`),
   waits for Enter, then runs 10 trials per layout. After every trial it judges the result from the camera
   (cube within 1.5 cm of the X, cylinder moved less than 1 cm) and asks you for one key: Enter accepts,
   `s` success, `c` cylinder hit, `m` missed X, `d` drop, `t` timeout, `n` no pick, `u` unsafe stop, `o` other,
   `q` quit. Results go to `outputs/sim2real/<date>.jsonl`. Summary:
   `uv run python scripts/so101_sim2real_summary.py`.
5. If time is short run the layouts in this order: L1, L3, L4, L2, L5 (blocked, clear, no cylinder first).
6. After the session keep a copy of `outputs/sim2real/` and note the gripper behaviour in
   `notes/so101-step1-policy.md` ("Known risks").
7. Fallback when perception fails: measure by touching, then run from the yaml:
   `uv run python scripts/so101_touch_layout.py` (torque off, move the arm by hand: touch the cube top centre,
   one side edge of the cube top, the cylinder top centre, the X centre), then
   `uv run python scripts/so101_run_policy.py --real --objects outputs/layouts/<file>.yaml --confirm --policy outputs/policies/best/policy.pt`

Stop at any time with Enter, Esc (overlay window) or Ctrl-C: the arm holds its position and you are asked
whether to disable torque (default: no, support the arm before answering y).

## Task

- Objects: 3 cm cube (random yaw, random colour), upright cylinder d 3 cm x h 6 cm (obstacle, random colour),
  black tape X flat on the table (visual only). Robot base frame, x forward, y left, metres.
- The X is not fixed: it is sampled over the reachable table area (radius 0.17-0.28 m from the base, pan within
  +-55 deg). Cube and X are at least 0.10 m apart and at most 0.36 m.
- The cylinder: on the collision course between cube and X (about 50% of episodes, lateral offset up to 5 cm),
  off the path (about 22%, lateral offset 6.5-15 cm), absent (about 18%) and the cube absent (about 10%, then
  the right behaviour is to keep still; the cylinder is present in half of those). Cylinder is at least 0.10 m
  from the cube and from the X (the camera mount of the gripper reaches about 8 cm sideways at cylinder-top
  height, closer placements collide in simulation).
- Success: the cube ends within 1.5 cm of the X centre, flat, released, the cylinder is never touched by the
  arm or the cube (any contact is a failure, also displacement above 5 mm or tilt above 5 deg), the cube is not
  dropped, no cube means the arm moves less than 2 deg. Time to completion (cube stable on the X) is logged.
- Policy input: 6 joint angles (real degrees, via the twin joint map), presence flags, cube xy and yaw (as
  sin/cos of 4 yaw, the cube is 90 deg symmetric), cylinder xy, X xy. Object poses are the poses at the start
  of the episode (static), because in the lab the objects come from the perception step, not from live tracking.
  Output: a chunk of 16 target joint positions (real degrees, incl. gripper) at 25 Hz.

## Simulation, expert, data

- Physics from `notes/so101-physics.md` with domain randomization per episode (`configs/envs/so101_physics.yaml`).
  Control rate 25 Hz (20 physics steps of 2 ms). `src/robotics/envs/so101/task_env.py` (env, metrics, outcome).
- Layout sampling: `src/robotics/envs/so101/task_gen.py`, scrambled Sobol sequence over cube polar position, X polar
  position, cylinder position along/around the path and cube yaw (space-filling instead of i.i.d.), rejection on
  the constraints above. Category is decided by geometry: blocked if the cylinder is closer than 6 cm to the
  segment cube-X.
- Expert: `src/robotics/envs/so101/expert.py`, closed-loop state machine on the measured state
  (reach, descend, grasp, lift, carry, place, release, retreat, home) with damped least squares IK. The path
  decision is geometric: blocked -> lift to 10.8 cm and carry over the cylinder, clear -> lift 2 cm and carry
  directly. The gripper is rotated to the cube yaw (half turn chosen to keep the wrist roll central), the
  grasp point is 22 mm above the table, the gripper closes until the jaw speed has been zero for 0.64 s.
  Phase is re-derived from the state (cube lost -> regrasp, cube on the X -> release/retreat) so the expert can
  label states visited by another controller (DAgger).
- Data: `scripts/so101_gen_data.py` (8 processes), executed actions get correlated joint noise during the free
  motion phases (about 0.8 deg) while the label is the clean expert action. Only successful episodes are kept.
- Dataset v1 (`outputs/datasets/expert_v1.npz`, gitignored): 10016 episodes simulated, 9453 kept (expert success
  94.4%), 2.25 M steps (25 Hz), 238 steps per episode. Expert success by category: no cube 100%, blocked 93.5%,
  off path 93.0%, no cylinder 95.3%; failures: drop 451, cylinder hit 95, timeout 8, other 9.
  Expert mean completion time: blocked 8.0 s, off path 5.6 s, no cylinder 5.6 s. Mean max cube lift: blocked
  8.3 cm, clear 2.4 cm. X radius bins near/mid/far (<0.20 / 0.20-0.24 / >=0.24 m): 2394 / 3263 / 3796 episodes.
- Dataset "left" (`outputs/datasets/expert_left.npz`): same generator restricted to objects with y >= 0.05 m (the
  part of the table the top camera sees). Blocked layouts exist there only at the extreme corners (cube-X span at
  least 0.2 m), so they are sampled directly in those corners. 6016 simulated, 5269 kept (87.6%; blocked 80.8%,
  off path 91.0%, no cylinder 94.2%, no cube 100%), 1.27 M steps.
- Dataset "v4" (`outputs/datasets/expert_v4.npz`): 9024 simulated, 8040 kept (89.1%), 2.02 M steps. 40% of the jobs
  use the left region. Every episode runs with a random execution speed limit (none, 120, 90, 60 or 45 deg/s, the
  command is clipped to a per-step distance from the measured joints exactly like the real safety layer, the
  label stays the unclipped expert action) and half of them start from a perturbed arm pose (+-0.06 rad). This
  is domain randomization of the control dynamics.

## Policy

- `src/robotics/envs/so101/bc_policy.py`: MLP (4 hidden layers of 1024, LayerNorm, GELU, 13 M parameters), input
  normalisation, output = chunk of 16 x 6 target joint deltas relative to the measured joints (real degrees,
  gripper included), normalised per chunk step. Smooth L1 loss, AdamW, cosine schedule, validation split by episode,
  EMA of the weights, episode sampling balanced over (category, X radius bin, X side), MPS. Inference replans every
  4 steps and executes the rest of the chunk open loop. Observation noise on the joints (0.02 normalised).
- Final policy `outputs/policies/best/policy.pt` (copy of `outputs/policies/v7/policy.pt`): initialised from the
  first policy (v1: 80 epochs budget, early stopped at epoch 36 on 9453 expert episodes, val plateau 0.026), then
  trained 20 epochs (lr 3e-4, EMA 0.999, balanced sampling, weight decay 0.01) on v1 + left + v4 + the first
  DAgger batch (734 k steps of rollouts under speed limits, old labels; 6.3 M samples in total, 2 min per epoch). The checkpoint is the best validation EMA state; it was
  picked against the other candidates by closed-loop success on a selection set (seed 31337), see below.
- What was tried and what happened (all numbers closed loop in simulation, random layouts, no speed limit unless
  stated):
  - v1, expert data only: 92% on 200 random layouts, 100% on the old fixed layouts, 41% / 80% / 90% when the
    command speed is limited to 30 / 60 / 90 deg/s (the gripper is limited too, slow closing breaks the grasp).
  - Noise on the object pose inputs (5 mm, 5 deg): costs precision, especially with a speed limit (35% at 60 deg/s
    instead of 80%). Perception errors in simulation are smaller (0.4 cm cube, 0.2 cm X, 3 deg yaw), so the final
    policy is trained without input noise.
  - Extra data in the camera-visible left half, balanced sampling and the slow-mix data brought the new fixed lab
    layouts from 60% to 76% and the speed-limited random score from 41% (v3) back to 84%.
  - DAgger (expert relabelling of states visited by the policy, `scripts/so101_dagger.py`, 1600 rollouts per round):
    the first attempts degraded the policy because the expert labels depended on the execution speed (the
    joint-space reach integrated an internal command, labels saturated when the arm lagged) and stuck states
    dominated the data. After making the reach label a function of the measured state only and cutting stuck tails,
    round 1 gave 92% on the 150 random layouts of its own selection set (vs 84-88%), but round 2 lost it again
    (random 89%, 5x10 layouts 46%), and on the independent selection set (seed 31337) neither round beat the
    plain BC policy (random 88% for all, fixed layouts 62% / 48% vs 76%). So the final policy has no more than
    this one DAgger round of data in it; DAgger as implemented here did not give a reliable gain.
  - Mirror augmentation was not used: mirrored layouts (y -> -y) are already sampled by the expert directly, which
    is exact, while the gripper is not mirror symmetric.

## Results (simulation)

Final policy: `outputs/policies/best/policy.pt`. Test set = 300 random layouts (seed 424242, drawn from the training
distribution but never used for training or selection) + the 5 lab layouts x 10 trials (new pose noise 5 mm / 0.3 rad
yaw and new physics randomization per trial). Each trial is a closed-loop episode of at most 30 s. Raw numbers:
`outputs/eval/test_v7_s0.json` (no speed limit), `outputs/eval/test_v7_s60.json` (command speed limited to 60 deg/s).

| | no limit | 60 deg/s |
|---|---|---|
| random 300, all | 88.3% | 84.0% |
| no cube (must stay still, max joint motion 1.0 deg, limit 2) | 100% (31) | 100% |
| cylinder blocking (blocked) | 88.3% (154) | 83.1% |
| cylinder off the path | 86.6% (67) | 77.6% |
| no cylinder | 83.3% (48) | 85.4% |
| X radius near / mid / far (< 0.20 / 0.20-0.24 / >= 0.24 m) | 80% / 88% / 90% | 77% / 80% / 87% |
| 5 lab layouts x 10, all | 76% | 80% |

5 lab layouts (success of 10): L1 blocked far cube 9 / 10, L2 blocked far X 10 / 10 (9 at 60 deg/s), L3 clear near 1 / 10
(3), L4 no cylinder 9 / 10 (10), L5 decoy 9 / 10 (8). Failures on the random set (no limit): timeout 11, missed X
(cube more than 1.5 cm from the X) 9, no pick 6, cylinder hit 3, drop 3, not released 2, cube tilted 1.

Evidence that the policy decides by geometry and not by habit (random test set, successful episodes only):

| category | mean max cube lift | mean time to completion (cube stable on the X) |
|---|---|---|
| blocked (cylinder on the path) | 7.7 cm | 7.4 s |
| off path | 2.2 cm | 5.4 s |
| no cylinder | 2.1 cm | 4.9 s |
| (expert reference: blocked / clear) | 8.3 / 2.4 cm | 8.0 / 5.6 s |

Success per cell on the random test set (X radius bin / X side / cylinder category, n in brackets, no limit):
far/left blocked 94% (34), far/left off path 100% (13), far/left none 100% (8), far/right blocked 90% (29), far/right
off path 75% (16), far/right none 82% (11), mid/left blocked 91% (32), mid/left off path 80% (10), mid/left none 40%
(5), mid/right blocked 94% (32), mid/right off path 100% (5), mid/right none 90% (10), near/left blocked 82% (17),
near/left off path 88% (8), near/left none 83% (6), near/right blocked 50% (10), near/right off path 87% (15),
near/right none 88% (8). Weak cells: the X close to the base (near/right blocked, 10 episodes) and the lab layout
L3 (X at 0.18 m from the base): the typical failure is that the policy carries the cube to the X, then keeps holding
it above the table instead of opening the gripper (an imitation ambiguity: object poses are static, so the state
after placing looks like the state before releasing). The expert itself succeeds in 100% of the 5x10 trials, so this
is a policy limit, not a layout limit.

Expert reference on the same lab layouts: 50 / 50 successes (random physics).

Camera to policy in simulation (`scripts/so101_eval_e2e.py`: the scene is rendered with MuJoCo from the calibrated
top camera, perception estimates the layout, the policy gets the estimated layout, success is judged on the true
scene; only layouts where all objects are visible to the top camera; 100 random + 5x10 fixed, seed 424242, no speed
limit):

| | camera -> perception -> policy | ground-truth poses -> policy |
|---|---|---|
| random (visible only), all | 79% | 85% |
| 5 lab layouts x 10 | 62% | 80% |
| L1 / L2 / L3 / L4 / L5 | 10 / 6 / 0 / 8 / 7 of 10 | 9 / 9 / 4 / 10 / 8 of 10 |

Perception error in those runs (median / p95): cube xy 0.35 / 1.0 cm, cylinder xy 0.3 / 1.2 cm, X xy 0.4 / 0.6 cm,
cube yaw 2.7 / 9.4 deg, presence accuracy 95% (cube, cylinder), 100% (X). Failures with a perception error: 9 of 100
random trials, 2 of 50 fixed trials. The rest of the gap to the ground-truth column is the policy's sensitivity to
small pose errors (it was trained without input noise, see "Policy"): with the 3-4 mm and 3 deg errors the success of
the five lab layouts drops by 18 points. In the lab the watch loop takes the median over about 2 s of frames, which
removes part of this noise.

Speed limit sensitivity (first policy, 100 random layouts): no limit 92%, 90 deg/s 90%, 60 deg/s 80%, 30 deg/s 41%.
Final policy: 88% / 84% at 60 deg/s. Do not run the real arm below 45-60 deg/s.

Videos (frames from the MuJoCo viewer, 3 successes and 3 failures): `outputs/eval/videos/best_videos/`.
The full training/selection history and logs are in `outputs/policies/`, `outputs/dagger/`, `outputs/eval/`.

## Perception (camera to layout)

Code: `src/robotics/envs/so101/perception.py`, CLI `scripts/so101_perceive.py` (one image or the live top camera,
writes overlay and objects yaml), validation `scripts/so101_validate_perception.py` (`--sim N`, `--fixed`, `--real`).

- Input: the calibrated top camera (intrinsics + extrinsics in `outputs/calib/`), undistorted, with the arm at the
  rest pose. The arm is masked out by projecting the twin meshes at the measured joints.
- Cube and cylinder: coloured foreground (Lab chroma against the table), blobs, silhouette fitting of a 3 cm cube
  and a d3 x h6 cylinder (IoU between the blob and the projected model, 3 DoF for the cube, 2 for the cylinder);
  joint assignment of two blobs, height/width ratio check to separate a cube from a cylinder. Cube yaw (mod 90 deg)
  comes from the fit. X: dark, unsaturated, thin cross template on the table plane.
- Where the camera can see: the top camera is oblique and low, the folded arm shadows a band of the table
  (y between about -0.17 and 0.04 m, whole table x 0.12-0.35 m). With the arm at rest 57% of the workspace volume is
  visible (checked with ray casting, `perception.layout_visible`). Objects must be in the left half (y >= 0.05 m).
  Blocked layouts (cylinder between cube and X, all three visible) only fit at the extremes of that area, which is
  where the two blocked evaluation layouts are. Everything else needs `so101_touch_layout.py`.
- Synthetic validation (MuJoCo render with the calibrated K and camera pose, random object colours and lighting,
  noise, only layouts where all objects are visible): presence accuracy 95% cube, 95% cylinder, 100% X; xy error median /
  p95: cube 0.35 / 1.0 cm, cylinder 0.3 / 1.2 cm (after a bias calibration of the cylinder blob height on these
  renders, 0.8 cm before), X 0.4 / 0.6 cm; cube yaw (mod 90 deg) 2.7 / 9.4 deg; cube-cylinder swaps 0 in the last
  runs. The five lab layouts are detected correctly in every noisy render (10 renders each). `scripts/so101_validate_perception.py
  --sim 100 --fixed`. The synthetic images have no lens distortion and are cleaner than the real ones. The projection of the real touch points
  (outputs/scans/*/objects.yaml) into the real top images with the same calibration lands on the objects, so the
  camera model and frames are right.
- Real images (2026-12-01): the top camera detections were compared with hand touches on 5 real scenes
  (arm at rest, cube and X; recorded in `outputs/cam_vs_touch/d1`): cube xy mean error 0.50 cm, X xy mean
  error 0.36 cm. Earlier scan frames (arm moving, hands in view, several cubes) were harder: a standing green
  cube was found with about 1 cm error and a red cube was labelled as a cylinder with 2.7 cm error. On the
  real arm the dry run with the overlay is still the recommended first check, and the wrist camera refines
  the cube pose before the grasp.

## Sim2real

Code (all of it runs without hardware in the tests, hardware is only touched through `So101Arm` and `CameraStream`):

- `scripts/so101_run_policy.py --sim`: one episode in the task scene (`--eval-layout L1_blocked_far_cube`,
  `--seed N`, `--viewer` needs `mjpython` on macOS).
- `scripts/so101_run_policy.py --real` (explicit flag, `yes` confirmation unless `--dry-run`): WATCH LOOP. It reads the top
  camera at 10 Hz with the arm at rest, runs the perception, waits until the scene has been static for 2 s with a
  cube and an X present (cylinder optional), shows the live overlay window (Esc stops), then runs the policy to
  completion and keeps watching. No cube or no X: nothing happens. A finished scene is latched, a new run needs the
  scene to change (cube or X moved by more than 2 cm, or objects added/removed). `--confirm` shows the detections and
  waits for Enter before every run (recommended for the first runs). Every run saves the overlay, the detected
  objects yaml and the arm log under `outputs/runs/<time>/run_<n>/`.
- Safety in every real run: every command goes through `safe_command` (calibrated range clamp with margin, per-step speed
  limit relative to the measured joints, `twin.is_pose_safe` model range and table clearance); on a violation the arm
  holds its position and the run stops; the arm must start within `--home-tol-deg` (15) of the rest pose; Enter, Esc or Ctrl-C
  stop the run, hold the position and ask whether to disable torque (default: no); the episode ends when the arm has
  come back to within 6 deg of the rest pose for 1.5 s or after `--max-seconds` (40).
- Real expert refinements (2026-12-01): before grasping, the expert hovers above the cube and re-measures its xy and
  yaw with the wrist camera (up to 2 rounds), aims the real-arm grasp point (`grasp_point_m`), backs off straight up
  after a failed try, and turns aside when the arm hides the cube from the top camera (`--no-wrist-refine`,
  `--no-clear-view` disable these).
- `--objects file.yaml` (no camera): single run with typed or touched positions (`cube: {xy, yaw_deg}`, `cylinder: {xy}`,
  `x: {xy}`; base frame, metres, x forward, y left).
- `--protocol`: the 5 x 10 lab protocol with the result logger (`outputs/sim2real/<date>.jsonl`, summary
  `scripts/so101_sim2real_summary.py`). The judgement after every trial uses the camera (cube within 1.5 cm of the
  X target, cylinder shift below 1 cm), the operator confirms with Enter or overrides with one key.
- `scripts/so101_touch_layout.py`: fallback by touching (needs the arm hand-guided with torque off, same flow as
  `so101_object_touch.py`).
- `scripts/so101_perceive.py --image file.png` (offline) or `--camera` (live, read only): detections, overlay image, yaml.
- Evaluation and training tools: `scripts/so101_gen_data.py`, `so101_train_policy.py`, `so101_dagger.py`,
  `so101_eval_policy.py`, `so101_eval_e2e.py`, `so101_select_policy.py`, `so101_trim_dagger.py`.

Where the camera can see: place all objects on the left half of the table as seen from the base (y >= 0.05 m, x between
about 0.15 and 0.30 m, at most 0.28 m from the base). The two blocked evaluation layouts sit at the corners of that
area. For anything else use the touch fallback or the yaml (`--objects`).

Conventions checked in the lab sessions of 2026-11-27 and 2026-12-01: joint zero offsets and signs from
`twin.joint_map` (the policy works in real degrees, the model radians are only used inside the twin), gripper mapping
(real -65..65 deg to model -10..100 deg), table plane `twin.table_z` and camera extrinsics (`so101_session_check.py`).

## Known risks

- Real-image perception is limited to the 2026-12-01 check on 5 scenes (see above); the full 5x10 real
  evaluation is still pending. Fallback: touch layout.
- Speed: the policy was trained with unlimited joint speed in simulation. Limiting the commanded speed in the lab
  lowers the success in simulation: 92% (no limit), 90% at 90 deg/s, 80% at 60 deg/s, 41% at 30 deg/s for the
  first policy (see "Results" for the final policy). Use `--speed-limit-deg-s 60` or higher; the gripper is limited
  by the same value, which is the most damaging part (slow closing breaks the grasp timing).
- Gripper: the model gripper range is mapped to the real gripper with the twin joint map (scale 0.846, offset 45 deg)
  and was checked on the real arm in the 2026-11-27 and 2026-12-01 sessions; the measured jaw shift (`jaw_shift`) and
  real grasp point (`grasp_point_m`) are in the config and in `notes/so101-physics.md`. The expert grasps 22 mm above
  the table (jaw tip close to the table, 1 mm clearance in the model).
- Contact physics (friction, gripper force, cube mass) are assumed values, see `notes/so101-physics.md`.
- Object poses are static: the policy does not see the cube move in the gripper or fall. A dropped cube is not
  recovered (the sim expert can regrasp, the policy cannot see the cube).
- The camera mount of the gripper reaches 8 cm sideways at the height of the cylinder top; a cylinder closer than
  10 cm to the cube or the X is outside the trained distribution.
- The policy was trained on a table plane at `twin.table_z` 0.0091 m and a rest pose equal to the sim home; a
  different table height or start pose changes the grasp height.
- After finishing the arm returns to the rest pose; the watch loop ends the run when the arm has been back within
  6 deg for 1.5 s. If the arm never returns the run ends after `--max-seconds`.
- Real servos have backlash and slower dynamics than the sim actuators; some real-arm parameters were tuned
  (jaw shift, grasp point), but real-data control dynamics are not modelled in the policy training.
