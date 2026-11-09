# 3D World Simulator - paper breakdown

Paper: "Hybrid Particle-Voxel Dynamics for Multimodal 3D World Simulation" (Wang et al., arXiv 2611.04492, Nov 2026, Columbia / Berkeley / NVIDIA, Yunzhu Li lab).
Code: github.com/jwang771/3d-world-simulator (training code only, state 2026-11-09).

## TL;DR
Action-conditioned world model that lives in 3D, not in pixels.
Point cloud -> compact 3D voxel latent -> predict next latent given robot action -> decode to particles (3D Gaussians) -> render RGB-D from any camera + tactile.
Why it matters: 2D video world models drift and are inconsistent across views; a 3D state gives multi-view consistency, novel/wrist views and tactile "for free".

## Pipeline
1. Input: per-frame point cloud `P_t` (n points x 7: xyz, rgb, tactile), cropped to a fixed workspace box.
   Built from RGB-D: stereo cams -> FoundationStereo depth -> back-project to world frame. Tactile points placed via forward kinematics.
2. Encoder (sparse voxel): voxelize (average points per voxel) -> strided sparse 3D convs -> latent grid `z_t` (ALOHA: 32x16x32 x 8 channels), unit-normalized per voxel.
3. Dynamics `F(z_{t-H:t}, a_t) -> z_{t+1}`: 3D U-Net, factorized spatial attention + causal temporal attention at coarse grid (8x4x8). History H=5. Action via MLP embedding (+ optional gripper heatmap channels).
4. Decoder (coarse-to-fine): transposed 3D convs predict occupancy at 3 resolutions -> occupied voxels seed MLP that outputs particles (2 refinement stages) -> each particle = 3D Gaussian (pos, color SH deg 1, scale, rotation, opacity) -> rasterize (gsplat).
5. Inference: open-loop autoregressive rollout, 50 Hz, 200+ steps. Fine-tuned head for wrist-cam views.

## Training
Stage A - autoencoder: `L = L_voxel (BCE occupancy per level) + L_particle (local Chamfer + rgb L1) + L_render (L1 + SSIM + LPIPS on RGB, L1 depth) + L_cons (two subsamples -> same latent)`.
  Recipe: 10 ep voxel AE -> 10 ep frozen AE, train particle/render heads -> joint.
Stage B - precompute latents with frozen encoder.
Stage C - dynamics: multi-step autoregressive loss `1/K sum gamma^(k-1) ||z_hat - z||^2`, gamma 0.95, curriculum K: 1 -> 10 (scheduled sampling), Gaussian noise on history latents (std up to 0.4) for stability.
Compute: ~16 h each (AE, dynamics) on one RTX 5090.

## Experiments (what they claim)
- Data: ALOHA bimanual + FlexiTac tactile, 6 tasks (part assembly, cloth folding, T pushing, box packing, rope threading, marker insertion), ~200 episodes / ~2 h per task. 3 static D455 + 2 wrist D405.
- Beats 2D video (Cosmos, Robot4DGen, IWS) and 3D particle (PGND, PointWorld, ParticleFormer) baselines on PSNR/LPIPS/depth/Chamfer/tactile over 200-step rollouts.
- Policy training: ACT, Diffusion Policy, pi0.5, Cosmos Policy trained on 100 simulated demos ~ match real-data policies.
- Policy evaluation: sim success rate correlates with real success rate.
- Scale: trained on Deform360 (198 objects, 215 h) -> zero-shot MPPI planning on unseen objects and unseen arm.

## Upstream code: what is reproducible
Repo state: single "Initial commit", 27 files, ~3.8k lines py. No LICENSE file (GitHub API: no license) -> default copyright, reuse terms unclear. README: "We will upload data, checkpoints, and inference code soon."
Paths relative to upstream repo root.
- Autoencoder: CONFIRMED with corrections.
  - spconv sparse encoder, 8-ch latent, unit-normalized per voxel in two groups (`latent_split=4`): `models/occupancy_vae.py`, `models/build.py` (`normalize_latent`).
  - Decoder is 2-level (grid -> 2x grid, channels (128, 64)), NOT 3: `models/build.py`, `models/occupancy_vae.py` (`grid_shapes`; output key `_2` is an alias of the finest level).
  - Particle head actually trained = `BigHeadRoundShim` (`shape="aniso"`, K=16 children per seed, max 100k seeds): anisotropic scale + quat + opacity + RGB. SH degree 1 is NOT used: `export_spec` has `sh1=False`, head outputs no `sh1`: `models/big_head.py`, `scripts/train_vae.py`. SH1 only exists in the unused `TwoRoundGaussianHead` (`sh_degree` 0/1, default 0): `models/seed_upsample_two_round.py`.
  - Three classes of seeds (cloth/object, robot, table) from occupancy + robot + object logits: `models/class_seeds.py`.
- Losses: CONFIRMED with corrections (`scripts/train_vae.py` `step`, weights there).
  - Occupancy BCE per level + RGB-grid loss; extra object BCE x9, gripper BCE x19; robot BCE x10; object-mask BCE x10: `models/losses.py`.
  - Chamfer uses `two_round_chamfer_loss` but `round2_weight=0.0` and the head returns the same output for both rounds -> effectively single round. Weight 1.0 for first 20 epochs, then 0.3.
  - Render loss x4 = L1 + 0.5 SSIM + 1.0 LPIPS(vgg), plus gripper-crop LPIPS: `models/gsplat_render_loss.py` (gsplat, antialiased).
  - Depth loss x2 (gsplat "ED") and free-space carving x2 (Gaussians in front of measured depth, margin 3 cm, depth <= 3 m): `datasets/frames.py`, `models/gsplat_render_loss.py`.
  - Subsample consistency x100 (50% random subsample must give the same latent): `scripts/train_vae.py`.
- Phases: CONFIRMED. `--phase-a 10`, `--phase-b 10`, `--n-epochs 500`, 500 iters/epoch, batch size 1 (one full frame), lr 2e-4 cosine to 1e-5, AdamW: `scripts/train_vae.py`.
  - Epochs < phase-a: VAE only (no seeds/render). Phase-b: encoder + decoder frozen (eval), head + bg bank train. After: joint.
  - Wrist cams held out of render loss until `--wrist-start 70`.
- Background: CONFIRMED. `BackgroundGaussians` (isotropic, RGB only, no SH), init 700k near + 300k far from up to 16 episodes (`--bg-init-eps`), lr 2e-3, in the same optimizer: `models/background_bank.py`, `scripts/train_vae.py`. Init needs episode attr `depth_semantics == "full_scene_lrc"` (full-scene depth, not cropped).
- Tactile: CONFIRMED, optional via `tactile` flag per task (`tasks.py`; false for pusht, box). `TactileParticleHead` (K=16) + tactile occ/signal decoder channels; tactile taxels fed to encoder as extra points with fire-colormap RGB: `models/tactile.py`, `models/build.py` (`add_tactile`). Name "FlexiTac" appears nowhere in code (link to paper unverified).
  - Pad layout: 4 pads x 12 x 32 taxels = 384 each, `tactile_targets/*.npz` `xyz` (T,4,384,3), `sig` (T,4,384): `docs/data_format.md`, `models/tactile.py`. Missing file = tactile skipped.
- Latent export: CONFIRMED. `scripts/export_latents.py` stores per frame: dominant "empty" vector `z_bg` + only cells differing by > 1e-3 (`z_mask`, `z_off`, `z_vals`), fp16; plus `obj_occ`, `tac_occ` (gzip), `action`, `K`, `E`.
- Dynamics: CONFIRMED with corrections. `models/dynamics_coarse3d.py`, `scripts/train_dynamics.py`.
  - gamma 0.95, history noise ~ U(0, 0.4) per history frame (inference 0.1), object cells weight x20 (`--object-alpha 20`; tactile alpha default 1), AdamW lr 8e-5, batch 4, 500 iters/epoch, bf16 autocast, `torch.compile`, grad clip 10.
  - K schedule: `--ar-schedule 1..10` each held for 50 epochs (500 epochs total). Loop runs `1 + K` predicted steps, so actual rollout depth is 2..11 (the "1 to 11" claim matches the actual depth; the schedule value is 1..10).
  - Action dim read from data (`train_ds.action_dim`), actions z-normalized (std < 0.02 -> 1). Nothing ALOHA-specific in model code; `14` is only a default in `CoarseDynamics3D` and the docs.
  - Conditions on current + history actions only; no heatmap channels anywhere (paper's "optional action heatmaps" not in code).
- Not found in code: FoundationStereo, URDF, FK, hand-eye calibration, rollout / inference, planning, policy training, eval, baselines, metrics. `class_masks`, `select_class_seeds`, `bank.gaussians()` are training-time helpers only (used inside the loss).
- Env: `environment.yml`: Python 3.10, cuda-toolkit 12.8, torch 2.11.0 (cu128), gsplat 1.5.3, spconv-cu126 2.3.8, lpips 0.1.4, numpy 2.2.6, h5py, opencv, einops, scipy. `env/build_spconv.sh` builds spconv + cumm from source (cumm v0.7.11, spconv v2.3.8), arch list default 12.0 (Blackwell, e.g. RTX 5090). `device = "cuda"` hardcoded -> no Mac/MPS.
- Data format: per-episode HDF5 + side files, see `docs/data_format.md`. Per-frame `action/cartesian_action` (T,14) = per arm pos3 + rot3 + gripper1 (rotation parametrization not stated, unverified).
- NOT released (README + absence in tree): data, checkpoints, inference/rollout code, multi-arm and background variants as separate configs, Deform360 general model, MPPI planning, policy training/eval (ACT, DP, pi0.5, Cosmos), baselines, metrics. `tasks.py` has 6 tasks (cloth, rope, plug, marker, pusht, box), all ALOHA bimanual.

## Paper vs code differences (code = source of truth)
| Item | Paper | Code |
|---|---|---|
| Dynamics net | 3D U-Net, spatial + causal temporal attention, 4 block pairs, widths 128/256/512, 8 heads | `CoarseDynamics3D`: history frames concatenated on channels, 3 conv levels, temporal-only causal attention, 2 blocks, 4 heads, width 56 (token dim 224), FiLM on action/noise/time |
| History H | 5 | 8 (`--n-history`, `train_dynamics.py`) |
| K schedule | 1 -> 10 | schedule 1..10 over 500 epochs, real depth 2..11 |
| Latent grid | 32x16x32 | per task in `tasks.py`: cloth 64x32x64, rope 64x32x32, plug/marker 64x16x64, pusht 64x64x16, box 64x64x32 (x,y,z). Dynamics tokens at 1/8 of that |
| Encoder widths | (8,16,32,64) | (16,32,64), 3 downsamples (`models/build.py`) |
| Decoder | (256,128,64), 3 levels | (128,64), 2 levels |
| Point budget | 300k | 673k (`N_POINTS` in `train_vae.py`) |
| Gaussian color | SH degree 1 | RGB only in trained head (SH1 code path unused) |
| Models | - | one model per task, own workspace box + grid in `tasks.py` |
| Chamfer | 2 rounds | 2-round function, round-2 weight 0, same output both rounds |
| Action heatmaps | optional | absent |

## Practical for SO-101
- Action dims (one arm): `action/cartesian_action` per arm = pos3 + rot3 + gripper1 = 7. Dynamics reads dim from data, so 7 works without model edits (`datasets/latent_seq.py`, `scripts/train_dynamics.py`). Rotation convention unspecified (unverified). Actions must be end-effector poses, so SO-101 joint targets need FK to Cartesian first (FK not in repo).
- Depth: point-cloud lifting takes any metric depth `img/camera_C/depth` (float16 m) + `valid_mask` + `K_ir` + `E_cam2world` + color aligned to depth (`rgb_in_ir`): `datasets/aloha_packed.py`. Nothing requires FoundationStereo, so ToF / structured light works for lifting. BUT depth loss + free-space carving read stereo DISPARITY + baseline (`fs_disp/disp_*.hdf5`, `meta/camera_C/baseline`), opened unconditionally once seeds are active: `datasets/frames.py`. Without stereo: fake disparity (d = fx * baseline / z) or patch the loader. Optional `disp_right` for left-right check.
- Also needed every frame (opened unconditionally): `render/camera_C/{jpg,K,viewmat}` (RGB views for render loss), `gripper_supervision/masks_halo6_surface/episode_E.h5` (gripper mask per cam), `robot_label_cache/episode_E.h5` (robot + gripper voxel labels per decoder level, bounds must match task): `datasets/frames.py`, `models/cached_robot_labels.py`. Generator code not released. Needs robot geometry (URDF + FK + joint states) most likely; method unverified.
- Masks: object mask from `img/camera_C/obj_mask` (flag `has_obj_mask`) or `sam3_masks/episode_E_camera_C.h5` (`mask_union`, optional file, overrides when present): `datasets/frames.py`. Drives object weighting (BCE x9, dynamics `obj_occ` x20). Model behind "sam3" unverified (directory name only).
- Calibration: no calibration code. Needs per-frame `K_ir` and `E_cam2world` for every cam (static: constant; wrist: per-frame, optional override `ep_<id>_tfref.npz`): `datasets/aloha_packed.py`. Hand-eye (wrist) and static-cam-to-base calibration are on us; world frame = robot base, metres. Episode attr `bbox` and `tasks.py` ranges must match.
- Cameras: count generic (`cam_ids`). `wrist_cams` [3,4] / [3] / [] in `tasks.py` implies cams 0-2 static + up to 2 wrist (inference). Wrist cams optional.
- Episodes / control rate: not stated in code (paper: ~200 eps, 50 Hz; unverified in code). `--bg-init-eps 16` implies >= 16 episodes for bank init.
- Min GPU: no VRAM numbers in repo (unverified). Per step: 1 frame up to 673k points, up to 100k seeds x 16 Gaussians, ~1M background Gaussians, VGG LPIPS. Build target sm_120 (RTX 5090, 32 GB). Smaller grid / fewer points likely needed for <= 24 GB (our guess, unverified).
- Tactile: set `tactile=False` in own `tasks.py` entry (like pusht/box); entry also needs datasets, grid, x/y/z ranges, wrist_cams.

## Implications for us (repro + SO-101)
- Compute: need CUDA GPU (cluster, e.g. WCSS, or cloud). Paper ~16 h per stage on one RTX 5090; code defaults 500 epochs x 500 iters for both VAE and dynamics.
- Data is the bottleneck: no public data yet -> wait for release, use Deform360 (not released as config), or record our own and convert to the HDF5 format above.
- SO-101 gap: single arm (action 7 dims, works as is), no tactile (`tactile=False`), cheaper cameras. Needs calibrated RGB-D (K + E_cam2world per frame), workspace box, and the unreleased per-frame robot labels + gripper masks (URDF/FK-based, likely) - biggest hidden cost. Depth loss needs disparity, so stereo cams (or faked disparity) fit best.
- Minimal viable reproduction: one simple task (pusht style, grid 64x64x16 as template), no tactile, 1-2 static RGB-D cams, SO-101 teleop data. We must write our own robot-label / gripper-mask generation and rollout code (none released).
- Released code alone cannot reproduce paper results: no data, no checkpoints, no inference.

## Concepts to learn (in order)
1. Point clouds from RGB-D: intrinsics, extrinsics, back-projection, camera calibration.
2. Voxelization + sparse 3D convolutions (spconv / MinkowskiEngine).
3. 3D Gaussian Splatting: what a Gaussian particle is, differentiable rasterization (gsplat).
4. Losses: Chamfer distance, SSIM, LPIPS, occupancy BCE.
5. Latent world models: autoencoder + latent dynamics, autoregressive rollout, exposure bias, scheduled sampling, history noise.
6. Spatio-temporal attention (factorized), 3D U-Net.
7. Downstream: imitation policies (ACT, Diffusion Policy, pi0.5), MPPI planning.

## Open questions
- Which task first, and with which data (ours vs Deform360 vs waiting for release)?
- Which GPU resource (WCSS cluster vs cloud)? Real VRAM need unknown, no numbers in repo.
- SO-101 camera setup: stereo (disparity needed by depth loss) vs ToF; how many, where?
- How to generate `robot_label_cache` + `gripper_supervision` masks for SO-101 (URDF + FK + render)? Reimplement or wait for upstream?
- Rotation parametrization of `cartesian_action` (euler / rotvec / other)?
- No license in repo: can we reuse/modify code? Ask authors?
