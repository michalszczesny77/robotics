import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 16
N_FEATURES = 16


def build_features(joints, scene):
    joints = np.asarray(joints, dtype=np.float32)
    scene = np.asarray(scene, dtype=np.float32)
    cube_present = scene[..., 0:1]
    cube_yaw = scene[..., 3:4]
    sin4 = cube_present * np.sin(4.0 * cube_yaw)
    cos4 = cube_present * np.cos(4.0 * cube_yaw)
    return np.concatenate(
        [
            joints,
            cube_present,
            scene[..., 1:3],
            sin4,
            cos4,
            scene[..., 4:5],
            scene[..., 5:7],
            scene[..., 7:9],
        ],
        axis=-1,
    ).astype(np.float32)


def make_chunks(joints, actions, ep_start, chunk=CHUNK):
    joints = np.asarray(joints, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    ep_start = np.asarray(ep_start, dtype=np.int64)
    n = joints.shape[0]
    step = np.arange(n, dtype=np.int64)
    ep_idx = np.searchsorted(ep_start[1:], step, side="right")
    ep_ends = ep_start[ep_idx + 1]
    offsets = np.arange(chunk, dtype=np.int64)
    gather = np.minimum(step[:, None] + offsets[None, :], ep_ends[:, None] - 1)
    return (actions[gather] - joints[:, None, :]).astype(np.float32)


def _expand_scene(scene, ep_start, n_steps):
    lengths = ep_start[1:] - ep_start[:-1]
    return np.repeat(scene, lengths, axis=0).astype(np.float32)


def load_dataset(dataset_paths):
    paths = [Path(p) for p in dataset_paths]
    joints_parts = []
    actions_parts = []
    scene_parts = []
    category_parts = []
    ep_boundaries = [0]
    offset = 0
    for path in paths:
        z = np.load(path)
        joints_parts.append(z["joints"].astype(np.float32))
        actions_parts.append(z["actions"].astype(np.float32))
        scene_parts.append(z["scene"].astype(np.float32))
        category_parts.append(z["category"].astype(np.int8))
        es = z["ep_start"].astype(np.int64)
        for b in es[1:]:
            ep_boundaries.append(offset + int(b))
        offset += int(es[-1])
    joints = np.concatenate(joints_parts, axis=0)
    actions = np.concatenate(actions_parts, axis=0)
    scene = np.concatenate(scene_parts, axis=0)
    category = np.concatenate(category_parts, axis=0)
    ep_start = np.asarray(ep_boundaries, dtype=np.int64)
    assert ep_start[-1] == len(joints)
    scene_steps = _expand_scene(scene, ep_start, len(joints))
    return joints, actions, ep_start, scene, scene_steps, category


class ChunkMLP(nn.Module):
    def __init__(self, chunk=CHUNK, hidden=512, layers=3, dropout=0.0):
        super().__init__()
        self.chunk = chunk
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        blocks = []
        in_dim = N_FEATURES
        for _ in range(layers):
            blocks.extend([nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU()])
            if dropout > 0:
                blocks.append(nn.Dropout(dropout))
            in_dim = hidden
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, chunk * 6)
        self.register_buffer("x_mean", torch.zeros(N_FEATURES))
        self.register_buffer("x_std", torch.ones(N_FEATURES))
        self.register_buffer("y_mean", torch.zeros(chunk, 6))
        self.register_buffer("y_std", torch.ones(chunk, 6))

    def set_normalizers(self, x_mean, x_std, y_mean, y_std):
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32))
        self.y_mean.copy_(torch.as_tensor(y_mean, dtype=torch.float32))
        self.y_std.copy_(torch.as_tensor(y_std, dtype=torch.float32))

    def predict_norm(self, raw_features):
        x = (raw_features - self.x_mean) / self.x_std
        flat = self.head(self.net(x))
        return flat.view(-1, self.chunk, 6)

    def forward(self, raw_features):
        return self.predict_norm(raw_features) * self.y_std + self.y_mean


class BCPolicy:
    def __init__(self, model, replan_every=4, device="cpu"):
        self.model = model
        self.replan_every = replan_every
        self.device = device
        self.model.train(False)
        self._plan = None
        self._joints_at_query = None
        self._step_in_plan = 0
        self._call_count = 0

    @property
    def chunk(self):
        return self.model.chunk

    def reset(self):
        self._plan = None
        self._joints_at_query = None
        self._step_in_plan = 0
        self._call_count = 0

    def act(self, joints_deg, scene):
        joints_deg = np.asarray(joints_deg, dtype=np.float32)
        scene = np.asarray(scene, dtype=np.float32)
        need_plan = (
            self._plan is None
            or self._step_in_plan >= self.chunk
            or self._call_count % self.replan_every == 0
        )
        if need_plan:
            feat = build_features(joints_deg.reshape(1, -1), scene.reshape(1, -1))
            with torch.no_grad():
                t = torch.from_numpy(feat).to(self.device)
                self._plan = self.model(t).cpu().numpy()[0]
            self._joints_at_query = joints_deg.copy()
            self._step_in_plan = 0
        target = self._joints_at_query + self._plan[self._step_in_plan]
        self._step_in_plan += 1
        self._call_count += 1
        return target.astype(np.float32)

    def save(self, path):
        path = Path(path)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "chunk": self.model.chunk,
                "hidden": self.model.hidden,
                "layers": self.model.layers,
                "dropout": self.model.dropout,
                "replan_every": self.replan_every,
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        path = Path(path)
        blob = torch.load(path, map_location=device, weights_only=False)
        model = ChunkMLP(
            chunk=int(blob["chunk"]),
            hidden=int(blob.get("hidden", 512)),
            layers=int(blob.get("layers", 3)),
            dropout=float(blob.get("dropout", 0.0)),
        )
        model.load_state_dict(blob["state_dict"])
        model.to(device)
        return cls(model, replan_every=int(blob.get("replan_every", 4)), device=device)


XY_COLUMNS = (7, 8, 12, 13, 14, 15)


def perturb_scene(features, xy_sigma_m, yaw_sigma_rad):
    if xy_sigma_m <= 0 and yaw_sigma_rad <= 0:
        return features
    out = features.clone()
    n = out.shape[0]
    present = torch.stack(
        [
            out[:, 6],
            out[:, 6],
            out[:, 11],
            out[:, 11],
            torch.ones_like(out[:, 6]),
            torch.ones_like(out[:, 6]),
        ],
        dim=1,
    )
    noise = torch.randn(n, len(XY_COLUMNS), device=out.device) * xy_sigma_m * present
    out[:, list(XY_COLUMNS)] += noise
    delta = torch.randn(n, device=out.device) * 4.0 * yaw_sigma_rad
    sin4, cos4 = out[:, 9], out[:, 10]
    out[:, 9] = sin4 * torch.cos(delta) + cos4 * torch.sin(delta)
    out[:, 10] = cos4 * torch.cos(delta) - sin4 * torch.sin(delta)
    return out


def episode_weights(scene, category, power=0.5):
    radius = np.hypot(scene[:, 7], scene[:, 8])
    x_bin = np.digitize(radius, (0.20, 0.24))
    side = (scene[:, 8] > 0).astype(int)
    key = category.astype(int) * 100 + x_bin * 10 + side
    values, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    weights = (1.0 / counts[inverse]) ** power
    return weights / weights.mean()


def _episode_masks(ep_start, n_steps, val_eps):
    train = np.zeros(n_steps, dtype=bool)
    val = np.zeros(n_steps, dtype=bool)
    e_count = len(ep_start) - 1
    for e in range(e_count):
        sl = slice(int(ep_start[e]), int(ep_start[e + 1]))
        if e in val_eps:
            val[sl] = True
        else:
            train[sl] = True
    return train, val


def train(
    dataset_paths,
    out_dir,
    epochs=200,
    batch_size=1024,
    lr=1e-3,
    val_frac=0.1,
    patience=15,
    seed=0,
    device=None,
    init=None,
    hidden=512,
    layers=3,
    save_every=0,
    scene_noise_m=0.0,
    yaw_noise_rad=0.0,
    weight_decay=0.01,
    dropout=0.0,
    balance=False,
    ema_decay=0.0,
):
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joints, actions, ep_start, scene, scene_steps, category = load_dataset(dataset_paths)
    features = build_features(joints, scene_steps)
    targets = make_chunks(joints, actions, ep_start, CHUNK)
    n_steps = len(joints)
    e_count = len(ep_start) - 1
    rng = np.random.default_rng(seed)
    perm = rng.permutation(e_count)
    n_val = int(round(e_count * val_frac)) if e_count > 1 else 0
    if n_val >= e_count:
        n_val = max(0, e_count - 1)
    val_eps = set(perm[:n_val].tolist())
    train_mask, val_mask = _episode_masks(ep_start, n_steps, val_eps)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)

    if init:
        warm = BCPolicy.load(init, device=device)
        model = warm.model
    else:
        model = ChunkMLP(hidden=hidden, layers=layers, dropout=dropout)
        x_mean = features[train_idx].mean(axis=0)
        x_std = features[train_idx].std(axis=0)
        x_std = np.maximum(x_std, 1e-6)
        y_mean = targets[train_idx].mean(axis=0)
        y_std = targets[train_idx].std(axis=0)
        y_std = np.maximum(y_std, 1e-6)
        model.set_normalizers(x_mean, x_std, y_mean, y_std)

    model.to(device)
    x_all = torch.as_tensor(features, dtype=torch.float32, device=device)
    y_all = torch.as_tensor(targets, dtype=torch.float32, device=device)
    val_idx_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)

    step_prob = None
    if balance:
        step_weight = np.repeat(episode_weights(scene, category), np.diff(ep_start))
        step_prob = step_weight[train_idx] / step_weight[train_idx].sum()
    ema = copy.deepcopy(model) if ema_decay > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    stale = 0
    log = []

    for epoch in range(epochs):
        t0 = time.perf_counter()
        model.train(True)
        if step_prob is not None:
            perm_steps = rng.choice(train_idx, size=len(train_idx), p=step_prob)
        else:
            perm_steps = train_idx[rng.permutation(len(train_idx))]
        train_loss_acc = 0.0
        train_batches = 0
        for start in range(0, len(perm_steps), batch_size):
            batch_i = torch.as_tensor(perm_steps[start : start + batch_size], device=device)
            xb = x_all[batch_i]
            yb = y_all[batch_i]
            xb = perturb_scene(xb, scene_noise_m, yaw_noise_rad)
            xn = (xb - model.x_mean) / model.x_std
            xn = xn.clone()
            xn[:, :6] += torch.randn(xn.shape[0], 6, device=device) * 0.02
            yn = (yb - model.y_mean) / model.y_std
            pred_n = model.head(model.net(xn)).view(-1, model.chunk, 6)
            loss = F.smooth_l1_loss(pred_n, yn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for p_ema, p_model in zip(ema.parameters(), model.parameters(), strict=True):
                        p_ema.mul_(ema_decay).add_(p_model.detach(), alpha=1 - ema_decay)
            train_loss_acc += float(loss.item())
            train_batches += 1
        sched.step()
        train_loss = train_loss_acc / max(train_batches, 1)

        model.train(False)
        eval_model = ema if ema is not None else model
        val_loss_acc = 0.0
        val_batches = 0
        with torch.no_grad():
            for start in range(0, len(val_idx), batch_size):
                batch_i = val_idx_t[start : start + batch_size]
                if batch_i.numel() == 0:
                    continue
                xb = x_all[batch_i]
                yb = y_all[batch_i]
                pred_n = eval_model.predict_norm(xb)
                yn = (yb - model.y_mean) / model.y_std
                loss = F.smooth_l1_loss(pred_n, yn)
                val_loss_acc += float(loss.item())
                val_batches += 1
        val_loss = val_loss_acc / max(val_batches, 1) if val_batches else train_loss
        sec = time.perf_counter() - t0
        log.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "seconds": sec,
            }
        )
        print(
            f"epoch {epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} time={sec:.2f}s"
        )

        if save_every and (epoch + 1) % save_every == 0:
            BCPolicy(eval_model, device=device).save(out_dir / f"policy_epoch{epoch + 1:04d}.pt")
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    final = ema if ema is not None else model
    if best_state is not None:
        final.load_state_dict(best_state)
    policy = BCPolicy(final, device=device)
    policy.save(out_dir / "policy.pt")
    with (out_dir / "train_log.json").open("w") as f:
        json.dump(log, f, indent=2)
    return float(best_val)
