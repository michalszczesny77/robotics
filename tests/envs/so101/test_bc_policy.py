import json

import numpy as np
import torch

from robotics.envs.so101.bc_policy import (
    CHUNK,
    N_FEATURES,
    BCPolicy,
    ChunkMLP,
    build_features,
    make_chunks,
    train,
)


def _synthetic_npz(path, n_eps=6, steps_per_ep=5, seed=0):
    rng = np.random.default_rng(seed)
    ep_start = [0]
    joints_list = []
    actions_list = []
    scene = np.zeros((n_eps, 9), dtype=np.float32)
    category = np.zeros(n_eps, dtype=np.int8)
    for e in range(n_eps):
        scene[e, 0] = 1.0
        scene[e, 1:3] = rng.uniform(-0.1, 0.1, size=2)
        scene[e, 3] = rng.uniform(0, np.pi / 2)
        scene[e, 4] = 1.0
        scene[e, 5:7] = rng.uniform(0.05, 0.15, size=2)
        scene[e, 7:9] = rng.uniform(0.2, 0.3, size=2)
        category[e] = int(rng.integers(0, 4))
        for _ in range(steps_per_ep):
            j = rng.uniform(-30, 30, size=6).astype(np.float32)
            a = j + rng.uniform(-2, 2, size=6).astype(np.float32)
            joints_list.append(j)
            actions_list.append(a)
        ep_start.append(len(joints_list))
    np.savez(
        path,
        joints=np.stack(joints_list),
        actions=np.stack(actions_list),
        ep_start=np.asarray(ep_start, dtype=np.int64),
        scene=scene,
        category=category,
        extra_key=np.array([1]),
    )


def _scene_row(cube_yaw=0.5):
    row = np.zeros(9, dtype=np.float32)
    row[0] = 1.0
    row[1] = 0.1
    row[2] = -0.2
    row[3] = cube_yaw
    row[4] = 1.0
    row[5] = 0.12
    row[6] = 0.08
    row[7] = 0.25
    row[8] = 0.27
    return row


def test_build_features_shape_and_trig():
    joints = np.arange(6, dtype=np.float32).reshape(1, 6)
    scene = _scene_row(0.5).reshape(1, 9)
    feat = build_features(joints, scene)
    assert feat.shape == (1, N_FEATURES)
    assert np.allclose(feat[0, :6], joints[0])
    assert feat[0, 6] == 1.0
    assert np.isclose(feat[0, 9], np.sin(4.0 * 0.5))
    assert np.isclose(feat[0, 10], np.cos(4.0 * 0.5))
    scene2 = np.stack([_scene_row(0.0), _scene_row(1.0)])
    joints2 = np.zeros((2, 6), dtype=np.float32)
    assert build_features(joints2, scene2).shape == (2, N_FEATURES)


def test_make_chunks_shape_padding_and_relative():
    ep_start = np.array([0, 3, 7], dtype=np.int64)
    joints = np.zeros((7, 6), dtype=np.float32)
    actions = np.arange(7 * 6, dtype=np.float32).reshape(7, 6)
    chunks = make_chunks(joints, actions, ep_start, chunk=4)
    assert chunks.shape == (7, 4, 6)
    assert np.allclose(chunks[2, 0], actions[2] - joints[2])
    assert np.allclose(chunks[2, 1], actions[2] - joints[2])
    assert np.allclose(chunks[2, 2], actions[2] - joints[2])
    assert np.allclose(chunks[2, 3], actions[2] - joints[2])
    assert np.allclose(chunks[6, 3], actions[6] - joints[6])


def test_chunk_mlp_output_shape():
    model = ChunkMLP(chunk=CHUNK)
    raw = torch.randn(8, N_FEATURES)
    out = model(raw)
    assert out.shape == (8, CHUNK, 6)


def test_bc_policy_save_load_roundtrip(tmp_path):
    model = ChunkMLP()
    model.set_normalizers(
        np.zeros(N_FEATURES),
        np.ones(N_FEATURES),
        np.zeros((CHUNK, 6)),
        np.ones((CHUNK, 6)),
    )
    p1 = BCPolicy(model, replan_every=4)
    path = tmp_path / "policy.pt"
    p1.save(path)
    p2 = BCPolicy.load(path)
    scene = _scene_row()
    joints = np.linspace(0, 5, 6, dtype=np.float32)
    p1.reset()
    p2.reset()
    for _ in range(3):
        a1 = p1.act(joints, scene)
        a2 = p2.act(joints, scene)
        assert np.allclose(a1, a2)


def test_bc_policy_replan_count():
    model = ChunkMLP()
    calls = {"n": 0}
    orig = model.forward

    def counted(raw):
        calls["n"] += 1
        return orig(raw)

    model.forward = counted
    policy = BCPolicy(model, replan_every=4)
    policy.reset()
    scene = _scene_row()
    joints = np.zeros(6, dtype=np.float32)
    for _ in range(8):
        policy.act(joints, scene)
    assert calls["n"] == 2


def test_train_two_epochs(tmp_path):
    data_path = tmp_path / "data.npz"
    _synthetic_npz(data_path)
    out = tmp_path / "run"
    best = train(
        [data_path],
        out,
        epochs=2,
        batch_size=32,
        patience=15,
        seed=0,
        device="cpu",
    )
    assert np.isfinite(best)
    assert (out / "policy.pt").is_file()
    log = json.loads((out / "train_log.json").read_text())
    assert len(log) == 2
    assert np.isfinite(log[0]["train_loss"])
