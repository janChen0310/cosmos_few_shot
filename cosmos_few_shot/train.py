"""Train the MLP on the windows of k demonstrations (behavior cloning; the representation is frozen).

Adam, learning rate 1e-3, 20,000 minibatches of 32 windows drawn with replacement, mean squared error on z-scored action
chunks.  The last checkpoint is the policy: there is no validation set and no checkpoint selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from cosmos_few_shot.data import select, task_dir
from cosmos_few_shot.methods import LAYERS, PROTOCOL, feature_file, source_of
from cosmos_few_shot.policy import MLP, STD_EPS, Policy
from cosmos_few_shot.representations import Spec
from cosmos_few_shot.splits import training_windows


def policy_path(out: Path, benchmark: str, task: str, method: str, k: int, data_seed: int) -> Path:
    """Where a policy is stored under an output folder."""
    return out / "policies" / benchmark / task / method / f"k{k}_ds{data_seed}.pt"


def extracted_features(folder: Path, benchmark: str, task: str, method: str,
                       names: list[str]) -> tuple[np.ndarray, Spec]:
    """(X [windows, dim] float32, Spec) of these windows, from the feature file that scripts/extract.py wrote."""
    path = folder / benchmark / task / f"{feature_file(method)}.npz"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run scripts/extract.py --source {source_of(method)} "
                         f"--benchmark {benchmark} --task {task}")
    with np.load(path, allow_pickle=False) as file:
        row = {str(name): i for i, name in enumerate(file["names"])}
        X, meta = file["X"], json.loads(str(file["meta"]))
        if "layers" in file.files and file["layers"].tolist() != list(LAYERS):
            raise SystemExit(f"{path} holds layers {file['layers'].tolist()}, expected {list(LAYERS)}")
    if "spec" not in meta:
        raise SystemExit(f"{path} was not written by scripts/extract.py (it does not record how it was extracted)")
    missing = [name for name in names if name not in row]
    if missing:
        raise SystemExit(f"{path} lacks {len(missing)} of the training windows, e.g. {missing[0]}")
    return select(method, X[[row[name] for name in names]].astype(np.float32)), Spec.from_dict(meta["spec"])


def training_set(root: Path, features: Path, benchmark: str, task: str, method: str, k: int,
                 data_seed: int) -> tuple[np.ndarray, np.ndarray, Spec]:
    """(inputs [windows, dim], action chunks [windows, 16, action_dim], Spec) of one policy's training windows."""
    rows = training_windows(root, benchmark, task, k, data_seed)
    folder = task_dir(root, benchmark, task)
    states = np.stack([np.load(folder / row["sidecars"]["q_hist"]) for row in rows])
    actions = np.stack([np.load(folder / row["sidecars"]["action_chunk"]) for row in rows])
    inputs, spec = states.reshape(len(rows), -1), Spec("", rows[0]["cosmos_sample"]["prompt"])
    if feature_file(method):
        X, spec = extracted_features(features, benchmark, task, method, [row["name"] for row in rows])
        inputs = np.concatenate([X, inputs], axis=1)
    return inputs, actions, spec


def fit(inputs: np.ndarray, actions: np.ndarray, seed: int = 0, updates: int = PROTOCOL.updates,
        device: str = "cuda") -> tuple[MLP, torch.Tensor, torch.Tensor]:
    """(trained MLP, mean and standard deviation of the actions)."""
    torch.manual_seed(seed)
    x, y = (torch.from_numpy(array).float() for array in (inputs, actions))
    flat = y.reshape(-1, y.shape[-1])
    mean, std = flat.mean(dim=0), flat.std(dim=0, unbiased=False).clamp_min(STD_EPS)
    y = (y - mean) / (std + STD_EPS)
    x, y, mean, std = (tensor.to(device) for tensor in (x, y, mean, std))

    mlp = MLP(x.shape[1], y.shape[-1]).to(device)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=PROTOCOL.learning_rate)
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        batch = torch.from_numpy(rng.choice(len(x), size=PROTOCOL.batch_size, replace=True)).to(device)
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(mlp(x[batch]), y[batch]).backward()
        optimizer.step()
    return mlp.eval(), mean, std


def train_policy(root: Path, features: Path, benchmark: str, task: str, method: str, k: int, data_seed: int,
                 device: str = "cuda") -> Policy:
    """Train the policy of one (task, method, k, data seed)."""
    inputs, actions, spec = training_set(root, features, benchmark, task, method, k, data_seed)
    mlp, mean, std = fit(inputs, actions, device=device)
    return Policy(method, benchmark, task, k, data_seed, spec, mlp, mean, std)
