"""Where the released data lives and how to load it (CPU only).

The dataset folder (a Hugging Face dataset, see README.md) holds demos/, splits/, features/, labels/ and results/.
Point the environment variable COSMOS_FEW_SHOT_DATA at it, or pass a path explicitly.  Labels and features come back
as NumPy arrays; features are float64 because the probe and the UMAP are computed in float64.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_few_shot.methods import BY_NAME, LAYERS

REPO = Path(__file__).resolve().parents[1]


def data_root(path: str | os.PathLike | None = None) -> Path:
    """The dataset folder: `path`, else $COSMOS_FEW_SHOT_DATA, else data/ in the repository."""
    root = Path(path or os.environ.get("COSMOS_FEW_SHOT_DATA") or REPO / "data").expanduser()
    if not root.is_dir():
        raise SystemExit(f"dataset folder not found: {root} (set COSMOS_FEW_SHOT_DATA or pass --data)")
    return root


def task_dir(root: Path, benchmark: str, task: str) -> Path:
    return Path(root) / "demos" / benchmark / task


def demos_file(root: Path, benchmark: str, task: str, name: str) -> Path:
    """A file of a task's demonstrations, which the dataset packs in one tar file per task."""
    path = task_dir(root, benchmark, task) / name
    if not path.is_file():
        raise SystemExit(f"{path} is missing: unpack demos/{benchmark}/{task}.tar (README.md, step 2)")
    return path


def parse_window_id(name: str) -> tuple[int, int]:
    """(episode, environment step) of a window id: mw_hammer_ep000003_t000012 -> (3, 12)."""
    match = re.search(r"_ep(\d+)_t(\d+)$", name)
    if match is None:
        raise ValueError(f"not a window id: {name}")
    return int(match[1]), int(match[2])


def load_manifest(root: Path, benchmark: str, task: str) -> list[dict]:
    """One dict per training window, in file order."""
    path = demos_file(root, benchmark, task, "cache_manifest.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def conditioning(root: Path, benchmark: str, task: str) -> dict:
    """What Cosmos is given besides the frame and the robot states: prompt, fps, and the limits that scale the states.

    MetaWorld has no proprio_limits.json: its states are scaled as 2q - 1, that is, with limits 0 and 1.
    """
    sample = load_manifest(root, benchmark, task)[0]["cosmos_sample"]
    path = task_dir(root, benchmark, task) / "proprio_limits.json"
    limits = json.loads(path.read_text()) if path.is_file() else {"lo": [0.0] * 4, "hi": [1.0] * 4}
    return {"prompt": sample["prompt"], "fps": sample["fps"], "state_low": tuple(limits["lo"]),
            "state_high": tuple(limits["hi"])}


def load_labels(root: Path, benchmark: str, task: str) -> dict:
    """Probe targets of a task: names, obj [N, d], obj_dims, obj_valid, fold (the probe fold of each frame)."""
    with np.load(Path(root) / "labels" / benchmark / f"{task}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_features(root: Path, benchmark: str, task: str, method: str) -> dict:
    """Features of the probe frames: names, X (float64), meta (dict) and, for Cosmos, layers."""
    with np.load(Path(root) / "features" / benchmark / task / f"{method}.npz", allow_pickle=False) as z:
        out = {"names": z["names"], "X": np.asarray(z["X"], dtype=np.float64),
               "meta": json.loads(str(z["meta"])) if "meta" in z.files else {}}
        if "layers" in z.files:
            out["layers"] = z["layers"]
    return out


def select(method: str, features: Any) -> Any:
    """What a method's MLP reads of its features [..., dim] (baselines) or [..., layer, dim] (Cosmos, layers as LAYERS).

    That is all of it for a baseline, and the method's layers, concatenated, for Cosmos.  NumPy or PyTorch.
    """
    layers = BY_NAME[method].layers
    if not layers:
        return features
    chosen = features[..., [LAYERS.index(layer) for layer in layers], :]
    return chosen.reshape(*chosen.shape[:-2], -1)


def feature_matrix(root: Path, benchmark: str, task: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    """(names, X [N, dim]) as the probe uses it: what the method's MLP reads (cosmos_vlm: its final layer)."""
    z = load_features(root, benchmark, task, method)
    if z["X"].ndim == 2:              # the released cosmos_policy_* files are concatenated already
        return z["names"], z["X"]
    if z["layers"].tolist() != list(LAYERS):
        raise ValueError(f"{benchmark}/{task}/{method}: layers {z['layers'].tolist()}, expected {list(LAYERS)}")
    return z["names"], select(method, z["X"])
