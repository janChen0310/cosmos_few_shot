"""Few-shot draws: which demonstrations, and so which training windows, each policy sees.

A policy trains on all windows of k demonstrations of one task (k = 5, 10 or 25).  For a data seed, the demonstrations
are the first k entries of one permutation of the task's episode pool.  The draws are therefore nested (k = 5 is inside
k = 10, which is inside k = 25) and the same for every method.

    python -m cosmos_few_shot.splits [--data DATASET] [--out FILE]

writes the 90 draws (10 tasks x 3 budgets x 3 data seeds) to figures/out/fewshot_splits.json, in the layout of the
dataset's splits/fewshot_splits.json, and compares them with that file.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from cosmos_few_shot.data import REPO, data_root, demos_file, load_manifest
from cosmos_few_shot.methods import BENCHMARKS, PROTOCOL

RULE = ("episodes = sorted(pool); perm = numpy.random.default_rng(1000 + data_seed).permutation(len(episodes)); "
        "draw = [episodes[i] for i in perm[:k]] (nested in k)")


def draw(pool: Iterable[int], k: int, data_seed: int) -> list[int]:
    """The k episode ids drawn from `pool` for a data seed, in draw order."""
    episodes = sorted(pool)
    if k > len(episodes):
        raise ValueError(f"cannot draw {k} demonstrations from a pool of {len(episodes)}")
    perm = np.random.default_rng(1000 + data_seed).permutation(len(episodes))
    return [episodes[i] for i in perm[:k]]


def episode_pool(root: Path, benchmark: str, task: str) -> list[int]:
    """The episode ids a task's draws permute: 40 (MetaWorld), 50 (Kitchen) or 200 (Adroit).

    Read from manifest_metadata.json, not from the manifest: the MetaWorld pool has 40 episodes, of which 36 are in the
    dataset.  The 4 others are never drawn but belong to the pool: without them the same seeds draw other episodes.
    """
    path = demos_file(root, benchmark, task, "manifest_metadata.json")
    return sorted(json.loads(path.read_text())["train_episodes"])


def windows_of(root: Path, benchmark: str, task: str, episodes: Iterable[int]) -> list[dict]:
    """The manifest rows of these episodes, sorted by window name; every episode must have windows."""
    wanted = set(episodes)
    rows = [row for row in load_manifest(root, benchmark, task) if row["task_meta"]["episode_id"] in wanted]
    missing = wanted - {row["task_meta"]["episode_id"] for row in rows}
    if missing:
        raise ValueError(f"{benchmark}/{task}: no windows for episodes {sorted(missing)}")
    return sorted(rows, key=lambda row: row["name"])


def training_windows(root: Path, benchmark: str, task: str, k: int, data_seed: int) -> list[dict]:
    """The manifest rows a (benchmark, task, k, data_seed) policy trains on, whatever its representation.

    Keep the order: the trainer draws its minibatches as indices into this list.
    """
    return windows_of(root, benchmark, task, draw(episode_pool(root, benchmark, task), k, data_seed))


def union_windows(root: Path, benchmark: str, task: str) -> list[dict]:
    """The manifest rows that at least one policy of the paper trains on.

    These are the windows whose features are needed, and the frames of the probes (Fig. 2).
    """
    pool = episode_pool(root, benchmark, task)
    return windows_of(root, benchmark, task,
                      {episode for s in PROTOCOL.data_seeds for episode in draw(pool, max(PROTOCOL.budgets), s)})


def all_draws(root: Path) -> dict:
    """{benchmark: {task: {"pool": pool size, "draws": {"k<k>_ds<data seed>": episode ids}}}}."""
    out: dict = {}
    for benchmark, tasks in BENCHMARKS.items():
        for task in tasks:
            pool = episode_pool(root, benchmark, task)
            out.setdefault(benchmark, {})[task] = {
                "pool": len(pool),
                "draws": {f"k{k}_ds{s}": draw(pool, k, s) for s in PROTOCOL.data_seeds for k in PROTOCOL.budgets}}
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the few-shot draws of the paper.")
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "figures" / "out" / "fewshot_splits.json",
                        help="file to write (default: figures/out/fewshot_splits.json)")
    args = parser.parse_args(argv)
    root = data_root(args.data)
    text = json.dumps({"rule": RULE, "benchmarks": all_draws(root)}, indent=1) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"wrote {args.out}")
    released = root / "splits" / "fewshot_splits.json"
    if released.is_file():
        print("identical to" if released.read_text() == text else "DIFFERENT from", released)
    else:
        print(f"nothing to compare with: {released} is missing")


if __name__ == "__main__":
    main()
