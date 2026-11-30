"""Recompute the probe targets of Fig. 2 (the dataset's labels/; CPU).

    python scripts/make_probe_labels.py --data DATASET

Needs the dataset's demos/ and labels/metaworld_scenes.json, the simulators, and for Kitchen and Adroit the source
demonstrations (as scripts/prepare_data.py).  Writes outputs/labels/<benchmark>/<task>.npz and prints the largest
difference from the dataset's file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root

from cosmos_few_shot.data import REPO, data_root  # noqa: E402
from cosmos_few_shot.labels import probe_labels  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, TASKS, chosen_tasks  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=BENCHMARKS, help="default: all three")
    parser.add_argument("--task", choices=[task for _, task in TASKS], help="default: all tasks")
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs", help="holds labels/")
    args = parser.parse_args(argv)

    root = data_root(args.data)
    if args.out.resolve() == root.resolve():
        parser.error("--out is the dataset folder: its labels would be overwritten")
    for benchmark, task in chosen_tasks(args.benchmark, args.task):
        labels = probe_labels(root, benchmark, task)
        path = args.out / "labels" / benchmark / f"{task}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **labels)
        line = f"wrote {path} ({len(labels['names'])} frames)"
        released = root / "labels" / benchmark / f"{task}.npz"
        if released.is_file():
            with np.load(released) as z:
                same = all(np.array_equal(z[key], labels[key]) for key in ("names", "obj_dims", "obj_valid", "fold"))
                line += (f"; names, dimensions and folds {'identical' if same else 'DIFFERENT'}, largest difference "
                         f"{np.abs(z['obj'] - labels['obj']).max():.1e}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
