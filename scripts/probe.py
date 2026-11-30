"""Recompute the ridge-probe results of Fig. 2 (CPU only; the protocol is in cosmos_few_shot/probe.py).

    python scripts/probe.py --data DATASET                   # probe_r2.csv: Fig. 2a (minutes)
    python scripts/probe.py --data DATASET --maps MAPS       # probe_layer_step.csv: Fig. 2b and 2c (hours)

Fig. 2a probes 8 representations on 10 tasks and needs the dataset's features/ and labels/ folders.  Fig. 2b and 2c
probe every layer at every step of the sampler.  They need labels/ and the feature maps that scripts/extract.py
computes (177 GB):

    MAPS/<benchmark>/<task>/action.npy, vision.npy   float16 [step, layer, frame, 4096]
    MAPS/<benchmark>/<task>/index.npz                names (of the frames), steps, timesteps, sigmas, layers

The output has the same columns, row order and full float precision as the file of the same name in results/, for the
chosen --tasks and --methods only.  It is called <name>.<process id>.partial until it is complete; then it replaces an
older file of that name, also when that one had more tasks or methods (give --out to keep both).  The script ends by
printing the largest R2 difference between the two files.  It uses 4 threads unless OMP_NUM_THREADS says otherwise.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/probe.py`
# Read when NumPy loads.  With one thread per logical core, the default, its eigendecomposition can be 10-100x slower.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402

from cosmos_few_shot.data import REPO, data_root  # noqa: E402
from cosmos_few_shot.methods import FIG2A_ROWS, TASKS  # noqa: E402
from cosmos_few_shot.probe import probe_method, probe_targets, ridge_probe  # noqa: E402

TASK_NAMES = [task for _, task in TASKS]
VIEWS = ("action", "vision")
CONCAT4 = ("layer_08", "layer_17", "layer_26", "final")     # the layers the policies read, concatenated
R2_COLUMNS = ("benchmark", "task", "method", "r2")
LAYER_STEP_COLUMNS = ("benchmark", "task", "view", "step", "timestep", "sigma", "layer", "r2")


def selected(tasks: list[str]) -> Iterator[tuple[str, str]]:
    """(benchmark, task) of the chosen tasks, always in the order of the paper."""
    return ((benchmark, task) for benchmark, task in TASKS if task in tasks)


def r2_rows(root: Path, tasks: list[str], methods: list[str]) -> Iterator[tuple]:
    """Rows of probe_r2.csv: every method on every task."""
    for benchmark, task in selected(tasks):
        for method in (m for m in FIG2A_ROWS if m in methods):
            start = time.perf_counter()
            r2 = probe_method(root, benchmark, task, method)["r2"]
            print(f"{benchmark}/{task} {method}: R2 {r2:.4f} ({time.perf_counter() - start:.1f} s)", flush=True)
            yield benchmark, task, method, r2


def layer_step_rows(root: Path, maps: Path, tasks: list[str]) -> Iterator[tuple]:
    """Rows of probe_layer_step.csv: every view, sampler step and layer of every task.

    Each step ends with "concat4", the concatenation of the four layers that the policies read.
    """
    for benchmark, task in selected(tasks):
        names, Y, folds = probe_targets(root, benchmark, task)
        with np.load(maps / benchmark / task / "index.npz", allow_pickle=False) as z:
            index = {key: z[key] for key in ("names", "steps", "timesteps", "sigmas", "layers")}
        if not np.array_equal(index["names"], names):
            raise SystemExit(f"{benchmark}/{task}: the maps and the labels hold different frames")
        layers = index["layers"].tolist()                       # layer_00 ... layer_35, final
        readouts = {layer.removeprefix("layer_"): [i] for i, layer in enumerate(layers)}
        readouts["concat4"] = [layers.index(layer) for layer in CONCAT4]
        for view in VIEWS:
            grid = np.load(maps / benchmark / task / f"{view}.npy", mmap_mode="r")
            if grid.shape[:3] != (len(index["steps"]), len(layers), len(names)):
                raise SystemExit(f"{benchmark}/{task} {view}: the map {grid.shape} does not fit its index.npz")
            for s, step in enumerate(index["steps"].tolist()):
                start = time.perf_counter()
                for layer, depths in readouts.items():
                    X = np.hstack([grid[s, depth] for depth in depths])
                    r2 = ridge_probe(X, Y, folds)["r2"]
                    yield (benchmark, task, view, step, float(index["timesteps"][s]), float(index["sigmas"][s]),
                           layer, r2)
                print(f"{benchmark}/{task} {view} step {step}: {len(readouts)} readouts "
                      f"({time.perf_counter() - start:.1f} s)", flush=True)


def write_csv(path: Path, columns: tuple[str, ...], rows: Iterable[tuple]) -> None:
    """Write the rows as they are computed (csv writes floats with repr).

    They go to <path>.partial, which replaces `path` at the end.  A run that stops early keeps its rows there and leaves
    an older complete file alone.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    with partial.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)
            f.flush()
    partial.replace(path)


def compare_with_results(path: Path) -> None:
    """Print the largest R2 difference between a recomputed file and the one of the same name in results/."""

    def read(p: Path) -> dict[tuple, float]:
        with p.open(newline="") as f:
            return {tuple(row[c] for c in row if c not in ("timestep", "sigma", "r2")): float(row["r2"])
                    for row in csv.DictReader(f)}

    new, stored = read(path), read(REPO / "results" / path.name)
    worst = np.max([abs(r2 - stored[key]) for key, r2 in new.items()])     # np.max keeps a NaN, max() can drop it
    print(f"{path}: {len(new)} rows, largest difference from results/{path.name}: {worst:.1e}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "figures" / "out",
                        help="output folder (default: figures/out)")
    parser.add_argument("--tasks", nargs="+", choices=TASK_NAMES, default=TASK_NAMES, metavar="TASK",
                        help=f"default: {' '.join(TASK_NAMES)}")
    table = parser.add_mutually_exclusive_group()
    table.add_argument("--methods", nargs="+", choices=FIG2A_ROWS, default=FIG2A_ROWS, metavar="METHOD",
                       help=f"methods of probe_r2.csv (default: {' '.join(FIG2A_ROWS)})")
    table.add_argument("--maps", type=Path,
                       help="folder of the feature maps: compute probe_layer_step.csv instead of probe_r2.csv")
    args = parser.parse_args(argv)
    root = data_root(args.data)

    if args.maps:
        name, columns, rows = "probe_layer_step.csv", LAYER_STEP_COLUMNS, layer_step_rows(root, args.maps, args.tasks)
    else:
        name, columns, rows = "probe_r2.csv", R2_COLUMNS, r2_rows(root, args.tasks, args.methods)
    write_csv(args.out / name, columns, rows)
    compare_with_results(args.out / name)


if __name__ == "__main__":
    main()
