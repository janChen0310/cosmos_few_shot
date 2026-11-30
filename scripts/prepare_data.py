"""Build the demonstrations of a benchmark from their public source, in the layout of the dataset's demos/.

    python scripts/prepare_data.py --benchmark kitchen          # needs minari[hdf5,hf] (downloads 0.15 GB)
    python scripts/prepare_data.py --benchmark adroit           # needs h5py (downloads 1 GB from D4RL to ~/.d4rl)
    python scripts/prepare_data.py --benchmark metaworld        # new demonstrations, not the released ones

Writes outputs/demos/<benchmark>/<task>/ and compares it with the dataset's, if that is there: window ids, states and
actions must be identical for Kitchen and Adroit.  The frames differ a little between MuJoCo versions and more between
renderers (NVIDIA, AMD, software OpenGL); the released ones are from MuJoCo 3.3.7 on an NVIDIA GPU.

MetaWorld's scenes were drawn from an unseeded generator, so the released MetaWorld demonstrations cannot be rebuilt.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root

from cosmos_few_shot.data import REPO, data_root, load_manifest, task_dir  # noqa: E402
from cosmos_few_shot.egl import use_this_gpu  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, TASKS, chosen_tasks  # noqa: E402


def compare(built: Path, released: Path, benchmark: str, task: str) -> None:
    """Print how the built demonstrations differ from the released ones."""
    from PIL import Image

    new, old = (load_manifest(root, benchmark, task) for root in (built, released))
    if [row["name"] for row in new] != [row["name"] for row in old]:
        print(f"{benchmark}/{task}: DIFFERENT windows ({len(new)} built, {len(old)} released)")
        return
    folders = [task_dir(root, benchmark, task) for root in (built, released)]
    exact, worst, most = True, 0, 0.0
    for row in old:
        for kind in ("q_history", "action"):
            a, b = (np.load(folder / kind / f"{row['name']}.npy") for folder in folders)
            exact &= np.array_equal(a, b)
        a, b = (np.asarray(Image.open(folder / "media" / f"{row['name']}.png")).astype(int) for folder in folders)
        difference = np.abs(a - b).max(axis=-1)
        worst, most = max(worst, int(difference.max())), max(most, float((difference > 0).mean()))
    print(f"{benchmark}/{task}: {len(new)} windows, states and actions {'identical' if exact else 'DIFFERENT'}, frames "
          f"differ by at most {worst}/255, on at most {100 * most:.2f}% of the pixels")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--task", choices=[task for _, task in TASKS], help="default: all tasks of the benchmark")
    parser.add_argument("--data", help="dataset folder to compare with (default: $COSMOS_FEW_SHOT_DATA, else data/)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs", help="holds demos/")
    args = parser.parse_args(argv)

    if args.out.resolve() == Path(args.data or os.environ.get("COSMOS_FEW_SHOT_DATA") or REPO / "data").resolve():
        parser.error("--out is the dataset folder: its demonstrations would be overwritten")
    use_this_gpu()
    from cosmos_few_shot.benchmarks import module
    from cosmos_few_shot.benchmarks.common import write_demonstrations

    benchmark = module(args.benchmark)
    for _, name in chosen_tasks(args.benchmark, args.task):
        task = benchmark.TASKS[name]
        limits = benchmark.state_limits(task) if hasattr(benchmark, "state_limits") else None
        folder = task_dir(args.out, args.benchmark, name)
        count = write_demonstrations(folder, task, benchmark.demonstrations(task), limits)
        print(f"wrote {count} windows to {folder}")
        if args.benchmark == "metaworld":                       # new demonstrations
            continue
        try:
            compare(args.out, data_root(args.data), args.benchmark, name)
        except SystemExit as missing:
            print(f"{args.benchmark}/{name}: nothing to compare with: {missing}")


if __name__ == "__main__":
    main()
