"""Train the policy of one (benchmark, task, method, k, data seed) on extracted features (seconds to a minute on a GPU).

    python scripts/train.py --benchmark kitchen --task kettle --method cosmos_policy_action --k 5 --data-seed 0

Needs the dataset's demos/ and the features of scripts/extract.py (method proprio: none).  Writes
outputs/policies/<benchmark>/<task>/<method>/k<k>_ds<data seed>.pt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/train.py`

from cosmos_few_shot.data import REPO, data_root  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, BY_NAME, PROTOCOL, TASKS, chosen_tasks  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--task", required=True, choices=[task for _, task in TASKS])
    parser.add_argument("--method", required=True, choices=BY_NAME)
    parser.add_argument("--k", type=int, required=True, choices=PROTOCOL.budgets)
    parser.add_argument("--data-seed", type=int, required=True, choices=PROTOCOL.data_seeds)
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs", help="holds features/ and policies/")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    chosen_tasks(args.benchmark, args.task)                    # stops if the task is not one of the benchmark

    from cosmos_few_shot.train import policy_path, train_policy

    cell = args.benchmark, args.task, args.method, args.k, args.data_seed
    path = policy_path(args.out, *cell)
    train_policy(data_root(args.data), args.out / "features", *cell, device=args.device).save(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
