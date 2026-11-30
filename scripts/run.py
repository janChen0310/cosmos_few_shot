"""Train and evaluate policies and collect their rows, as in results/closed_loop.csv (GPU).

    python scripts/run.py --methods cosmos_policy_action r3m --benchmark kitchen

For every chosen task and method, and for every budget and data seed: train the policy (if it is not in
outputs/policies/) and run it on both evaluation seeds.  Every result is appended to outputs/closed_loop.csv at once,
and rows that are there already are skipped, so an interrupted run continues where it stopped.

Extract the features first (scripts/extract.py).  The representation is loaded once per method and task.  Policies
trained again are other policies than the paper's (on Kitchen, success moves by 16 to 20 points): compare averages.
"""
from __future__ import annotations

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/run.py`

from cosmos_few_shot.data import REPO, data_root  # noqa: E402
from cosmos_few_shot.egl import use_this_gpu  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, BY_NAME, PROTOCOL, TASKS, chosen_tasks  # noqa: E402

COLUMNS = ("benchmark", "task", "method", "batch", "k", "data_seed", "eval_seed", "successes", "episodes")
KEY = ("benchmark", "task", "method", "k", "data_seed", "eval_seed")
BATCH = "rerun"


def finished(path: Path) -> set[tuple[str, ...]]:
    """The keys of the rows that the output file holds."""
    text = path.read_text() if path.is_file() else ""
    if text and not text.endswith("\n"):
        raise SystemExit(f"{path} ends in the middle of a row: complete or delete this row")
    return {tuple(row[column] for column in KEY) for row in csv.DictReader(text.splitlines()) if row["batch"] == BATCH}


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        if not file.tell():
            writer.writeheader()
        writer.writerow(row)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", required=True, choices=BY_NAME, metavar="METHOD",
                        help=", ".join(BY_NAME))
    parser.add_argument("--benchmark", choices=BENCHMARKS, help="default: all three")
    parser.add_argument("--task", choices=[task for _, task in TASKS], help="default: all tasks")
    parser.add_argument("--k", type=int, nargs="+", default=PROTOCOL.budgets, choices=PROTOCOL.budgets,
                        help="default: all three")
    parser.add_argument("--data-seeds", type=int, nargs="+", default=PROTOCOL.data_seeds, choices=PROTOCOL.data_seeds,
                        help="default: all three")
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs",
                        help="holds features/, policies/ and closed_loop.csv")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    use_this_gpu()
    from cosmos_few_shot.benchmarks import make_env
    from cosmos_few_shot.policy import Policy
    from cosmos_few_shot.representations import build_for
    from cosmos_few_shot.rollout import evaluate
    from cosmos_few_shot.train import policy_path, train_policy

    root, table = data_root(args.data), args.out / "closed_loop.csv"
    for (benchmark, task), method in product(chosen_tasks(args.benchmark, args.task), args.methods):
        spec = representation = None
        for k, data_seed in product(args.k, args.data_seeds):
            cell = benchmark, task, method, k, data_seed
            done = finished(table)
            seeds = [s for s in PROTOCOL.eval_seeds if tuple(map(str, (*cell, s))) not in done]
            if not seeds:
                continue
            path = policy_path(args.out, *cell)
            if not path.is_file():
                train_policy(root, args.out / "features", *cell, device=args.device).save(path)
            policy = Policy.load(path, args.device)
            if representation is None or policy.spec != spec:
                spec, representation = policy.spec, build_for(method, policy.spec, args.device)
            for seed in seeds:
                env = make_env(benchmark, task)                 # a new one per seed: see benchmarks/metaworld.py
                outcomes = evaluate(env, lambda frame, states: policy.act(representation(frame, states), states), seed)
                env.close()
                append(table, dict(zip(COLUMNS, (benchmark, task, method, BATCH, k, data_seed, seed, sum(outcomes),
                                                 len(outcomes)))))
                print(f"{benchmark}/{task} {method} k={k} data seed {data_seed}, evaluation seed {seed}: "
                      f"{sum(outcomes)}/{len(outcomes)}", flush=True)
    print(f"all rows are in {table}")


if __name__ == "__main__":
    main()
