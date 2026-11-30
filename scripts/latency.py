"""Time one policy query: observation in, action chunk out (Table 2; GPU).

    python scripts/latency.py outputs/policies/metaworld/hammer/cosmos_policy_action/k5_ds0.pt --run 0

Runs one episode of the policy's task (63 queries on MetaWorld) and appends a row to outputs/latency_runs.csv in the
format of results/latency_runs.csv.  Give every run its own process: a run includes a fresh load of the model.  Nothing
else should run on the GPU.

`representation_ms` is the time from the frame and the robot states to the features, `mlp_ms` the policy's MLP.  The
first five queries warm up and are left out.  Expect totals 1 to 6 ms below Table 2's, most visible for `proprio` and
the fast encoders: the paper's code copied the tokens to the CPU, collated them into a batch, copied it back and
averaged it, and counted all but the first copy in the second part.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/latency.py`

from cosmos_few_shot.data import REPO  # noqa: E402
from cosmos_few_shot.egl import use_this_gpu  # noqa: E402

COLUMNS = ("method", "run", "gpu", "queries", "total_ms", "representation_ms", "mlp_ms")
WARM_UP = 5


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="a policy file of scripts/train.py or run.py")
    parser.add_argument("--run", type=int, default=0, help="index of the run; also the seed of its episode")
    parser.add_argument("--out", type=Path, default=REPO / "outputs", help="holds latency_runs.csv")
    args = parser.parse_args(argv)

    use_this_gpu()
    import torch

    from cosmos_few_shot.benchmarks import make_env
    from cosmos_few_shot.policy import Policy
    from cosmos_few_shot.representations import build_for
    from cosmos_few_shot.rollout import run_episode

    policy = Policy.load(args.policy)
    representation = build_for(policy.method, policy.spec)
    times: list[tuple[float, float]] = []

    def now() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def act(frame, states):
        start = now()
        features = representation(frame, states)
        middle = now()
        chunk = policy.act(features, states)
        times.append((middle - start, now() - middle))
        return chunk

    env = make_env(policy.benchmark, policy.task)
    run_episode(env, act, seed=args.run)
    env.close()

    representation_ms, mlp_ms = (1000 * mean(part) for part in zip(*times[WARM_UP:]))
    row = (policy.method, args.run, torch.cuda.get_device_name(0), len(times) - WARM_UP,
           *(f"{x:.4f}" for x in (representation_ms + mlp_ms, representation_ms, mlp_ms)))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "latency_runs.csv").open("a", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if not file.tell():
            writer.writerow(COLUMNS)
        writer.writerow(row)
    print(f"{policy.method}: {representation_ms + mlp_ms:.1f} ms per query "
          f"({representation_ms:.1f} representation, {mlp_ms:.1f} MLP), {len(times) - WARM_UP} queries")


if __name__ == "__main__":
    main()
