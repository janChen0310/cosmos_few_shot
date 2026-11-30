"""Run a trained policy in its simulator (GPU): the number of successful episodes per evaluation seed.

    python scripts/evaluate.py outputs/policies/kitchen/kettle/cosmos_policy_action/k5_ds0.pt

A policy file holds everything else that is needed (task, method, instruction, joint limits).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/evaluate.py`

from cosmos_few_shot.egl import use_this_gpu  # noqa: E402
from cosmos_few_shot.methods import PROTOCOL  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="a policy file of scripts/train.py or run.py")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=PROTOCOL.eval_seeds, help="default: 0 1000")
    parser.add_argument("--episodes", type=int, default=PROTOCOL.episodes_per_eval_seed, help="per evaluation seed")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    use_this_gpu()
    from cosmos_few_shot.benchmarks import make_env
    from cosmos_few_shot.policy import Policy
    from cosmos_few_shot.representations import build_for
    from cosmos_few_shot.rollout import evaluate

    policy = Policy.load(args.policy, args.device)
    representation = build_for(policy.method, policy.spec, args.device)
    for seed in args.eval_seeds:
        env = make_env(policy.benchmark, policy.task)           # a new one per seed: see benchmarks/metaworld.py
        outcomes = evaluate(env, lambda frame, states: policy.act(representation(frame, states), states), seed,
                            args.episodes)
        env.close()
        print(f"{policy.benchmark}/{policy.task} {policy.method} k={policy.k} data seed {policy.data_seed}, "
              f"evaluation seed {seed}: {sum(outcomes)}/{len(outcomes)} episodes succeed", flush=True)


if __name__ == "__main__":
    main()
