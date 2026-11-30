"""Extract the frozen features of a task's training windows (GPU).

    python scripts/extract.py --source cosmos_policy --benchmark kitchen --task kettle

A source is one run of a model over the windows that at least one policy of the paper trains on.  It writes one file per
method that reads it (the reasoner methods share one):

    outputs/features/<benchmark>/<task>/<method>.npz     names, X float32 [window, dim], or [window, layer, 4096] with
                                                         layers; meta (JSON): how the features were made

    --source cosmos_policy_map (Fig. 2b and 2c) instead writes, for every sampler step and layer of policy mode,
    outputs/maps/<benchmark>/<task>/action.npy, vision.npy   float16 [step, layer, window, 4096], 18 MB per window
    outputs/maps/<benchmark>/<task>/index.npz                names, steps, timesteps, sigmas, layers

Every finished window is kept in a .parts folder until its task is done, and finished tasks are skipped, so an
interrupted run continues where it stopped.  To extract a task again, delete its files.  The Cosmos sources need a 40 GB
GPU and the environment of README.md (step 1).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python scripts/extract.py`

from cosmos_few_shot.data import REPO, data_root, task_dir  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, LAYERS, SOURCES, TASKS, chosen_tasks  # noqa: E402
from cosmos_few_shot.splits import union_windows  # noqa: E402

MAP = "cosmos_policy_map"
ALL_LAYERS = (*(f"layer_{i:02d}" for i in range(36)), "final")

Arrays = dict[str, np.ndarray]


def observation(root: Path, benchmark: str, task: str, window: dict) -> tuple[np.ndarray, np.ndarray]:
    """(frame uint8 [256, 256, 3], robot states [2, P]) of a training window."""
    from PIL import Image

    folder = task_dir(root, benchmark, task)
    with Image.open(folder / window["cosmos_sample"]["vision_path"]) as image:
        frame = np.asarray(image.convert("RGB"))
    return frame, np.load(folder / window["sidecars"]["q_hist"])


def map_of(spec) -> Callable[[np.ndarray, np.ndarray], Arrays]:
    """(frame, states) -> token means at every sampler step and layer, {view: float16 [step, layer, 4096]}."""
    from cosmos_few_shot.cosmos import policy
    from cosmos_few_shot.cosmos.model import load_cosmos

    model, steps = load_cosmos(), range(1, policy.SAMPLER_STEPS + 1)

    def run(frame: np.ndarray, states: np.ndarray) -> Arrays:
        rows = policy.scale_states(states, spec.state_low, spec.state_high)
        batch = policy.make_batch(model, frame, spec.prompt, spec.fps, spec.action_channels, rows)
        means, timesteps = policy.official_sampler(model, batch, ALL_LAYERS, steps)
        return {view: x.cpu().numpy().astype(np.float16) for view, x in means.items()} | {
            "timesteps": np.array(timesteps, dtype=np.float32)}

    return run


def features_of(spec) -> Callable[[np.ndarray, np.ndarray], Arrays]:
    """(frame, states) -> {feature file: float32 [dim] or [layer, 4096]}."""
    from cosmos_few_shot.representations import build

    representation = build(spec)
    return lambda frame, states: {name: x.cpu().numpy() for name, x in representation(frame, states).items()}


def extract_windows(root: Path, benchmark: str, task: str, source: str, spec, parts: Path) -> list[str]:
    """Write one .npz per window to `parts`, skipping those that are there; returns the window ids."""
    windows = union_windows(root, benchmark, task)
    todo = [window for window in windows if not (parts / f"{window['name']}.npz").is_file()]
    print(f"{benchmark}/{task} {source}: {len(todo)} of {len(windows)} windows to extract", flush=True)
    stamp, text = parts / "spec.json", json.dumps(spec.to_dict())
    if stamp.is_file() and stamp.read_text() != text:
        raise SystemExit(f"{parts} holds windows that were extracted with another prompt or other limits: delete it")
    if todo:
        parts.mkdir(parents=True, exist_ok=True)
        stamp.write_text(text)
        run = (map_of if source == MAP else features_of)(spec)
        start = time.perf_counter()
        for i, window in enumerate(todo, 1):
            arrays = run(*observation(root, benchmark, task, window))
            if not all(np.isfinite(x).all() for x in arrays.values()):
                raise SystemExit(f"{window['name']}: non-finite features")
            partial = parts / f"partial-{os.getpid()}.npz"     # not shared with a second run of the same task
            np.savez(partial, **arrays)
            partial.replace(parts / f"{window['name']}.npz")
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}, {i / (time.perf_counter() - start):.1f} windows/s", flush=True)
    return [window["name"] for window in windows]


def write_features(source: str, spec, names: list[str], parts: Path, folder: Path) -> None:
    for file in SOURCES[source]:
        X = np.stack([np.load(parts / f"{name}.npz")[file] for name in names])
        meta = {"method": file, "spec": spec.to_dict()}
        layers = {"layers": np.array(LAYERS)} if X.ndim == 3 else {}
        np.savez(folder / f"{file}.npz", names=np.array(names), X=X, meta=json.dumps(meta), **layers)
        print(f"wrote {folder / file}.npz {X.shape}", flush=True)


def write_maps(names: list[str], parts: Path, folder: Path) -> None:
    from cosmos_few_shot.cosmos.policy import noise_levels

    first = np.load(parts / f"{names[0]}.npz")
    n_steps, n_layers, dim = first["action"].shape
    for view in ("action", "vision"):
        out = np.lib.format.open_memmap(folder / f"{view}.npy", mode="w+", dtype=np.float16,
                                        shape=(n_steps, n_layers, len(names), dim))
        for i, name in enumerate(names):
            out[:, :, i] = np.load(parts / f"{name}.npz")[view]
        out.flush()
    np.savez(folder / "index.npz", names=np.array(names), steps=np.arange(1, n_steps + 1),
             timesteps=first["timesteps"], sigmas=noise_levels(), layers=np.array(ALL_LAYERS))
    print(f"wrote {folder}/action.npy, vision.npy and index.npz", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, choices=[*SOURCES, MAP])
    parser.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    parser.add_argument("--task", choices=[task for _, task in TASKS], help="default: all tasks of the benchmark")
    parser.add_argument("--data", help="dataset folder (default: $COSMOS_FEW_SHOT_DATA, else data/ in the repository)")
    parser.add_argument("--out", type=Path, default=REPO / "outputs", help="holds features/ and maps/")
    args = parser.parse_args(argv)

    from cosmos_few_shot.representations import Spec, make_spec

    root = data_root(args.data)
    out = args.out / ("maps" if args.source == MAP else "features")
    files = [f"{file}.npz" for file in SOURCES.get(args.source, ())] or ["action.npy", "vision.npy", "index.npz"]
    for _, task in chosen_tasks(args.benchmark, args.task):
        folder = out / args.benchmark / task
        parts = folder / f"{args.source}.parts"
        spec = make_spec(args.source, root, args.benchmark, task)
        if not parts.exists() and all((folder / file).is_file() for file in files):
            with np.load(folder / files[-1]) as file:
                same = file["names"].tolist() == [row["name"] for row in union_windows(root, args.benchmark, task)]
                if "meta" in file.files:
                    stored = json.loads(str(file["meta"])).get("spec")
                    if stored is None:
                        raise SystemExit(f"{folder / files[-1]} was not written by scripts/extract.py: choose another "
                                         "--out")
                    same &= Spec.from_dict(stored) == spec
            if not same:
                raise SystemExit(f"{folder / files[-1]} holds other windows or was made with another prompt: delete it "
                                 "or choose another --out")
            print(f"{args.benchmark}/{task} {args.source}: already extracted", flush=True)
            continue
        names = extract_windows(root, args.benchmark, task, args.source, spec, parts)
        if args.source == MAP:
            write_maps(names, parts, folder)
        else:
            write_features(args.source, spec, names, parts, folder)
        shutil.rmtree(parts)


if __name__ == "__main__":
    main()
