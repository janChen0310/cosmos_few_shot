"""Fig. 3: UMAP of the Franka Kitchen frames, one panel per representation.

    python figures/fig3.py                        draw results/umap_kitchen.npz to figures/out/fig3.pdf and fig3.png
    python figures/fig3.py --refit [--data DIR]   recompute the coordinates from the dataset's features, then draw them

Every panel is a separate UMAP fit to the same 1,562 frames, so distances in two panels cannot be compared.  The first
frame of every demonstration is left out: all Kitchen demonstrations start from the same scene and robot state, and
UMAP would place these near-duplicates on islands away from the trajectories they belong to.

--refit needs umap-learn 0.5.12 and scipy >= 1.17 besides matplotlib, and the dataset's features/kitchen/.  It writes
figures/out/umap_kitchen.npz and says whether each panel equals the released one.  On our x86-64 Linux machine it does,
bit for bit, with and without AVX-512.  UMAP amplifies rounding differences, so other hardware or package versions can
give a different layout.

The paper's figure was drawn with matplotlib 3.11.2.  Version 3.10.8, which Figs. 1 and 2 need, draws the same points
and moves the titles and the legend by at most about half a point in x and y.
"""
from __future__ import annotations

import argparse
import inspect
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the repository root, for `python figures/fig3.py`

from cosmos_few_shot.data import REPO, data_root, feature_matrix, parse_window_id  # noqa: E402
from cosmos_few_shot.methods import BENCHMARKS, BY_NAME  # noqa: E402
from cosmos_few_shot.probe import standardize  # noqa: E402
from figures.style import COLORS, save_figure, use_font  # noqa: E402

RELEASED = REPO / "results" / "umap_kitchen.npz"
OUT = REPO / "figures" / "out"

PANELS = ("cosmos_policy_action", "cosmos_policy_vision", "r3m", "dinov2")     # left to right, top to bottom
TASK_COLOR = dict(zip(BENCHMARKS["kitchen"], COLORS.values()))                 # the paper's three colors, by task
INK, FRAME = "#343434", "#d1cec8"                                              # text, panel frames

# Layout on the figure's 804 x 752 px canvas at 305 px per inch: each panel's (left, top, right, bottom) and the
# vertical center of the legend, in px from the top left corner.
WIDTH, HEIGHT, PPI = 804, 752, 305
PANEL_BOXES = ((35, 55, 385, 318), (427, 55, 777, 318), (35, 372, 385, 635), (427, 372, 777, 635))
LEGEND_Y = 693.5

UMAP_PARAMETERS = {
    "n_neighbors": 30, "min_dist": 0.5, "metric": "euclidean", "random_state": 0, "n_jobs": 1,
    # UMAP computes a and b from min_dist with a least-squares fit.  CPUs with and without AVX-512 agree only on the
    # first ten digits, and the layout depends on all of them, so the values behind the released coordinates are set
    # here.  With a and b given, UMAP ignores min_dist: delete them to try another min_dist.
    "a": 0.5830300203414425, "b": 1.3341669924314914,
}


# ---------------------------------------------------------------- drawing

def load_coordinates(path: Path) -> dict[str, np.ndarray]:
    """The arrays of an umap_kitchen.npz: names, task and frame_idx [N], and one [N, 2] array per panel."""
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def make_figure(table: dict[str, np.ndarray]):
    """The matplotlib figure: one scatter per panel, colored by task, and a legend below."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    matplotlib.rcdefaults()                              # do not depend on the user's matplotlibrc
    use_font()
    fig = Figure(figsize=(WIDTH / PPI, HEIGHT / PPI))
    for method, (left, top, right, bottom) in zip(PANELS, PANEL_BOXES):
        ax = fig.add_axes((left / WIDTH, 1 - bottom / HEIGHT, (right - left) / WIDTH, (bottom - top) / HEIGHT))
        for task, color in TASK_COLOR.items():
            x, y = table[method][table["task"] == task].T
            ax.scatter(x, y, s=0.9, color=color, alpha=0.85, lw=0)
        ax.set_aspect("equal", adjustable="datalim")     # one unit is equally long on both axes of a panel
        ax.margins(0.06)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(color=FRAME, linewidth=0.47)
        ax.set_title(BY_NAME[method].figure_label, fontsize=9.7, fontweight="bold", color=INK, pad=3.0)
    handles = [Line2D([], [], marker="o", ls="", color=color, markersize=3.5, markeredgewidth=0,
                      label=task.replace("-", " ").capitalize()) for task, color in TASK_COLOR.items()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1 - LEGEND_Y / HEIGHT), ncol=len(handles),
               frameon=False, fontsize=7.9, labelcolor=INK, handlelength=0.8, handletextpad=0.4, columnspacing=1.3,
               borderaxespad=0.0, borderpad=0.0)
    return fig


# ---------------------------------------------------------------- refitting

def kitchen_frames(root: Path, method: str) -> tuple[np.ndarray, np.ndarray]:
    """(names, features) of the Kitchen frames, without the first frame of each demonstration.

    The rows are grouped by task, in the order of BENCHMARKS, and sorted by window id within a task.
    """
    names, features = [], []
    for task in BENCHMARKS["kitchen"]:
        ids, X = feature_matrix(root, "kitchen", task, method)
        rows = [i for i in np.argsort(ids) if parse_window_id(ids[i])[1] > 0]
        names.append(ids[rows])
        features.append(X[rows])
    return np.concatenate(names), np.concatenate(features)


@contextmanager
def seeded_eigsh() -> Iterator[None]:
    """Within the block, scipy.sparse.linalg.eigsh gets a fresh numpy.random.default_rng(0) on every call.

    UMAP starts from a spectral layout computed with eigsh.  The solver draws random vectors when it has to restart,
    from an unseeded generator unless it is given one, so UMAP's own random_state does not cover them.  None of the
    four fits restarts; the seed makes sure that a fit could not vary from run to run if it did.
    """
    import scipy
    from scipy.sparse import linalg

    eigsh = linalg.eigsh
    if "rng" not in inspect.signature(eigsh).parameters:
        raise SystemExit(f"--refit needs scipy >= 1.17 to seed eigsh (found scipy {scipy.__version__})")
    linalg.eigsh = lambda *args, **kwargs: eigsh(*args, **{**kwargs, "rng": np.random.default_rng(0)})
    try:
        yield
    finally:
        linalg.eigsh = eigsh


def fit_umap(X: np.ndarray) -> np.ndarray:
    """The 2-D UMAP coordinates (float32) of the rows of X, whose columns are scaled as for the probe."""
    try:
        from umap import UMAP
    except ImportError as error:
        raise SystemExit(f"--refit needs umap-learn ({error}): pip install 'umap-learn==0.5.12' "
                         "'scipy>=1.17'") from error

    scaled, _ = standardize(X, X)
    with seeded_eigsh():
        return np.asarray(UMAP(**UMAP_PARAMETERS).fit_transform(scaled), dtype=np.float32)


def refit(root: Path, released: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fit every panel to the dataset's features; exit if its Kitchen frames are not those of `released`."""
    table = {key: released[key] for key in ("names", "task", "frame_idx")}
    for method in PANELS:
        names, X = kitchen_frames(root, method)
        if not np.array_equal(names, released["names"]):
            raise SystemExit(f"{root}: the Kitchen frames of {method} are not those of {RELEASED.name}")
        print(f"{method}: fitting {len(X)} frames x {X.shape[1]} features", flush=True)
        table[method] = fit_umap(X)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refit", action="store_true", help="recompute the coordinates from the dataset's features")
    parser.add_argument("--data", help="dataset folder for --refit (default: $COSMOS_FEW_SHOT_DATA, else data/ in the "
                        "repository)")
    args = parser.parse_args(argv)

    table = released = load_coordinates(RELEASED)
    if args.refit:
        table = refit(data_root(args.data), released)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / RELEASED.name, **table)
        print(f"wrote {OUT / RELEASED.name}")
        for method in PANELS:
            same = np.array_equal(table[method], released[method])
            print(f"  {method}: {'identical to' if same else 'DIFFERENT from'} the released coordinates")
    save_figure(make_figure(table), OUT / "fig3", PPI)


if __name__ == "__main__":
    main()
