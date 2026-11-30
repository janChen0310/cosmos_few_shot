"""Table 2 of the paper (inference latency) and the numbers quoted in A.1.

    python figures/tab_latency.py [--out figures/out]

Reads results/latency_runs.csv.  Writes table2.tex (compiles on its own with pdflatex), table2.json and numbers_a1.json
(unrounded values).  Prints all of it, rounded as in the paper.

Every row of the CSV is one run of a method: the mean wall-clock time (ms) of a policy query over 58 of the 63 queries
of an episode (the first five are warm-up), split into computing the representation and pooling + MLP.  Variants that
differ only in the layers read or in the two state rows share one row of the table, which pools their runs and reports
their mean and sample standard deviation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))     # for `python figures/tab_latency.py`

from cosmos_few_shot.methods import BY_NAME, LATENCY_FAMILIES  # noqa: E402
from figures.tables import tex_label  # noqa: E402

RESULTS = REPO / "results"
OUT = REPO / "figures" / "out"

TIMES = ("total_ms", "representation_ms", "mlp_ms")


# ---------------------------------------------------------------- numbers

def load(path: Path) -> dict[str, list[dict[str, float]]]:
    """latency_runs.csv as {method: [one dict per run, with its times and the number of queries they average]}."""
    runs: dict[str, list[dict[str, float]]] = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            runs.setdefault(row["method"], []).append({key: float(row[key]) for key in (*TIMES, "queries")})
    return runs


def table2(runs: dict[str, list[dict[str, float]]]) -> list[dict]:
    """The ten rows of Table 2, plus the mean times of the two parts of a query."""
    rows = []
    for label, methods in LATENCY_FAMILIES:
        pooled = [run for method in methods for run in runs[method]]
        rows.append({"label": label, "methods": list(methods), "runs": len(pooled),
                     "mean": mean(run["total_ms"] for run in pooled), "sd": stdev(run["total_ms"] for run in pooled),
                     "representation_ms": mean(run["representation_ms"] for run in pooled),
                     "mlp_ms": mean(run["mlp_ms"] for run in pooled)})
    return rows


def text_numbers(runs: dict[str, list[dict[str, float]]], rows: list[dict]) -> list[dict]:
    """The results quoted in A.1, in reading order, printed with as many decimals as in the paper."""
    numbers = []

    def add(name: str, value: float, decimals: int) -> None:
        numbers.append({"section": "A.1", "id": name, "value": value, "printed": f"{value:.{decimals}f}"})

    def of_method(method: str, time: str) -> float:
        return mean(run[time] for run in runs[method])

    latency = {row["methods"][0]: row["mean"] for row in rows}     # by the first method of the row
    families = [[of_method(method, "total_ms") for method in row["methods"]] for row in rows]
    policy = [latency["cosmos_policy_vision"], latency["cosmos_policy_action"]]
    baselines = [row["mean"] for row in rows if BY_NAME[row["methods"][0]].mode == "baseline"]
    mlp = [of_method(method, "mlp_ms") for method in runs]

    add("queries_per_run", mean(run["queries"] for method in runs for run in runs[method]), 0)
    add("largest_spread_within_a_family_ms", max(max(family) - min(family) for family in families), 1)
    add("reasoner_ms", latency["cosmos_vlm"], 1)
    add("policy_min_ms", min(policy), 0)
    add("policy_max_ms", max(policy), 0)
    add("slowest_baseline_ms", max(baselines), 1)
    add("pooling_and_mlp_min_ms", min(mlp), 0)
    add("pooling_and_mlp_max_ms", max(mlp), 0)
    add("full_denoising_s", latency["cosmos_official_step30"] / 1000, 2)
    add("full_denoising_over_policy_action", latency["cosmos_official_step30"] / latency["cosmos_policy_action"], 0)
    return numbers


# ---------------------------------------------------------------- output

TABLE2_TEX = r"""% Table 2, written by figures/tab_latency.py.  Packages: booktabs.
\documentclass{article}
\usepackage{booktabs}
\newcommand{\score}[2]{#1{\scriptsize\,$\pm$\,#2}}             % mean, s.d.
\begin{document}
\setcounter{table}{1}
\begin{table}
  \centering
  \caption{\textbf{Inference latency.} Wall-clock time (ms) of one policy query at batch size 1, mean $\pm$ s.d.\ over
    three independent runs. Full denoising runs all 30 steps of the Cosmos3 sampler and reads action tokens at the last
    one (Late (30) in Fig.~1b).}
  \renewcommand{\arraystretch}{1.18}
  \begin{tabular}{@{}lr@{}}
    \toprule
    Representation & Latency (ms) \\
<rows>
    \bottomrule
  \end{tabular}
\end{table}
\end{document}
"""


def table2_tex(rows: list[dict]) -> str:
    """Baselines, one-pass Cosmos readouts and full denoising are separated by rules, as in the paper."""
    lines, group = [], None
    for row in rows:
        mode = BY_NAME[row["methods"][0]].mode
        part = mode if mode in ("baseline", "sampler") else "cosmos"
        if part != group:
            lines.append(r"    \midrule")
            group = part
        lines.append(rf"    {tex_label(row['label'])} & \score{{{row['mean']:.1f}}}{{{row['sd']:.1f}}} \\")
    return TABLE2_TEX.replace("<rows>", "\n".join(lines))


def show(rows: list[dict], numbers: list[dict]) -> None:
    """Print the table and the text numbers."""
    print("Table 2: latency of one query (ms), mean ± s.d. over the pooled runs, and the mean of its two parts\n")
    print(f"{'':28}{'runs':>4}{'latency':>17}{'representation':>17}{'pooling + MLP':>16}")
    for row in rows:
        print(f"{row['label']:28}{row['runs']:4}{row['mean']:10.1f} ± {row['sd']:4.1f}"
              f"{row['representation_ms']:17.1f}{row['mlp_ms']:16.1f}")
    print("\nNumbers in the text")
    for n in numbers:
        print(f"  Sec. {n['section']:4} {n['id']:38} {n['printed']:>5}   ({n['value']:.4f})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="folder to write to")
    args = parser.parse_args(argv)

    runs = load(RESULTS / "latency_runs.csv")
    rows = table2(runs)
    numbers = text_numbers(runs, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("table2.tex", table2_tex(rows)), ("table2.json", json.dumps(rows, indent=1) + "\n"),
                       ("numbers_a1.json", json.dumps(numbers, indent=1) + "\n")):
        (args.out / name).write_text(text, encoding="utf-8")
    show(rows, numbers)
    print(f"\nwrote table2 (.tex, .json) and numbers_a1.json to {args.out}")


if __name__ == "__main__":
    main()
