"""Tables 1 and 3 of the paper, and the numbers quoted in Secs. 4.1 to 4.3 and A.2.

    python figures/tables.py [--out figures/out]

Reads closed_loop.csv, probe_r2.csv and probe_layer_step.csv in results/.  Writes table1.tex and table3.tex (each
compiles on its own with pdflatex), and table1.json, table3.json and numbers.json (unrounded values).  Prints all of
it, rounded as in the paper.

k is the number of demonstrations per task; a data seed decides which demonstrations are drawn, an evaluation seed which
25 episodes are run.

How a success rate is made:
  1. Per data seed, average over tasks and evaluation seeds, and over k = 5, 10, 25 for "Avg" (also quoted in Sec. 4.1)
     and the numbers of Sec. 4.2.
  2. Take differences between methods, and means over benchmarks, per data seed.
  3. Report the mean and the sample standard deviation of the three per-seed values.
Which evaluation batch feeds which table: table_batch() and BATCHES in cosmos_few_shot/methods.py.

Rates are exact fractions of success counts, and values are rounded only when printed, so two methods tie only if their
success counts are equal.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))     # for `python figures/tables.py`

from cosmos_few_shot.methods import (  # noqa: E402
    BENCHMARK_LABEL, BENCHMARKS, BY_NAME, PROTOCOL, SHORT_LABEL, TABLE1_BLOCKS, TASKS, VISUAL_BASELINES, table_batch)

RESULTS = REPO / "results"
OUT = REPO / "figures" / "out"

Seeds = tuple[Fraction, ...]                # one value per data seed, in percent or in percentage points
Rates = dict[tuple, dict[tuple, Fraction]]  # what load() returns
Probes = dict[tuple, float]                 # what load_probes() returns
Table = dict[tuple, Seeds]                  # cell -> its per-seed values

ACTION, ACTION_NOSTATE = "cosmos_policy_action", "cosmos_policy_action_nostate"
TABLE1_METHODS = [method for block in TABLE1_BLOCKS for method in block]
TABLE1_COLUMNS = list(product(BENCHMARKS, (*PROTOCOL.budgets, None)))       # (benchmark, k); k = None is "Avg"
TABLE3_BLOCKS = {                                                           # heading -> {row id: row label}
    "Gap to R3M": {"mean_over_benchmarks": "Mean over benchmarks", **SHORT_LABEL},
    "MetaWorld, gap to the mean of the five visual baselines": {
        "with_state_rows": ACTION, "without_state_rows": "Same readout without state rows",
        "gain_from_state_rows": "Gain from the state rows"},
}

# In this column of Table 1 three methods have the same success count (48 of 300 episodes) and share 2nd place.  Here
# all three are marked; the table printed in the paper shades only one of them.
TIE_REMARKS: dict[tuple[str, int | None], str] = {("adroit", 5): " (the paper's table shades only DINOv3)"}


# ---------------------------------------------------------------- numbers

def load(path: Path) -> Rates:
    """closed_loop.csv as {(method, benchmark, batch): {(task, k, data seed, evaluation seed): success rate}}.

    Every group must be complete, because a missing or repeated row would silently change an average.
    """
    rates: Rates = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            group = rates.setdefault((row["method"], row["benchmark"], row["batch"]), {})
            cell = row["task"], int(row["k"]), int(row["data_seed"]), int(row["eval_seed"])
            if cell in group:
                raise SystemExit(f"{path}: repeated row {row}")
            group[cell] = Fraction(int(row["successes"]), int(row["episodes"]))
    for (method, benchmark, batch), group in rates.items():
        grid = set(product(BENCHMARKS[benchmark], PROTOCOL.budgets, PROTOCOL.data_seeds, PROTOCOL.eval_seeds))
        if set(group) != grid:
            raise SystemExit(f"{path}: {method} on {benchmark}, batch {batch}: not the full grid of {len(grid)} rows")
    return rates


def load_probes(results: Path) -> Probes:
    """{(method, task): R2} of probe_r2.csv and {(view, step, layer, task): R2} of probe_layer_step.csv."""
    r2: Probes = {}
    with open(results / "probe_r2.csv", newline="") as file:
        for row in csv.DictReader(file):
            r2[row["method"], row["task"]] = float(row["r2"])
    with open(results / "probe_layer_step.csv", newline="") as file:
        for row in csv.DictReader(file):
            r2[row["view"], int(row["step"]), row["layer"], row["task"]] = float(row["r2"])
    return r2


def per_seed(rates: Rates, method: str, benchmark: str, k: int | None = None, batch: str | None = None) -> Seeds:
    """Success rate (%) of each data seed: the mean over tasks and evaluation seeds, and over all budgets if k is None.

    Some methods were evaluated in two batches.  `batch` defaults to the one the tables use.
    """
    batch = batch or table_batch(method, benchmark)
    if (method, benchmark, batch) not in rates:
        raise SystemExit(f"no rows for {method} on {benchmark} in batch {batch}")
    group = rates[method, benchmark, batch]
    return tuple(100 * mean([rate for (_, budget, data_seed, _), rate in group.items()
                             if data_seed == seed and (k is None or budget == k)])
                 for seed in PROTOCOL.data_seeds)


def minus(a: Seeds, b: Seeds) -> Seeds:
    return tuple(x - y for x, y in zip(a, b))


def average(*several: Seeds) -> Seeds:
    """The equal-weight mean of several quantities, per data seed."""
    return tuple(mean(values) for values in zip(*several))


def table1(rates: Rates) -> Table:
    """{(method, benchmark, k): success rates} for the 120 cells of Table 1, row by row."""
    return {(m, b, k): per_seed(rates, m, b, k) for m, (b, k) in product(TABLE1_METHODS, TABLE1_COLUMNS)}


def ranks(cells: Table) -> dict[tuple, int]:
    """Rank of every cell of Table 1 in its column: 1 + the number of strictly better rows, so ties share a rank."""
    means = {cell: mean(seeds) for cell, seeds in cells.items()}
    return {(m, b, k): 1 + sum(means[other, b, k] > value for other in TABLE1_METHODS)
            for (m, b, k), value in means.items()}


def table3(rates: Rates) -> Table:
    """{(row, k): differences in percentage points} for the 21 cells of Table 3, row by row.

    On MetaWorld, cosmos_policy_action comes from round1 and its variant without state rows from round2 (table_batch).
    Sec. 4.2 instead uses the batch that evaluated both together (state_ablation), so its gain differs.
    """
    columns = {}
    for k in PROTOCOL.budgets:
        gap = {b: minus(per_seed(rates, ACTION, b, k), per_seed(rates, "r3m", b, k)) for b in BENCHMARKS}
        baselines = average(*(per_seed(rates, m, "metaworld", k) for m in VISUAL_BASELINES))
        with_state = minus(per_seed(rates, ACTION, "metaworld", k), baselines)
        without = minus(per_seed(rates, ACTION_NOSTATE, "metaworld", k), baselines)
        columns[k] = {"mean_over_benchmarks": average(*gap.values()), **gap, "with_state_rows": with_state,
                      "without_state_rows": without, "gain_from_state_rows": minus(with_state, without)}
    return {(row, k): columns[k][row] for rows in TABLE3_BLOCKS.values() for row in rows for k in PROTOCOL.budgets}


def text_numbers(rates: Rates, r2: Probes) -> list[dict]:
    """The results quoted in Secs. 4.1 to 4.3 and A.2, in reading order, with as many decimals as in the paper."""
    numbers = []

    def add(section: str, name: str, value: Fraction | float, decimals: int = 1) -> None:
        numbers.append({"section": section, "id": name, "value": float(value),
                        "printed": f"{float(value):.{decimals}f}"})

    def success(method: str, benchmark: str, k: int | None = None, batch: str | None = None) -> Fraction:
        return mean(per_seed(rates, method, benchmark, k, batch))

    # Sec. 4.1: success rates (%), at k = 5 averaged over the benchmarks with equal weight, or averaged over k
    for method in ("cosmos_policy_vision", ACTION, "r3m"):
        add("4.1", f"k5_{method}", mean([success(method, b, 5) for b in BENCHMARKS]))
    for benchmark, method in (("metaworld", ACTION), ("kitchen", "cosmos_policy_vision"), ("kitchen", "r3m"),
                              ("adroit", "r3m")):
        add("4.1", f"{benchmark}_{method}", success(method, benchmark))

    # Sec. 4.2: differences (points) between averages over k
    for benchmark in ("metaworld", "kitchen"):
        l08, final = success("cosmos_vlm_l08", benchmark), success("cosmos_vlm", benchmark)
        add("4.2", f"l08_minus_final_{benchmark}", l08 - final)
    for benchmark in BENCHMARKS:
        early, late = (success(f"cosmos_official_step{step}", benchmark) for step in (1, 30))
        add("4.2", f"early_minus_late_{benchmark}", early - late)
    for tokens in ("action", "vision"):     # from the batch that evaluated all four policies together
        with_state, without = (success(f"cosmos_policy_{tokens}{suffix}", "metaworld", batch="state_ablation")
                               for suffix in ("", "_nostate"))
        add("4.2", f"state_gain_{tokens}_metaworld", with_state - without)

    # Sec. 4.3: R2 averaged over the tasks of a benchmark, and at the final layer over all ten tasks
    for method, (benchmark, tasks) in product(("cosmos_policy_vision", "r3m", "cosmos_vlm"), BENCHMARKS.items()):
        add("4.3", f"probe_r2_{method}_{benchmark}", mean([r2[method, task] for task in tasks]), 2)
    for view, step in product(("action", "vision"), (1, 30)):
        values = [r2[view, step, "final", task] for _, task in TASKS]
        add("4.3", f"probe_r2_final_{view}_step{step}", mean(values), 2)

    # A.2: changes (points) from k = 5 to k = 25, and the cells of Table 3 the text repeats
    gap = {cell: mean(seeds) for cell, seeds in table3(rates).items()}
    add("A.2", "metaworld_lead_over_r3m_shrinks", gap["metaworld", 5] - gap["metaworld", 25], 0)
    add("A.2", "adroit_gap_to_r3m_widens", gap["adroit", 5] - gap["adroit", 25], 0)
    add("A.2", "without_state_rows_largest_gap", max(abs(gap["without_state_rows", k]) for k in PROTOCOL.budgets), 0)
    add("A.2", "gain_from_state_rows_k5", gap["gain_from_state_rows", 5])
    add("A.2", "gain_from_state_rows_k25", gap["gain_from_state_rows", 25])
    growth = {m: success(m, "metaworld", 25) - success(m, "metaworld", 5) for m in (ACTION_NOSTATE, *VISUAL_BASELINES)}
    add("A.2", "growth_5_to_25_without_state_rows", growth.pop(ACTION_NOSTATE))
    add("A.2", "growth_5_to_25_visual_baselines_min", min(growth.values()))
    add("A.2", "growth_5_to_25_visual_baselines_max", max(growth.values()))
    return numbers


# ---------------------------------------------------------------- output

def printed(seeds: Seeds, sign: str = "") -> tuple[str, str]:
    """Mean and sample standard deviation with one decimal, as the tables print them; `sign` "+" shows plus signs."""
    return f"{float(mean(seeds)):{sign}.1f}", f"{stdev(seeds):.1f}"


def unrounded(seeds: Seeds) -> dict:
    """What the JSON files hold of a cell."""
    return {"mean": float(mean(seeds)), "sd": stdev(seeds), "per_seed": [float(value) for value in seeds]}


def k_label(k: int | None) -> str:
    return "Avg" if k is None else str(k)


def tie_note(cells: Table) -> str:
    """One sentence for every column of Table 1 in which methods share 1st or 2nd place."""
    rank, sentences = ranks(cells), []
    for (benchmark, k), place in product(TABLE1_COLUMNS, (1, 2)):
        tied = [m for m in TABLE1_METHODS if rank[m, benchmark, k] == place]
        if len(tied) > 1:
            *labels, last = (BY_NAME[m].table_label for m in tied)
            sentences.append(f"{BENCHMARK_LABEL[benchmark]}, k = {k_label(k)}: {', '.join(labels)} and {last} tie for "
                             f"{('1st', '2nd')[place - 1]} at {printed(cells[tied[0], benchmark, k])[0]}"
                             + TIE_REMARKS.get((benchmark, k), "") + ".")
    return " ".join(sentences) or "No ties for 1st or 2nd place."


def tex_label(label: str) -> str:
    """Method ids in typewriter, as in the paper; other labels as they are."""
    return r"\texttt{" + label.replace("_", r"\_") + "}" if "_" in label else label


TABLE1_TEX = r"""% Table 1, written by figures/tables.py.  Packages: booktabs, colortbl, geometry, graphicx, xcolor.
% <ties>
\documentclass{article}
\usepackage[landscape, margin=15mm]{geometry}
\usepackage{booktabs, graphicx}
\usepackage[table]{xcolor}
\definecolor{first}{HTML}{D2C2C0}
\definecolor{second}{HTML}{ECE2E1}
\newcommand{\score}[2]{#1{\scriptsize\,$\pm$\,#2}}             % mean, s.d.
\newcommand{\first}[2]{\cellcolor{first}\score{#1}{#2}}        % best of the column
\newcommand{\second}[2]{\cellcolor{second}\score{#1}{#2}}      % second best
\begin{document}
\begin{table}
  \centering
  \caption{\textbf{Few-shot policy performance.} Closed-loop success (\%) with 5/10/25 demonstrations per task,
    mean $\pm$ s.d.\ over three data seeds; \colorbox{first}{1st} and \colorbox{second}{2nd} mark the top two results
    per column (ties share a mark).}
  \setlength{\tabcolsep}{2pt}
  \renewcommand{\arraystretch}{1.18}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{@{}l*{12}{c}@{}}
    \toprule
    & <benchmarks> \\
    \cmidrule(lr){2-5} \cmidrule(lr){6-9} \cmidrule(lr){10-13}
    Representation & <budgets> \\
<rows>
    \bottomrule
  \end{tabular}}
\end{table}
\end{document}
"""

TABLE3_TEX = r"""% Table 3, written by figures/tables.py.  Packages: booktabs.
\documentclass{article}
\usepackage{booktabs}
\newcommand{\gap}[2]{$#1${\scriptsize\,$\pm$\,#2}}             % mean, s.d.
\begin{document}
\setcounter{table}{2}
\begin{table}
  \centering
  \caption{\textbf{Why \texttt{cosmos\_policy\_action} trails R3M with more demonstrations.} Differences in success rate
    (percentage points) at 5/10/25 demonstrations, mean $\pm$ s.d.\ over three data seeds as in Table~1.
    Top: \texttt{cosmos\_policy\_action} minus R3M, per benchmark and averaged over the three. Bottom (MetaWorld only):
    \texttt{cosmos\_policy\_action} and the same readout without state rows, each minus the mean of the five visual
    baselines; the gain from the state rows is their difference, computed per data seed before rounding.}
  \renewcommand{\arraystretch}{1.18}
  \begin{tabular}{@{}lccc@{}}
    \toprule
    & <budgets> \\
<rows>
    \bottomrule
  \end{tabular}
\end{table}
\end{document}
"""


def table1_tex(cells: Table) -> str:
    rank, rows = ranks(cells), []
    for block in TABLE1_BLOCKS:
        rows.append(r"    \midrule")
        for method in block:
            scores = [{1: r"\first", 2: r"\second"}.get(rank[method, b, k], r"\score")
                      + "{%s}{%s}" % printed(cells[method, b, k]) for b, k in TABLE1_COLUMNS]
            rows.append("    " + " & ".join([tex_label(BY_NAME[method].table_label), *scores]) + r" \\")
    headings = [r"\multicolumn{4}{c}{\textbf{%s}}" % BENCHMARK_LABEL[b] for b in BENCHMARKS]
    return (TABLE1_TEX.replace("<ties>", tie_note(cells)).replace("<benchmarks>", " & ".join(headings))
            .replace("<budgets>", " & ".join(k_label(k) for _, k in TABLE1_COLUMNS)).replace("<rows>", "\n".join(rows)))


def table3_tex(cells: Table) -> str:
    rows = []
    for heading, labels in TABLE3_BLOCKS.items():
        rows += [r"    \midrule", r"    \multicolumn{4}{@{}l}{\emph{%s}} \\" % heading]
        for row, label in labels.items():
            gaps = [r"\gap{%s}{%s}" % printed(cells[row, k], "+") for k in PROTOCOL.budgets]
            rows.append("    " + " & ".join([tex_label(label), *gaps]) + r" \\")
    return (TABLE3_TEX.replace("<budgets>", " & ".join(str(k) for k in PROTOCOL.budgets))
            .replace("<rows>", "\n".join(rows)))


def show(cells1: Table, cells3: Table, numbers: list[dict]) -> None:
    """Print the two tables and the text numbers."""
    print("Table 1: success rate (%) by demonstrations per task (k), mean ± s.d. over the data seeds; "
          "(1), (2): 1st, 2nd per column")
    rank = ranks(cells1)
    for benchmark in BENCHMARKS:
        columns = [column for column in TABLE1_COLUMNS if column[0] == benchmark]
        print(f"\n{BENCHMARK_LABEL[benchmark]:22}" + "".join(f"{k_label(k):>7}{'':11}" for _, k in columns).rstrip())
        for method in TABLE1_METHODS:
            scores = [(*printed(cells1[method, b, k]), {1: "(1)", 2: "(2)"}.get(rank[method, b, k], ""))
                      for b, k in columns]
            print(f"{BY_NAME[method].table_label:22}"
                  + "".join(f"{m:>7} ± {sd:>4} {mark:3}" for m, sd, mark in scores).rstrip())
    print(f"\n{tie_note(cells1)}")

    print("\nTable 3: differences in points, mean ± s.d. over the data seeds, at k = 5, 10, 25")
    for heading, labels in TABLE3_BLOCKS.items():
        print(f"\n{heading}")
        for row, label in labels.items():
            gaps = [printed(cells3[row, k], "+") for k in PROTOCOL.budgets]
            print(f"  {label:34}" + "".join(f"{m:>7} ± {sd:>4}  " for m, sd in gaps).rstrip())

    print("\nThe state gains that Sec. 4.2 quotes (below) come from another evaluation batch (state_ablation).")

    print("\nNumbers in the text")
    for n in numbers:
        print(f"  Sec. {n['section']:4} {n['id']:40} {n['printed']:>5}   ({n['value']:.4f})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="folder to write to")
    args = parser.parse_args(argv)

    rates = load(RESULTS / "closed_loop.csv")
    cells1, cells3, numbers = table1(rates), table3(rates), text_numbers(rates, load_probes(RESULTS))
    rank = ranks(cells1)
    json1 = [{"method": m, "benchmark": b, "k": k_label(k), "batch": table_batch(m, b), **unrounded(seeds),
              "rank": rank[m, b, k]} for (m, b, k), seeds in cells1.items()]
    json3 = [{"row": row, "k": k_label(k), **unrounded(seeds)} for (row, k), seeds in cells3.items()]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("table1.tex", table1_tex(cells1)), ("table3.tex", table3_tex(cells3)),
                       ("table1.json", json.dumps(json1, indent=1) + "\n"),
                       ("table3.json", json.dumps(json3, indent=1) + "\n"),
                       ("numbers.json", json.dumps(numbers, indent=1) + "\n")):
        (args.out / name).write_text(text, encoding="utf-8")
    show(cells1, cells3, numbers)
    print(f"\nwrote table1 and table3 (.tex, .json) and numbers.json to {args.out}")


if __name__ == "__main__":
    main()
