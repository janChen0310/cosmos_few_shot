# Results

The results of the paper's experiments. The scripts in [`figures/`](../figures/) draw the paper's tables and figures
from them, on a CPU in seconds. In the repository root (Python 3.11 to 3.14):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python figures/tables.py
```

| command | makes | reads |
|---|---|---|
| `python figures/tables.py` | Tables 1 and 3, the numbers of Secs. 4.1 to 4.3 and A.2 | `closed_loop.csv`, `probe_r2.csv`, `probe_layer_step.csv` |
| `python figures/tab_latency.py` | Table 2, the numbers of Sec. A.1 | `latency_runs.csv` |
| `python figures/fig1.py` | Fig. 1 | `closed_loop.csv` |
| `python figures/fig2.py` | Fig. 2 | `probe_r2.csv`, `probe_layer_step.csv` |
| `python figures/fig3.py` | Fig. 3 | `umap_kitchen.npz` |

The output goes to `figures/out/`. One mark differs from the printed Table 1: on Adroit at k = 5, three methods are
tied for second place (TIPSv2, DINOv3, `cosmos_vlm_concat`, 16.0); `figures/tables.py` shades all three, the paper only
DINOv3.

`closed_loop_round2_controls.csv` is a second evaluation of some of the same policies; no number of the paper uses it.

These files are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
