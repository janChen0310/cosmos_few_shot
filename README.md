# Cosmos as a Few-Shot Robot Learner

Code for the paper [*Cosmos as a Few-Shot Robot Learner*](https://arxiv.org/abs/2612.05803) (CoRL 2026 Workshop
*Do Robots Need World Models?*). The data are on Hugging Face:
[JanChen001/cosmos_few_shot](https://huggingface.co/datasets/JanChen001/cosmos_few_shot).

## 1. Install

Linux with an NVIDIA GPU (40 GB for the Cosmos methods; driver for CUDA 12.8) and [uv](https://docs.astral.sh/uv/) on
the `PATH`:

```bash
git clone https://github.com/janChen0310/cosmos_few_shot.git && cd cosmos_few_shot
bash external/fetch.sh                        # cosmos-framework, R3M and TIPS at the paper's commits
cd external/cosmos-framework
uv sync --frozen --python 3.13 --group cu128-train
uv pip install --python .venv/bin/python -r ../../requirements-gpu.txt
cd ../.. && source external/cosmos-framework/.venv/bin/activate
```

The model weights are downloaded on first use, except TIPSv2's: the error message says which file to put where.

## 2. Download the data

```python
from huggingface_hub import snapshot_download

snapshot_download("JanChen001/cosmos_few_shot", repo_type="dataset", local_dir="data")
```

```bash
for f in data/demos/*/*.tar; do tar -xf "$f" -C "$(dirname "$f")"; done
```

## 3. Closed-loop experiments (Tables 1 and 3, Fig. 1)

Extract the features of the training windows, then train and evaluate the policies of every budget (k = 5, 10, 25),
data seed (0, 1, 2) and evaluation seed (0, 1000):

```bash
python scripts/extract.py --source cosmos_policy --benchmark kitchen
python scripts/run.py --methods cosmos_policy_action cosmos_policy_vision --benchmark kitchen
```

`--benchmark` is `metaworld`, `kitchen` or `adroit`; without it, `run.py` does all ten tasks. The sources and the
methods they serve:

| `extract.py --source` | `run.py --methods` |
|---|---|
| `r3m`, `tipsv2`, `resnet50`, `dinov2`, `dinov3` | the same names |
| (none) | `proprio` |
| `cosmos_vlm` | `cosmos_vlm`, `cosmos_vlm_l08`, `cosmos_vlm_l17`, `cosmos_vlm_l26`, `cosmos_vlm_concat` |
| `cosmos_policy` | `cosmos_policy_action`, `cosmos_policy_vision` |
| `cosmos_policy_nostate` | `cosmos_policy_action_nostate`, `cosmos_policy_vision_nostate` |
| `cosmos_official` | `cosmos_official_step1`, `cosmos_official_step30` |

The rows go to `outputs/closed_loop.csv`. Once a method has all its rows on a benchmark, this prints its cell of
Table 1:

```python
from pathlib import Path
from statistics import mean, stdev
from figures.tables import load, per_seed

seeds = per_seed(load(Path("outputs/closed_loop.csv")), "cosmos_policy_action", "kitchen", k=5, batch="rerun")
print(f"{float(mean(seeds)):.1f} ± {stdev(seeds):.1f}")
```

## 4. Probes (Fig. 2) and UMAP (Fig. 3)

```bash
python scripts/probe.py                                                    # Fig. 2a
python scripts/extract.py --source cosmos_policy_map --benchmark kitchen   # Fig. 2b, 2c: also metaworld and adroit
python scripts/probe.py --maps outputs/maps
python figures/fig3.py --refit                                             # Fig. 3, in the environment of results/
```

## 5. Latency (Table 2)

On an otherwise idle GPU, three runs of each method's policy for MetaWorld hammer (k = 5, data seed 0) from step 3:

```bash
policy=outputs/policies/metaworld/hammer/cosmos_policy_action/k5_ds0.pt
for run in 0 1 2; do python scripts/latency.py $policy --run $run; done
```

## Results

The results of all the paper's experiments are in [`results/`](results/).

## Citation

```bibtex
@inproceedings{chen2026cosmos,
  title     = {Cosmos as a Few-Shot Robot Learner},
  author    = {Chen, Zhuoyang and Cao, Jiahang and Guo, Hanzhong and Zheng, Qihao and Song, Chunfeng and
               Luo, Ping and Luo, Andrew F.},
  booktitle = {CoRL 2026 Workshop: Do Robots Need World Models?},
  year      = {2026},
  url       = {https://arxiv.org/abs/2612.05803}
}
```
