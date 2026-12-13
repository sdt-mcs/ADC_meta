# ADC-META

Code, trained models and evaluation results for

> J. Zhu, B. Zhou, W. Xu, H. Wang, "Congestion-Aware DAG Offloading in Cloud–Edge–End IoT Systems via Adaptive Meta-Reinforcement Learning," IEEE Internet of Things Journal (under review).

## Layout

| Path | Contents | Paper |
|---|---|---|
| repository root | Multi-edge code (N edge servers) and its evaluation scripts (`paired_eval.py`, `analyze_ccsm_ordering.py`, `eval_congestion_e3_*.py`) | Sections V-G, V-H (N = 3) |
| `n1/code/` | Single-edge (N = 1) versions of `baseline.py`, `config.py`, `env.py`, `model.py`, `main.py` | Sections V-B to V-F |
| `n1/checkpoints/` | Trained single-edge models (see below) | Tables III–IV, Figs. 2, 4 |
| `n1/scripts/` | Paired evaluation, training and plotting scripts for the single-edge results | |
| `n1/results/` | Raw outputs of those scripts (JSON) | |

The other modules (`evaluate.py`, `meta_trainer.py`, `ppo.py`, `daggen_py.py`) are shared and imported from the root; every script in `n1/scripts/` sets the import path itself (`n1/code` first, then the root), so it can be run from any directory.

## Requirements

Python 3.9+, PyTorch, NumPy, Matplotlib. The checkpoints were saved with PyTorch < 2.6; with PyTorch ≥ 2.6 set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before running.

## Single-edge checkpoints (`n1/checkpoints/`)

| File | Model |
|---|---|
| `model_iter1750.pt` | ADC-META, released model (seed 42) |
| `ablation_no_ccsm.pt` | w/o CCSM (seed 42) |
| `ablation_fixed_eps.pt` | Fixed-ε_in (seed 42) |
| `static_ppo_s42_iter2000.pt` | Static PPO baseline (seed 42) |
| `seeds/{full,fixed,noccsm}_s{1,2}_iter1750.pt` | Two further training seeds of each variant |
| `seeds/static_s1_iter1750.pt`, `seeds/static_s2_iter2000.pt` | Static PPO, seeds 1 and 2 (better of iterations 1,750 and 2,000) |

## Reproducing the single-edge results

Evaluation protocol: every method is evaluated on identical instances (environment seed 1000 + i for DAG i), adaptation rollouts are seeded per (DAG, K, repeat), the adaptation learning rate is 0.001, and differences are reported with paired bootstrap intervals.

| Paper item | Command | Output |
|---|---|---|
| Table III, Table IV (w/o CCSM, Fixed-ε_in), Fig. 4(a) | `python n1/scripts/y2_paired_eval.py` | `y2_out.json` |
| Fig. 2 (congestion regimes) | `python n1/scripts/y3_paired_eval.py` | `y3_out.json` |
| Fig. 4(b) (task scale, paired part "Z2"); old-protocol check of Fig. 2 ("Z1") | `python n1/scripts/z_checks.py` | `z_checks.json` |
| Three-seed ranges; Static PPO rows of Tables III–IV | `python n1/scripts/y4_seed_eval.py` | `y4_out.json` |
| Section V-H, HEFT with realised state (oracle) | `python n1/scripts/oracle_heft_eval.py` | `oracle_heft.json` |
| Figs. 2, 4, 6 | `python n1/scripts/plot_figs.py` | `n1/results/figures/` |
| Training (any variant / seed) | `python n1/scripts/train_seed.py --variant {full,fixed,noccsm,static} --seed S --out DIR` | `DIR/checkpoints/`, `DIR/per_task.json` |

All outputs go to `n1/results/`. Values at K = 0 reproduce the stored results exactly; values after adaptation (K > 0) can differ slightly across PyTorch versions and hardware. Fig. 6 is drawn from the N = 3 results in `n1/results/n3/`, produced by the root scripts.

`per_task_full_s{1,2}.json` hold the per-task inner clip ε_in of the two additional ADC-META training runs (meta-batch size 8), used for the within-batch dispersion in Section V-E:

```python
import json, numpy as np
d = json.load(open("n1/results/per_task_full_s1.json"))
e = np.array(d["eps_in"]).reshape(-1, d["batch_size"])
print(e.std(1).mean(), e.mean(1).std())   # within-batch std vs. std of batch means
```

## Note on the earlier evaluation scripts

`eval_congestion.py` and `eval_by_n.py` (root) are the scripts used for the previous version of the paper. They evaluate the learned policy and the baselines on different random streams. In addition, `eval_congestion.py` used to evaluate the w/o CCSM model with the default α_c = 3, i.e. with a soft mask it was not trained with; this is now fixed (α_c = 0). The revised paper's numbers come from `n1/scripts/`.

## Citation

See `CITATION.cff`.
