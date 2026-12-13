# ADC_meta

Code for "Congestion-Aware DAG Offloading in Cloud-Edge-End IoT Systems via Adaptive Meta-Reinforcement Learning" (IEEE IoT Journal, under review).

## Structure

- root: multi-edge-server version (N edge servers), used for the N=3 experiments (Sec. V-G, V-H).
- `n1/code`: single-edge-server version of `baseline.py`, `config.py`, `env.py`, `model.py` and `main.py`, used for the main results. The remaining modules are shared with the root.
- `n1/checkpoints`: trained models. `model_iter1750.pt` is the released model; `ablation_*.pt` are the ablation models; `static_ppo_*.pt` is the static PPO baseline; `seeds/` holds the runs with seeds 1 and 2.
- `n1/scripts`: evaluation, training and plotting scripts for the single-edge results.
- `n1/results`: outputs of these scripts.

## Requirements

Python 3, PyTorch, NumPy, Matplotlib. The checkpoints were saved with PyTorch < 2.6; for newer versions set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`.

## Usage

Evaluation (all methods on the same instances, results written to `n1/results`):

```
python n1/scripts/y2_paired_eval.py     # Table III, Table IV, Fig. 4(a)
python n1/scripts/y3_paired_eval.py     # Fig. 2
python n1/scripts/z_checks.py           # Fig. 4(b)
python n1/scripts/y4_seed_eval.py       # other seeds, static PPO
python n1/scripts/oracle_heft_eval.py   # HEFT with realised state (Sec. V-H)
python n1/scripts/plot_figs.py
```

Training:

```
python n1/scripts/train_seed.py --variant full --seed 1 --out runs/full_s1
```

`--variant` can be `full`, `fixed`, `noccsm` or `static`.

Results after adaptation (K > 0) may differ slightly across PyTorch versions.

`eval_congestion.py` and `eval_by_n.py` in the root are from the previous version of the paper and are kept for reference.
