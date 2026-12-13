"""train_seed.py -- train one variant of the N=1 model with a given seed.
Variants: full (ADC-META), fixed (Fixed-eps_in), noccsm (w/o CCSM), static (static PPO baseline:
one inner step, fixed clip, same distribution and budget). Also logs per-task g_i and eps_in
(Section V-E) without changing training.

Usage:
    python -u n1/scripts/train_seed.py --variant full --seed 1 --gpu 0 --out runs/full_s1
Checkpoints go to <out>/checkpoints, logs to <out>/training_log.json and <out>/per_task.json.
"""
import os, sys, json, argparse
# Paths: run from anywhere. The N=1 (single-edge) code in n1/code takes precedence over the
# repository root; modules that are identical in both are imported from the root.
_HERE = os.path.dirname(os.path.abspath(__file__))
N1 = os.path.dirname(_HERE)
ROOT = os.path.dirname(N1)
sys.path[:0] = [os.path.join(N1, "code"), ROOT]
RES = os.path.join(N1, "results")
os.makedirs(RES, exist_ok=True)
import numpy as np
from config import Config
import meta_trainer as mt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["full", "fixed", "noccsm", "static"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    cfg = Config()
    cfg.seed = a.seed
    cfg.device = f"cuda:{a.gpu}"
    cfg.log_dir = os.path.join(a.out, "logs") + "/"
    cfg.ckpt_dir = os.path.join(a.out, "checkpoints") + "/"
    if a.variant == "fixed":
        cfg.adc.delta_lo = 1.0
        cfg.adc.delta_hi = 1.0
    if a.variant == "static":               # static multi-task PPO: K_in=1, fixed clip
        cfg.adc.inner_steps = 1
        cfg.adc.delta_lo = 1.0
        cfg.adc.delta_hi = 1.0
    if a.variant == "noccsm":               # soft mask identically 1
        cfg.ccsm.alpha = 0.0
        if hasattr(cfg.ccsm, "alpha_edge"):
            cfg.ccsm.alpha_edge = 0.0
    print(f"variant={a.variant} seed={cfg.seed} device={cfg.device} "
          f"inner_steps={cfg.adc.inner_steps} delta=({cfg.adc.delta_lo},{cfg.adc.delta_hi}) "
          f"iters={cfg.meta.meta_iterations}", flush=True)

    trainer = mt.ADCMetaTrainer(cfg)

    # per-task logging: wrap _inner_loop / _estimate_grad_norm, read-only
    per_task = {"g": [], "g_ema": [], "eps_in": []}
    orig_inner = trainer._inner_loop
    orig_gn = trainer._estimate_grad_norm
    last_g = {}

    def gn_wrap(buffer, theta):
        g = orig_gn(buffer, theta)
        last_g["g"] = float(g)
        return g

    def inner_wrap(dag, theta, phase_times):
        out = orig_inner(dag, theta, phase_times)
        per_task["g"].append(last_g.get("g", float("nan")))
        per_task["g_ema"].append(float(trainer.g_ema))
        per_task["eps_in"].append(float(out[1]))
        return out

    trainer._estimate_grad_norm = gn_wrap
    trainer._inner_loop = inner_wrap

    log = trainer.meta_train()

    with open(os.path.join(a.out, "training_log.json"), "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in log.items()}, f)
    with open(os.path.join(a.out, "per_task.json"), "w") as f:
        json.dump({"batch_size": cfg.meta.meta_batch_size, **per_task}, f)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
