"""y3_paired_eval.py -- Fig. 2 (congestion regimes) of the revised paper.
Output: n1/results/y3_out.json
"""
import os, sys, copy, json, time
# Paths: run from anywhere. The N=1 (single-edge) code in n1/code takes precedence over the
# repository root; modules that are identical in both are imported from the root.
_HERE = os.path.dirname(os.path.abspath(__file__))
N1 = os.path.dirname(_HERE)
ROOT = os.path.dirname(N1)
sys.path[:0] = [os.path.join(N1, "code"), ROOT]
RES = os.path.join(N1, "results")
os.makedirs(RES, exist_ok=True)
import numpy as np
import torch
from config import Config
from daggen_py import DaggenPy
from evaluate import generate_test_dags, load_model, eval_model_on_dags
from env import ThreeTierEnv
from baseline import GreedyPolicy, HEFTPolicy

# Y3: paired re-evaluation of Fig. 2 (congestion regimes). Its by-n part uses one DAG seed for all n;
# Fig. 4(b) of the paper uses the by-n data of z_checks.py (Z2, DAG seed 999+n) instead.
# Read-only except the output JSON. Same env seed per DAG for every method.
R = Config()
CK = os.path.join(N1, "checkpoints") + "/"
ENV_SEED = 1000
LR = 0.001
REPS = 3
REGIMES = {"low": (0.0, 15.0), "medium": (15.0, 35.0), "high": (35.0, 50.0)}
NS = [10, 20, 30, 40, 50]
N_PER = 30
OUT = os.path.join(RES, "y3_out.json")


def cfg_for(flag):
    c = copy.deepcopy(R)
    if flag == "noccsm":
        c.ccsm.alpha = 0.0
    return c


def base_run(pol, dag, seed, qr=None, skip=0):
    env = ThreeTierEnv(R, np.random.default_rng(seed))
    for _ in range(skip):
        env.reset(dag, q_ec_range=qr)
    obs = env.reset(dag, q_ec_range=qr)
    if isinstance(pol, HEFTPolicy):          # same initialisation as HEFTPolicy.run_episode
        pol._priority_order = pol._compute_priority(dag, env)
        pol._priority_ptr = 0
    done = False
    while not done:
        obs, _, done, info = env.step(pol.select_action(obs, env))
    return info.get("final_makespan", 0.0)


def model_run(model, dag, c, seed, k=0, rep=0, qr=None):
    torch.manual_seed(seed * 100 + k * 7 + rep)
    return eval_model_on_dags(model, [dag], c, adapt_steps=k, adapt_episodes=3,
                              seed=seed, adapt_lr=LR, q_ec_range=qr)[0]


def dags_of_n(n):
    g = DaggenPy(seed=999)
    return g.generate_batch(N_PER, n_options=(n,), fat_options=R.dag.fat_options,
                            density_options=R.dag.density_options, ccr_options=R.dag.ccr_options,
                            regular=R.dag.regular, mindata=R.dag.mindata,
                            maxdata=R.dag.maxdata, jump=R.dag.jump)


def main():
    t0 = time.time()
    out = {"meta": {"env_seed_base": ENV_SEED, "lr": LR, "reps": REPS, "n_per": N_PER}}
    full_c, nocc_c = cfg_for(None), cfg_for("noccsm")
    full = load_model(CK + "model_iter1750.pt", full_c)
    nocc = load_model(CK + "ablation_no_ccsm.pt", nocc_c)
    pols = {"Greedy": GreedyPolicy(), "HEFT": HEFTPolicy(R)}

    # Fig. 2: congestion regimes, K=0, 100 DAGs
    d100 = generate_test_dags(R, n=100)
    cong = {}
    for rg, qr in REGIMES.items():
        res = {"full": [model_run(full, d, full_c, ENV_SEED + i, qr=qr) for i, d in enumerate(d100)],
               "noccsm": [model_run(nocc, d, nocc_c, ENV_SEED + i, qr=qr) for i, d in enumerate(d100)]}
        for pn, p in pols.items():
            res[pn] = [base_run(p, d, ENV_SEED + i, qr=qr) for i, d in enumerate(d100)]
        cong[rg] = res
        print(f"[cong {rg}] " + "  ".join(f"{k}={np.mean(v):.4f}" for k, v in res.items())
              + f"  t={time.time()-t0:.0f}s", flush=True)
        out["congestion"] = cong
        json.dump(out, open(OUT, "w"))

    # Fig. 4(b): task scale n, K=0 and K=2
    byn = {}
    for n in NS:
        ds = dags_of_n(n)
        res = {"full_K0": [model_run(full, d, full_c, ENV_SEED + i) for i, d in enumerate(ds)],
               "full_K2": [[model_run(full, d, full_c, ENV_SEED + i, k=2, rep=r) for i, d in enumerate(ds)]
                           for r in range(REPS)]}
        for pn, p in pols.items():
            res[pn + "_K0inst"] = [base_run(p, d, ENV_SEED + i) for i, d in enumerate(ds)]
            res[pn + "_K2inst"] = [base_run(p, d, ENV_SEED + i, skip=3) for i, d in enumerate(ds)]
        byn[str(n)] = res
        print(f"[n={n}] full_K0={np.mean(res['full_K0']):.4f} full_K2={np.mean(res['full_K2']):.4f} "
              f"HEFT={np.mean(res['HEFT_K0inst']):.4f}  t={time.time()-t0:.0f}s", flush=True)
        out["by_n"] = byn
        json.dump(out, open(OUT, "w"))
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
