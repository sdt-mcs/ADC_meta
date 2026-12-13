"""y2_paired_eval.py -- Table III, Table IV (w/o CCSM, Fixed-eps) and Fig. 4(a) of the revised paper.
Output: n1/results/y2_out.json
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
from evaluate import generate_test_dags, load_model, eval_model_on_dags
from env import ThreeTierEnv
from model import S2SPolicy
from baseline import LocalOnlyPolicy, EdgeOnlyPolicy, RandomPolicy, GreedyPolicy, HEFTPolicy

# Y2: matched-instance (paired) evaluation, read-only except the output JSON.
# Every method sees the same env seed for DAG i (same uplink rate and initial queue).
# Adaptation sampling is seeded per (DAG, K, repeat) so results are reproducible.
R = Config()
CK = os.path.join(N1, "checkpoints") + "/"
MODELS = {
    "full":    (CK + "model_iter1750.pt", None),
    "fixed":   (CK + "ablation_fixed_eps.pt", None),
    "noccsm":  (CK + "ablation_no_ccsm.pt", "noccsm"),
    "randinit": (None, None),
}
KS = [0, 1, 2, 3, 5, 10, 20]
REPS = 3
LR = 0.001
ENV_SEED = 1000
OUT = os.path.join(RES, "y2_out.json")


def cfg_for(flag):
    c = copy.deepcopy(R)
    if flag == "noccsm":
        c.ccsm.alpha = 0.0
    return c


def get_model(path, c):
    if path is None:
        torch.manual_seed(42)
        m = S2SPolicy(c)
        m.eval()
        return m
    return load_model(path, c)


def one(model, dag, c, k, seed, rep):
    torch.manual_seed(seed * 100 + k * 7 + rep)
    return eval_model_on_dags(model, [dag], c, adapt_steps=k, adapt_episodes=3,
                              seed=seed, adapt_lr=LR)[0]


def main():
    t0 = time.time()
    d100 = generate_test_dags(R, n=100)
    d30 = d100[:30]
    out = {"meta": {"env_seed_base": ENV_SEED, "reps": REPS, "lr": LR, "KS": KS}}

    # baselines, paired per DAG
    base, base_adapt = {}, {}
    for name, pol in [("LocalOnly", LocalOnlyPolicy()), ("EdgeOnly", EdgeOnlyPolicy()),
                      ("RandomAct", RandomPolicy(seed=42)), ("Greedy", GreedyPolicy()),
                      ("HEFT", HEFTPolicy(R))]:
        ms = []
        for i, dag in enumerate(d100):
            env = ThreeTierEnv(R, np.random.default_rng(ENV_SEED + i))
            ms.append(pol.run_episode(dag, env))
        base[name] = ms
        # same instance as the final greedy rollout of a K>0 evaluation (3 adaptation resets consumed first)
        ms_adapt = []
        for i, dag in enumerate(d30):
            env = ThreeTierEnv(R, np.random.default_rng(ENV_SEED + i))
            for _ in range(3):
                env.reset(dag)
            ms_adapt.append(pol.run_episode(dag, env))
        base_adapt[name] = ms_adapt
        print(f"[baseline] {name}: mean100={np.mean(ms):.4f} mean30={np.mean(ms[:30]):.4f} "
              f"mean30_adaptinst={np.mean(ms_adapt):.4f}", flush=True)
    out["baselines_100"] = base
    out["baselines_30_adaptinst"] = base_adapt

    for name, (path, flag) in MODELS.items():
        c = cfg_for(flag)
        model = get_model(path, c)
        k0 = [one(model, dag, c, 0, ENV_SEED + i, 0) for i, dag in enumerate(d100)]
        print(f"[{name}] K0 mean100={np.mean(k0):.4f}", flush=True)
        curve = {}
        for k in KS:
            reps = []
            for r in range(REPS if k > 0 else 1):
                reps.append([one(model, dag, c, k, ENV_SEED + i, r) for i, dag in enumerate(d30)])
            curve[str(k)] = reps
            print(f"[{name}] K={k} mean30={np.mean(reps):.4f} "
                  f"(per-rep {[round(float(np.mean(x)), 4) for x in reps]})  t={time.time()-t0:.0f}s", flush=True)
        out[name] = {"K0_100": k0, "curve30": curve}
        json.dump(out, open(OUT, "w"))
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    main()
