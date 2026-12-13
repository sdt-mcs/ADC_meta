"""y4_seed_eval.py -- paired evaluation of the additional training seeds and of the static PPO baseline,
same protocol as y2_paired_eval.py (env seed 1000+i per DAG, seeded adaptation, lr 0.001,
K in {0,1,2,3,5,10,20}, 3 repeats) plus the three congestion regimes at K=0.
Used for the three-seed ranges in the abstract and the captions of Tables III-IV, and for the
static PPO rows. Output: n1/results/y4_out.json (resumable).

Usage:
    python -u n1/scripts/y4_seed_eval.py                       # all checkpoints in n1/checkpoints/seeds + static s42
    python -u n1/scripts/y4_seed_eval.py --ckpts a.pt b.pt     # specific checkpoints
Names follow the file name, e.g. seeds/full_s1_iter1750.pt -> full_s1_it1750.
"""
import os, sys, glob, json, time, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
N1 = os.path.dirname(_HERE)
ROOT = os.path.dirname(N1)
sys.path[:0] = [os.path.join(N1, "code"), ROOT]
RES = os.path.join(N1, "results")
os.makedirs(RES, exist_ok=True)
CK = os.path.join(N1, "checkpoints")
import numpy as np
import copy
import torch
from config import Config
from evaluate import generate_test_dags, load_model, eval_model_on_dags

KS = [0, 1, 2, 3, 5, 10, 20]
REPS = 3
LR = 0.001
ENV_SEED = 1000
REGIMES = {"low": (0.0, 15.0), "medium": (15.0, 35.0), "high": (35.0, 50.0)}   # same as y3


def cfg_for(run_name, R):
    c = copy.deepcopy(R)
    if "noccsm" in run_name:
        c.ccsm.alpha = 0.0
        if hasattr(c.ccsm, "alpha_edge"):
            c.ccsm.alpha_edge = 0.0
    return c


def one(model, dag, c, k, seed, rep, qr=None):
    torch.manual_seed(seed * 100 + k * 7 + rep)   # same as y2/y3
    return eval_model_on_dags(model, [dag], c, adapt_steps=k, adapt_episodes=3,
                              seed=seed, adapt_lr=LR, q_ec_range=qr)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+",
                    default=sorted(glob.glob(os.path.join(CK, "seeds", "*.pt")))
                    + [os.path.join(CK, "static_ppo_s42_iter2000.pt")])
    ap.add_argument("--out", default=os.path.join(RES, "y4_out.json"))
    a = ap.parse_args()

    R = Config()
    d100 = generate_test_dags(R, n=100)
    d30 = d100[:30]
    out = {"meta": {"env_seed_base": ENV_SEED, "reps": REPS, "lr": LR, "KS": KS}}
    if os.path.exists(a.out):                      # resume: skip checkpoints already done
        out = json.load(open(a.out))
        print("resume: done already", [k for k in out if k != "meta"], flush=True)
    t0 = time.time()

    for p in a.ckpts:
        if not os.path.exists(p):
            print(f"[skip] {p} not found", flush=True)
            continue
        name = os.path.basename(p)[:-3].replace("static_ppo_", "static_").replace("_iter", "_it")
        if name in out:
            print(f"[skip] {name} done already", flush=True)
            continue
        c = cfg_for(name, R)
        model = load_model(p, c)
        k0 = [one(model, dag, c, 0, ENV_SEED + i, 0) for i, dag in enumerate(d100)]
        print(f"[{name}] K0 mean100={np.mean(k0):.4f}", flush=True)
        curve = {}
        for k in KS:
            reps = []
            for r in range(REPS if k > 0 else 1):
                reps.append([one(model, dag, c, k, ENV_SEED + i, r) for i, dag in enumerate(d30)])
            curve[str(k)] = reps
            print(f"[{name}] K={k} mean30={np.mean(reps):.4f} "
                  f"(per-rep {[round(float(np.mean(x)), 4) for x in reps]})  t={time.time()-t0:.0f}s",
                  flush=True)
        cong = {}
        for rg, qr in REGIMES.items():
            cong[rg] = [one(model, dag, c, 0, ENV_SEED + i, 0, qr=qr) for i, dag in enumerate(d100)]
        print(f"[{name}] cong " + "  ".join(f"{rg}={np.mean(v):.4f}" for rg, v in cong.items()), flush=True)
        out[name] = {"ckpt": os.path.relpath(p, ROOT), "K0_100": k0, "curve30": curve, "congestion": cong}
        tmp = a.out + ".tmp"                   # atomic write
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, a.out)
    print("DONE ->", a.out, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("ERROR: y4 exited abnormally, see traceback above", flush=True)
        raise
