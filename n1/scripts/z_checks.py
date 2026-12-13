"""z_checks.py -- Z1: old congestion protocol, w/o CCSM evaluated with alpha=3 (the previous version's bug)
versus alpha=0 (correct). Z2: Fig. 4(b) by task scale n, old unpaired protocol versus paired (paper uses paired).
Output: n1/results/z_checks.json (resumable)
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
from env import ThreeTierEnv
from evaluate import load_model, eval_model_on_dags
from baseline import run_all_baselines, HEFTPolicy

CK = os.path.join(N1, "checkpoints") + "/"
OUT = os.path.join(RES, "z_checks.json")
LEVELS = {"low": (0.0, 15.0), "medium": (15.0, 35.0), "high": (35.0, 50.0)}
R = Config()


def gen(seed, count, n_options):
    g = DaggenPy(seed=seed)
    return g.generate_batch(count, n_options=n_options, fat_options=R.dag.fat_options,
                            density_options=R.dag.density_options, ccr_options=R.dag.ccr_options,
                            regular=R.dag.regular, mindata=R.dag.mindata,
                            maxdata=R.dag.maxdata, jump=R.dag.jump)


def cfg_alpha(a):
    c = copy.deepcopy(R)
    c.ccsm.alpha = a
    if hasattr(c.ccsm, "alpha_edge"):
        c.ccsm.alpha_edge = 0.0 if a == 0.0 else c.ccsm.alpha_edge
    return c


def heft_paired(dags, qr=None):
    out = []
    for i, d in enumerate(dags):
        env = ThreeTierEnv(R, np.random.default_rng(1000 + i))
        pol = HEFTPolicy(R)
        obs = env.reset(d, q_ec_range=qr)
        pol._priority_order = pol._compute_priority(d, env)
        pol._priority_ptr = 0
        done = False
        while not done:
            obs, _, done, info = env.step(pol.select_action(obs, env))
        out.append(info.get("final_makespan", 0.0))
    return out


def save(res):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, OUT)


def main():
    t0 = time.time()
    res = {"alpha_default": float(R.ccsm.alpha)}
    if os.path.exists(OUT):
        res = json.load(open(OUT))
        print("resume:", list(res.keys()), list(res.get("Z2", {}).keys()), flush=True)
    print("default cfg.ccsm.alpha =", R.ccsm.alpha, flush=True)

    d30 = gen(999, 30, R.dag.n_options)
    full = load_model(CK + "model_iter1750.pt", R)
    nocc_a3 = load_model(CK + "ablation_no_ccsm.pt", cfg_alpha(R.ccsm.alpha))
    nocc_a0 = load_model(CK + "ablation_no_ccsm.pt", cfg_alpha(0.0))
    z1 = res.get("Z1", {})
    for lv, qr in LEVELS.items():
        if lv in z1:
            continue
        r = {}
        r["full_old"] = eval_model_on_dags(full, d30, R, adapt_steps=0, seed=0, q_ec_range=qr)
        r["noccsm_alpha3_old"] = eval_model_on_dags(nocc_a3, d30, cfg_alpha(R.ccsm.alpha), adapt_steps=0, seed=0, q_ec_range=qr)
        r["noccsm_alpha0_old"] = eval_model_on_dags(nocc_a0, d30, cfg_alpha(0.0), adapt_steps=0, seed=0, q_ec_range=qr)
        z1[lv] = {k: [float(x) for x in v] for k, v in r.items()}
        res["Z1"] = z1
        save(res)
        print(f"[Z1 {lv}] " + "  ".join(f"{k}={np.mean(v):.4f}" for k, v in r.items())
              + f"  t={time.time()-t0:.0f}s", flush=True)

    z2 = res.get("Z2", {})
    for n in [10, 20, 30, 40, 50]:
        if str(n) in z2:
            continue
        ds = gen(999 + n, 30, (n,))
        r = {}
        bl = run_all_baselines(ds, R)
        r["HEFT_old_mean"] = float(next(b["mean"] for b in bl if b["name"] == "HEFT"))
        r["K0_old"] = eval_model_on_dags(full, ds, R, adapt_steps=0, adapt_episodes=3, seed=0, adapt_lr=0.001)
        r["K2_old"] = eval_model_on_dags(full, ds, R, adapt_steps=2, adapt_episodes=3, seed=0, adapt_lr=0.001)
        r["HEFT_paired"] = heft_paired(ds)
        k0p, k2p = [], []
        for i, d in enumerate(ds):
            torch.manual_seed((1000 + i) * 100)
            k0p.append(eval_model_on_dags(full, [d], R, adapt_steps=0, adapt_episodes=3, seed=1000 + i, adapt_lr=0.001)[0])
            torch.manual_seed((1000 + i) * 100 + 14)
            k2p.append(eval_model_on_dags(full, [d], R, adapt_steps=2, adapt_episodes=3, seed=1000 + i, adapt_lr=0.001)[0])
        r["K0_paired"], r["K2_paired"] = k0p, k2p
        z2[str(n)] = {k: (v if isinstance(v, float) else [float(x) for x in v]) for k, v in r.items()}
        h_old, h_p = r["HEFT_old_mean"], np.mean(r["HEFT_paired"])
        print(f"[Z2 n={n}] old: K0 {np.mean(r['K0_old'])/h_old-1:+.1%} K2 {np.mean(r['K2_old'])/h_old-1:+.1%} | "
              f"paired: K0 {np.mean(k0p)/h_p-1:+.1%} K2 {np.mean(k2p)/h_p-1:+.1%}  t={time.time()-t0:.0f}s", flush=True)
        res["Z2"] = z2
        save(res)
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("ERROR: z_checks exited abnormally", flush=True)
        raise
