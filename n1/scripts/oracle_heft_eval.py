"""oracle_heft_eval.py -- Section V-H: HEFT given the realised uplink rate and backhaul queue (oracle),
evaluated on the same instances as ADC-META. Output: n1/results/oracle_heft.json
"""
import os, sys, json, time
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
from env import ThreeTierEnv
from evaluate import generate_test_dags, load_model, eval_model_on_dags
from baseline import HEFTPolicy

R = Config()
CK = os.path.join(N1, "checkpoints") + "/"
OUT = os.path.join(RES, "oracle_heft.json")
LEVELS = {"default": None, "low": (0.0, 15.0), "medium": (15.0, 35.0), "high": (35.0, 50.0)}


class OracleHEFT:
    """HEFT whose ranks and EFTs use the true execution latency env._compute_task_exec_time
    (realised R_ul, current Q_ec), i.e. the same information as Greedy."""

    def reset(self, dag, env):
        L = 3  # N=1 environment: local 0, edge 1, cloud 2
        avg = {t.idx: float(np.mean([env._compute_task_exec_time(t, x) for x in range(L)])) for t in dag.tasks}
        rate = float(env.state.rate_ue)
        rank = {}
        for v in reversed(dag.topological_order()):
            t = dag.tasks[v]
            rank[v] = avg[v] + (max(t.data_out / rate + rank[s] for s in t.successors) if t.successors else 0.0)
        self.order = sorted(rank, key=lambda k: -rank[k])

    def select_action(self, obs, env):
        mask, L, st = obs["valid_mask"], 3, env.state
        for ti in self.order:
            if any(mask[ti * L + x] for x in range(L)):
                task = env.dag.tasks[ti]
                ready = max((st.finish_times[p] for p in task.predecessors), default=0.0)
                best, best_eft = None, float("inf")
                for x in range(L):
                    if mask[ti * L + x]:
                        eft = max(ready, st.node_avail[x]) + env._compute_task_exec_time(task, x)
                        if eft < best_eft:
                            best, best_eft = ti * L + x, eft
                return best
        return int(np.where(mask)[0][0])


def run(pol_name, dag, seed, qr=None, skip=0):
    env = ThreeTierEnv(R, np.random.default_rng(seed))
    for _ in range(skip):
        env.reset(dag, q_ec_range=qr)
    obs = env.reset(dag, q_ec_range=qr)
    if pol_name == "oracle":
        pol = OracleHEFT(); pol.reset(dag, env)
    else:
        pol = HEFTPolicy(R); pol._priority_order = pol._compute_priority(dag, env); pol._priority_ptr = 0
    done = False
    while not done:
        obs, _, done, info = env.step(pol.select_action(obs, env))
    return float(info.get("final_makespan", 0.0))


def main():
    t0 = time.time()
    d100 = generate_test_dags(R, n=100)
    full = load_model(CK + "model_iter1750.pt", R)
    res = {}
    for lv, qr in LEVELS.items():
        r = {"oracle": [run("oracle", d, 1000 + i, qr) for i, d in enumerate(d100)],
             "heft_mean": [run("heft", d, 1000 + i, qr) for i, d in enumerate(d100)]}
        r["full_K0"] = []
        for i, d in enumerate(d100):
            torch.manual_seed((1000 + i) * 100)
            r["full_K0"].append(float(eval_model_on_dags(full, [d], R, adapt_steps=0, adapt_episodes=3,
                                                         seed=1000 + i, adapt_lr=0.001, q_ec_range=qr)[0]))
        res[lv] = r
        print(f"[{lv}] oracle={np.mean(r['oracle']):.4f} heft_mean={np.mean(r['heft_mean']):.4f} "
              f"full_K0={np.mean(r['full_K0']):.4f}  t={time.time()-t0:.0f}s", flush=True)
    d30 = d100[:30]
    k2 = []
    for rep in range(3):
        row = []
        for i, d in enumerate(d30):
            torch.manual_seed((1000 + i) * 100 + 2 * 7 + rep)
            row.append(float(eval_model_on_dags(full, [d], R, adapt_steps=2, adapt_episodes=3,
                                                seed=1000 + i, adapt_lr=0.001)[0]))
        k2.append(row)
    res["adapt30"] = {"oracle_K2inst": [run("oracle", d, 1000 + i, skip=3) for i, d in enumerate(d30)],
                      "full_K2": k2}
    print(f"[adapt30] oracle={np.mean(res['adapt30']['oracle_K2inst']):.4f} full_K2={np.mean(k2):.4f}", flush=True)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, OUT)
    print("DONE ->", OUT, flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        print("ERROR: oracle_heft_eval exited abnormally", flush=True)
        raise
