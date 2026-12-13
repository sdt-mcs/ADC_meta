"""plot_figs.py -- draws Fig. 2 (fig:congestion), Fig. 4 (fig:adapt_scale) and Fig. 6 (fig:multiedge) of the revised
paper from the JSON files in n1/results (Fig. 6 uses the N=3 results in n1/results/n3). Output: n1/results/figures/
"""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(D, "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "grid.linewidth": 0.4, "grid.alpha": 0.4,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
C = {"adc": "#2166ac", "no_ccsm": "#d73027", "greedy": "#d6604d", "heft": "#4d4d4d", "rand": "#f4a582"}
J = lambda f: json.load(open(os.path.join(D, f)))
m = lambda x: float(np.mean(x))


def fig_congestion():
    y3 = J("y3_out.json")["congestion"]
    lv = ["low", "medium", "high"]
    lab = ["Low\n[0–15 MB]", "Medium\n[15–35 MB]", "High\n[35–50 MB]"]
    series = [("HEFT", "HEFT", C["heft"], "//"), ("ADC-Meta", "full", C["adc"], ""),
              ("w/o CCSM", "noccsm", C["no_ccsm"], "xx"), ("Greedy", "Greedy", C["greedy"], "")]
    x = np.arange(3); w = 0.19; st = np.linspace(-1.5 * w, 1.5 * w, 4)
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for (name, key, c, h), s in zip(series, st):
        v = [m(y3[l][key]) for l in lv]
        bars = ax.bar(x + s, v, w, label=name, color=c, hatch=h, edgecolor="white", linewidth=0.3, zorder=3)
        if key in ("full", "noccsm"):
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.006, f"{val:.3f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    ax.set_ylabel("Mean makespan (s)")
    ax.set_xlabel(r"Backhaul congestion level ($Q_{ec}$ initial range)")
    ax.set_ylim(0, 0.47)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, columnspacing=0.6, handletextpad=0.3, fontsize=7.5)
    ax.grid(axis="y", zorder=0); ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(OUT, "fig2_congestion.pdf")); plt.close(fig)


def fig_adapt_scale():
    y2 = J("y2_out.json"); z = J("z_checks.json")["Z2"]
    KS = [0, 1, 2, 3, 5, 10, 20]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 4.4))
    full = [m(y2["full"]["curve30"][str(k)]) for k in KS]
    rnd = [m(y2["randinit"]["curve30"][str(k)]) for k in KS]
    heft = m(y2["baselines_30_adaptinst"]["HEFT"])
    a.plot(KS, full, "-o", color=C["adc"], ms=3.5, label="ADC-Meta")
    a.plot(KS, rnd, "--s", color=C["rand"], ms=3.5, label="Rand.-Init")
    a.axhline(heft, ls="-.", color=C["heft"], lw=1.0, label=f"HEFT ({heft:.3f} s)")
    a.set_xticks(KS); a.set_xlabel("Adaptation steps $K$"); a.set_ylabel("Mean makespan (s)")
    a.set_title("(a) Fast adaptation", fontsize=8.5, loc="left")
    a.legend(loc="upper center", ncol=3, framealpha=0.9, columnspacing=0.8, handletextpad=0.4, fontsize=7.5)
    a.set_ylim(0.15, 1.08); a.grid(axis="y"); a.spines[["top", "right"]].set_visible(False)
    ns = [10, 20, 30, 40, 50]
    hp = [m(z[str(n)]["HEFT_paired"]) for n in ns]
    k0 = [m(z[str(n)]["K0_paired"]) for n in ns]
    k2 = [m(z[str(n)]["K2_paired"]) for n in ns]
    b.plot(ns, hp, "-.^", color=C["heft"], ms=4, label="HEFT")
    b.plot(ns, k0, "-o", color=C["adc"], ms=3.5, label="ADC-Meta $K$=0")
    b.plot(ns, k2, "--o", color=C["adc"], ms=3.5, mfc="white", label="ADC-Meta $K$=2")
    b.annotate("data-scarce\nregime", xy=(10, k2[0]), xytext=(14.5, 0.26), fontsize=7.5, color="#b2182b", ha="center",
               arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.8))
    b.set_xticks(ns); b.set_xlabel("Number of subtasks $n$"); b.set_ylabel("Mean makespan (s)")
    b.set_title("(b) Scalability with task count", fontsize=8.5, loc="left")
    b.set_ylim(0, 0.6); b.legend(loc="upper left", framealpha=0.9); b.grid(axis="y"); b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig3_adapt_scale.pdf")); plt.close(fig)


def fig_multiedge():
    co = J("n3/ccsm_ordering_E3v3.json")["means"]; pe = J("n3/paired_eval_E3v3.json")["paired_analysis"]
    lv = ["low", "medium", "high"]; lab = ["Low", "Medium", "High"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 4.0))
    for key, name, ls, mk in [("none", "Full ADC-Meta (per-position CCSM)", "-", "o"),
                              ("ccsm_cloud_only", "Cloud-only CCSM", "--", "s"),
                              ("no_ccsm", "w/o CCSM", ":", "^")]:
        a.plot(range(3), [co[l][key] for l in lv], ls=ls, marker=mk, color="black", ms=4, mfc="white", label=name)
    a.set_xticks(range(3)); a.set_xticklabels(lab)
    a.set_xlabel("Initial backhaul occupancy"); a.set_ylabel("Mean makespan (s)")
    a.set_title("(a) Forms of the congestion prior", fontsize=8.5, loc="left")
    a.text(0.02, 0.52, "Cloud-only vs. w/o CCSM:\nMedium $-$4.5%$^*$, High $+$10.3%$^*$", transform=a.transAxes, fontsize=7.5, va="top")
    a.legend(loc="upper left", framealpha=0.9); a.grid(axis="y"); a.spines[["top", "right"]].set_visible(False)
    a.set_ylim(0.16, 0.31)
    x = np.arange(3); w = 0.34
    for i, (key, name, fc, h) in enumerate([("no_meta", "Single-step adaptation ($K$=1)", "#d9d9d9", ""),
                                            ("fixed_eps", r"Fixed-$\varepsilon_{\rm in}$", "#636363", "////")]):
        vals, sig = [], []
        for l in lv:
            r = pe[f"{l}|{key}"]
            vals.append(100 * r["mean_diff"] / r["base_abs"])
            lo, hi = r["ci_bonf"]; sig.append(lo > 0 or hi < 0)
        bars = b.bar(x + (i - 0.5) * w, vals, w, color=fc, hatch=h, edgecolor="black", linewidth=0.5, label=name, zorder=3)
        for bb, v, s in zip(bars, vals, sig):
            b.text(bb.get_x() + bb.get_width() / 2, v + (0.4 if v >= 0 else -0.4), f"{v:+.1f}" + ("$^*$" if s else ""),
                   ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    b.axhline(0, color="black", lw=0.6)
    b.set_xticks(x); b.set_xticklabels(lab); b.set_xlabel("Initial backhaul occupancy")
    b.set_ylabel(r"$\delta_K$ w.r.t. full model (%)")
    b.set_title("(b) Adaptation budget and clip schedule", fontsize=8.5, loc="left")
    b.set_ylim(-17, 16); b.legend(loc="lower right", framealpha=0.9); b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig7_multiedge.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_congestion(); fig_adapt_scale(); fig_multiedge(); print("done ->", OUT)
