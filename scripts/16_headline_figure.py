"""7.3.4 headline figure: per encoder (Track A, n = 5, linear) G_alone, G_cond, B(E_pre), B(E_twin) with
95% bootstrap intervals; B of Hydra, Catch22, QUANT on the same axis. Reads results/steering/6a, 6b.
Output: paper/figures/headline.pdf, results/headline.csv"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
a = pd.read_csv(ROOT / "results/steering/6a_trackA_linear.csv"); a = a[a.n.astype(str) == "5"]
b = pd.read_csv(ROOT / "results/steering/6b_positive_controls.csv"); b = b[b.n.astype(str) == "5"]
NAMES = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos-T5-large"}
Q = [("G_cond", "#2a78d6", "o"), ("B(E_pre)", "#eb6834", "s"), ("B(E_twin)", "#1baf7a", "D")]
rows = []
for e, nm in NAMES.items():
    for q in ["G_alone"] + [x[0] for x in Q]:
        r = a[(a.encoder == e) & (a.quantity == q)].iloc[0]
        rows.append(dict(row=nm, quantity=q, mean=r["mean"], lo95=r.lo95, hi95=r.hi95))
for lab, nm in [("B(hydra)", "Hydra"), ("B(catch22)", "Catch22"), ("B(quant)", "QUANT")]:
    r = b[b.label == lab].iloc[0]
    rows.append(dict(row=nm, quantity="B(block)", mean=r["mean"], lo95=r.lo95, hi95=r.hi95))
d = pd.DataFrame(rows); d.to_csv(ROOT / "results/headline.csv", index=False)
order = list(NAMES.values()) + ["Hydra", "Catch22", "QUANT"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
y = {n: len(order) - 1 - i for i, n in enumerate(order)}
for k, (q, c, m) in enumerate(Q):
    s = d[d.quantity == q]
    yy = [y[r] + (1 - k) * 0.22 for r in s.row]
    ax1.errorbar(s["mean"], yy, xerr=[s["mean"] - s.lo95, s.hi95 - s["mean"]], fmt=m, color=c, ms=5, lw=1.5, capsize=0, label=q)
s = d[d.quantity == "B(block)"]
ax1.errorbar(s["mean"], [y[r] for r in s.row], xerr=[s["mean"] - s.lo95, s.hi95 - s["mean"]], fmt="^", color="#555555", ms=5, lw=1.5, label="B(reference block)")
ax1.axvline(0, color="#999999", lw=0.8); ax1.axhline(2.5, color="#dddddd", lw=0.8)
ax1.set_xlabel("points (accuracy x 100), n = 5"); ax1.legend(frameon=False, fontsize=8, loc="upper right")
s = d[d.quantity == "G_alone"]
ax2.errorbar(s["mean"], [y[r] for r in s.row], xerr=[s["mean"] - s.lo95, s.hi95 - s["mean"]], fmt="o", color="#2a78d6", mfc="white", ms=5, lw=1.5)
ax2.axvline(0, color="#999999", lw=0.8); ax2.set_xlabel("G_alone (points)")
ax1.set_yticks(list(y.values())); ax1.set_yticklabels(list(y.keys()))
for ax in (ax1, ax2):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
LBL = {"G_cond": r"$G_\mathrm{cond}$", "B(E_pre)": r"$B(E_\mathrm{pre})$", "B(E_twin)": r"$B(E_\mathrm{twin})$", "B(reference block)": "$B$(reference block)"}
h, l = ax1.get_legend_handles_labels(); ax1.legend(h, [LBL.get(x, x) for x in l], frameon=False, fontsize=8, loc="upper right")
ax1.set_xlabel("accuracy points vs. MiniRocket alone, n = 5"); ax2.set_xlabel(r"$G_\mathrm{alone}$ (points)")
fig.tight_layout(); fig.savefig(ROOT / "paper/figures/headline.pdf"); fig.savefig(ROOT / "paper/figures/headline.png", dpi=130)
