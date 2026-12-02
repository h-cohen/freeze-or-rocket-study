"""Twin-lesson figure. (a) B(E_pre) vs B(E_twin) per encoder, learned block weight, 96 UCR, n=5 (results/headline.csv).
(b) Same quantities under a fixed w=0.5, with 95% bootstrap intervals (results/new/twin/e1_w05_intervals.csv). Output: paper/figures/twin.pdf"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
h = pd.read_csv(ROOT / "results/headline.csv")
e = pd.read_csv(ROOT / "results/new/twin/e1_w05_intervals.csv")
NAMES = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos"}
HN = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos-T5-large"}
C = {"pre": "#eb6834", "tw": "#1baf7a", "g": "#2a78d6"}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
ys = {k: len(NAMES) - 1 - i for i, k in enumerate(NAMES)}
for k in NAMES:
    for q, c, m, off, lab in [("B(E_pre)", C["pre"], "s", 0.12, r"$B(E_{pre})$"), ("B(E_twin)", C["tw"], "D", -0.12, r"$B(E_{twin})$")]:
        r = h[(h.row == HN[k]) & (h.quantity == q)].iloc[0]
        a.errorbar(r["mean"], ys[k] + off, xerr=[[r["mean"] - r.lo95], [r.hi95 - r["mean"]]], fmt=m, color=c, ms=5, lw=1.5, label=lab if k == "moment" else None)
a.set_title("(a) Learned weight", fontsize=10)
for k in NAMES:
    for q, c, m, off, lab in [("B(E_pre)", C["pre"], "s", 0.2, r"$B(E_{pre})$"), ("B(E_twin)", C["tw"], "D", 0.0, r"$B(E_{twin})$"), ("G_cond", C["g"], "o", -0.2, r"$G_{cond}$")]:
        r = e[(e.encoder == k) & (e.quantity == q)].iloc[0]
        b.errorbar(r["mean"], ys[k] + off, xerr=[[r["mean"] - r.lo95], [r.hi95 - r["mean"]]], fmt=m, color=c, ms=5, lw=1.5, label=lab if k == "moment" else None)
b.set_title(r"(b) Fixed $w=0.5$", fontsize=10)
a.set_yticks(list(ys.values())); a.set_yticklabels(list(NAMES.values()))
for ax in (a, b):
    ax.axvline(0, color="#999999", lw=0.8); ax.set_xlabel("accuracy points vs. MiniRocket alone")
    ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
hs, ls = {}, {}
for ax in (a, b):
    for hh, ll in zip(*ax.get_legend_handles_labels()): hs[ll] = hh
fig.legend(list(hs.values()), list(hs.keys()), frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(ROOT / "paper/figures/twin.pdf")
