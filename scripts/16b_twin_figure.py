"""Twin-lesson figure. (a) B(E_pre) vs B(E_twin) per encoder, frozen weights, 96 UCR, n=5 (results/headline.csv).
(b) Same three quantities under a fixed w=0.5 (results/sensitivity.csv, SE2). Output: paper/figures/twin.pdf"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
h = pd.read_csv(ROOT / "results/headline.csv")
s = pd.read_csv(ROOT / "results/sensitivity.csv"); s = s[s.se == "SE2 fixed w = 0.5"]
NAMES = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos"}
HN = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos-T5-large"}
C = {"pre": "#eb6834", "tw": "#1baf7a", "g": "#2a78d6"}
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
ys = {k: len(NAMES) - 1 - i for i, k in enumerate(NAMES)}
for k in NAMES:
    for q, c, m, off, lab in [("B(E_pre)", C["pre"], "s", 0.12, r"$B(E_{pre})$"), ("B(E_twin)", C["tw"], "D", -0.12, r"$B(E_{twin})$")]:
        r = h[(h.row == HN[k]) & (h.quantity == q)].iloc[0]
        a.errorbar(r["mean"], ys[k] + off, xerr=[[r["mean"] - r.lo95], [r.hi95 - r["mean"]]], fmt=m, color=c, ms=5, lw=1.5, label=lab if k == "moment" else None)
a.set_title("(a) Frozen weights", fontsize=10)
for k in NAMES:
    r = s[s.encoder == k].iloc[0]
    b.errorbar(r.B_pre, ys[k] + 0.2, fmt="s", color=C["pre"], ms=5, label=r"$B(E_{pre})$" if k == "moment" else None)
    b.errorbar(r.B_rand, ys[k], fmt="D", color=C["tw"], ms=5, label=r"$B(E_{twin})$" if k == "moment" else None)
    b.errorbar(r.G_cond, ys[k] - 0.2, xerr=[[r.G_cond - r.G_cond_lo95], [r.G_cond_hi95 - r.G_cond]], fmt="o", color=C["g"], ms=5, label=r"$G_{cond}$" if k == "moment" else None)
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
