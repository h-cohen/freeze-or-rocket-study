"""Stand-alone comparison S = acc(E_pre alone) - acc(MiniRocket alone) (preregistered quantity S, Sec. 6.7).

Same kernel-ridge probe for every arm (w = 0 for the encoder alone, w = 1 for MiniRocket alone).
Per benchmark and label budget: mean accuracy of each arm, mean S with a 95% BCa interval over datasets,
two-sided sign-flip p (100,000 flips), Holm over the encoders of that benchmark x budget, and the number of
datasets where MiniRocket is better / tied / worse.

Inputs (per-dataset files written by the stats scripts):
  results/stats/per_dataset_trackA_n5.csv   UCR, five main encoders, n = 5
  results/a1/per_dataset.csv                UCR, Chronos-2 / TimesFM-2.5 / Toto, all budgets
  results/uea/per_dataset_n5.csv            UEA, five main encoders, n = 5
  results/a4/per_dataset.csv                MONSTER, eight encoders
  results/stats/primary_trackA.csv          UCR, five main encoders, mean S at every budget (no per-dataset rows)
Outputs: results/standalone/standalone.csv, results/standalone/budgets.csv, paper/figures/standalone.pdf
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.metrics import bca_ci, holm, signflip_test  # noqa: E402

OUT = ROOT / "results/standalone"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
         "chronos": "Chronos-T5-large", "chronos2": "Chronos-2", "timesfm": "TimesFM-2.5-200M", "toto": "Toto-Open-Base-1.0"}


def load(path, n=None):
    d = pd.read_csv(ROOT / path)
    if n is not None and "n" in d.columns:
        d = d[d.n.astype(str) == str(n)]
    return d


def summarise(d, benchmark, n):
    rows = []
    for e, g in d.groupby("encoder"):
        s = g.S.to_numpy(float)
        lo, hi = bca_ci(s)
        rows.append(dict(benchmark=benchmark, n=str(n), encoder=NAMES.get(e, e), n_datasets=len(s),
                         acc_R=g.R.mean(), acc_E=g.alone_pre.mean(), S=s.mean(), S_bca_lo95=lo, S_bca_hi95=hi,
                         p_signflip=signflip_test(s), R_better=int((s < 0).sum()), ties=int((s == 0).sum()),
                         E_better=int((s > 0).sum())))
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r.p_signflip.to_numpy())
    return r


ucr5 = pd.concat([load("results/stats/per_dataset_trackA_n5.csv"), load("results/a1/per_dataset.csv", 5)])
parts = [summarise(ucr5, "UCR", 5),
         summarise(load("results/uea/per_dataset_n5.csv"), "UEA", 5),
         summarise(load("results/a4/per_dataset.csv", 5), "MONSTER", 5)]
a1 = load("results/a1/per_dataset.csv")
for n in ["1", "10", "20", "all"]:
    parts.append(summarise(a1[a1.n.astype(str) == n], "UCR", n))
res = pd.concat(parts, ignore_index=True)
res.to_csv(OUT / "standalone.csv", index=False)

# Label budgets: main five from primary_trackA (means only), recent three from a1 (with BCa above).
p = pd.read_csv(ROOT / "results/stats/primary_trackA.csv")
p = p[(p.set == "all") & (p.family == "primary")]
bud = [dict(encoder=NAMES[r.encoder], n=str(r.n), n_datasets=r.n_datasets, S=r.S) for r in p.itertuples()]
bud += [dict(encoder=r.encoder, n=r.n, n_datasets=r.n_datasets, S=r.S)
        for r in res[(res.benchmark == "UCR") & res.encoder.isin(["Chronos-2", "TimesFM-2.5-200M", "Toto-Open-Base-1.0"])].itertuples()]
bud = pd.DataFrame(bud).drop_duplicates(["encoder", "n"])
bud.to_csv(OUT / "budgets.csv", index=False)

print(res[res.n == "5"].round(3).to_string(index=False))
print(bud.pivot(index="encoder", columns="n", values="S").round(2))

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib missing: figure skipped"); sys.exit(0)

order = ["Mantis-8M", "MantisV2", "MOMENT-1-large", "Mantis+", "Chronos-2", "Chronos-T5-large", "TimesFM-2.5-200M",
         "Toto-Open-Base-1.0"]
sty = {"UCR": ("#2a78d6", "o", 0.0), "UEA": ("#eb6834", "s", -0.25), "MONSTER": ("#1baf7a", "D", 0.25)}
fig, ax = plt.subplots(figsize=(6.8, 3.6))
y = {m: len(order) - 1 - i for i, m in enumerate(order)}
for b, (c, mk, off) in sty.items():
    s = res[(res.benchmark == b) & (res.n == "5")]
    s = s[s.encoder.isin(order)]
    ax.errorbar(s.S, [y[m] + off for m in s.encoder], xerr=[s.S - s.S_bca_lo95, s.S_bca_hi95 - s.S],
                fmt=mk, color=c, ms=5, lw=1.4, capsize=0,
                label=f"{b} ({int(s.n_datasets.iloc[0])} datasets)")
ax.axvline(0, color="#333333", lw=1.0)
ax.text(0.2, len(order) - 0.3, "better than\nMiniRocket", fontsize=8, color="#555555", va="top")
ax.set_yticks(list(y.values())); ax.set_yticklabels(list(y.keys()))
ax.set_xlabel("accuracy of frozen encoder minus MiniRocket (points), 5 labels per class")
ax.set_xlim(right=3)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(ROOT / "paper/figures/standalone.pdf")
fig.savefig(ROOT / "paper/figures/standalone.png", dpi=200)
print("figure written")
