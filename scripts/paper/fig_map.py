"""EXPLORATORY P2 (DEVIATIONS X18 addendum): map of B(E_pre) against acc(R), from results/paper/per_dataset_all.csv.

Two versions: mean B(E_pre) over Mantis-8M, Mantis+, MantisV2 (default output) -> results/paper/fig_map.pdf;
mean over MOMENT and Chronos-T5 -> results/paper/fig_map_other.pdf. One point per dataset; filled marker = human
motion or activity (domain HAR / Motion / motion in the R1 domain column), open otherwise. Same y range in all
panels. Spearman(acc(R), B) per panel with a 95% percentile bootstrap over datasets (10,000, seed 0)
-> results/paper/fig_map_spearman.csv. Okabe-Ito colours (colourblind-safe).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paper"
MOTION = {"HAR", "Motion", "motion"}
PANELS = [("UCR", ["UCR"]), ("UEA", ["UEA"]), ("MONSTER", ["MONSTER"]),
          ("Wearable + PTB-XL, Sleep-EDF", ["wearables (original)", "wearables (A2)", "A3"])]
VERSIONS = [("fig_map.pdf", "3 Mantis (default)", ["Mantis-8M", "Mantis+", "MantisV2"]),
            ("fig_map_other.pdf", "MOMENT, Chronos-T5", ["MOMENT", "Chronos-T5"])]
C_MOT, C_OTH = "#E69F00", "#0072B2"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})


def spearman_boot(x, y, n=10000, seed=0):
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        bs.append(spearmanr(x[i], y[i]).statistic)
    bs = np.asarray(bs, float)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi


def main():
    t = pd.read_csv(OUT / "per_dataset_all.csv", dtype={"budget": str})
    t = t[t.budget == "5"]  # n = 5 rows only; R-B later added budget "all" rows
    stats = []
    for fname, label, encs in VERSIONS:
        d = t[t.encoder.isin(encs)].groupby(["benchmark", "dataset"]).agg(
            acc_R=("acc_R", "first"), B=("B_pre", "mean"), domain=("domain", "first"), k=("B_pre", "size")).reset_index()
        assert (d.k == len(encs)).all()
        d["motion"] = d.domain.isin(MOTION)
        lo, hi = d.B.min(), d.B.max()
        pad = 0.05 * (hi - lo)
        fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True, constrained_layout=True)
        for ax, (title, benches) in zip(axs, PANELS):
            p = d[d.benchmark.isin(benches)]
            for mot, c in ((False, C_OTH), (True, C_MOT)):
                q = p[p.motion == mot]
                ax.scatter(q.acc_R, q.B, s=12, marker="o", facecolors=c if mot else "none", edgecolors=c, lw=0.8,
                           label="published category HAR or Motion, or wearable dataset" if mot else "other")
            ax.axhline(0, color="#555555", lw=0.7)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_title(f"{title} ({len(p)})", fontsize=7)
            ax.set_xlabel("MiniRocket alone (macro-F1)" if title.startswith("Wear") else "MiniRocket alone (accuracy)")
            r, a, b = spearman_boot(p.acc_R.values, p.B.values)
            stats.append(dict(version=label, panel=title, n=len(p), n_motion=int(p.motion.sum()),
                              n_other=int((~p.motion).sum()), spearman=r, lo95=a, hi95=b))
        axs[0].set_ylabel(f"B(E_pre), mean of {label}")
        axs[0].legend(frameon=False, fontsize=6, loc="upper right")
        fig.savefig(OUT / fname)
        plt.close(fig)
    s = pd.DataFrame(stats)
    s.to_csv(OUT / "fig_map_spearman.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
