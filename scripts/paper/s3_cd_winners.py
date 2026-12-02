"""Critical-difference diagram and "where the frozen encoders win" (development data, exploratory; no new runs).

Inputs: per-dataset stand-alone accuracies at n = 5 under the shared linear probe
  results/stats/per_dataset_trackA_n5.csv (five audited encoders), results/a1/per_dataset.csv (three recent),
  and, if present, results/native_heads/per_dataset.csv (each encoder under its own head; s2 + s2b).
Dataset descriptors: data/eligible.csv (length, classes, train size) and the UCR archive summary
  (data/ucr_DataSummary.csv; column Type = domain).

Outputs (results/standalone/):
  cd_ranks.csv          mean ranks, Friedman chi2 / p, pairwise Wilcoxon-Holm p-values (vs MiniRocket and all pairs)
  winners_by_dataset.csv  per dataset: S of each encoder, number of encoders beating MiniRocket, descriptors
  winners_summary.csv   Spearman correlation of S with log length / classes / log train size; wins by domain
  paper/figures/cd_n5.pdf  (and cd_native.pdf if native-head results exist)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/standalone"
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.metrics import holm  # noqa: E402
NAMES = {"moment": "MOMENT-1-large", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
         "chronos": "Chronos-T5-large", "chronos2": "Chronos-2", "timesfm": "TimesFM-2.5-200M", "toto": "Toto-Open-Base-1.0"}


def wide_ridge():
    d = pd.concat([pd.read_csv(ROOT / "results/stats/per_dataset_trackA_n5.csv"),
                   (lambda a: a[a.n.astype(str) == "5"])(pd.read_csv(ROOT / "results/a1/per_dataset.csv"))])
    W = d.pivot(index="dataset", columns="encoder", values="alone_pre").rename(columns=NAMES)
    R = d.groupby("dataset").R.first()
    assert (d.groupby("dataset").R.nunique() == 1).all()
    W.insert(0, "MiniRocket", R)
    return W


def cd(W, tag, title):
    from aeon.visualisation import plot_critical_difference
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = W.dropna()
    ranks = W.rank(axis=1, ascending=False)
    chi2, p_f = stats.friedmanchisquare(*[W[c].to_numpy() for c in W.columns])
    fig, ax, P = plot_critical_difference(W.to_numpy(), list(W.columns), test="wilcoxon", correction="holm",
                                          alpha=0.05, return_p_values=True)
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.savefig(ROOT / f"paper/figures/cd_{tag}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / f"paper/figures/cd_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # aeon returns P in its own (rank) order, so recompute the pairwise tests with explicit labels:
    # two-sided Wilcoxon signed-rank (zero_method="wilcox", as aeon), Holm over all pairs.
    cols = list(W.columns)
    pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
    raw = [stats.wilcoxon(W[a], W[b], zero_method="wilcox").pvalue for a, b in pairs]
    adj = holm(np.array(raw))
    P = pd.DataFrame(1.0, index=cols, columns=cols)
    for (a, b), q in zip(pairs, adj):
        P.loc[a, b] = P.loc[b, a] = q
    P.to_csv(OUT / f"cd_pairwise_holm_{tag}.csv")
    r = pd.DataFrame(dict(method=W.columns, mean_rank=ranks.mean().to_numpy(), mean_acc=W.mean().to_numpy(),
                          p_holm_vs_MiniRocket=[P.loc["MiniRocket", c] if c != "MiniRocket" else np.nan
                                                for c in W.columns]))
    r["n_datasets"], r["friedman_chi2"], r["friedman_p"], r["setting"] = len(W), chi2, p_f, tag
    return r.sort_values("mean_rank")


def descriptors():
    e = pd.read_csv(ROOT / "data/eligible.csv", keep_default_na=False).set_index("name")
    s = pd.read_csv(ROOT / "data/ucr_DataSummary.csv", encoding="utf-8-sig")
    s.columns = [c.strip() for c in s.columns]
    s = s.set_index("Name")
    return pd.DataFrame(dict(length=e["T"].astype(int), n_classes=e.n_classes.astype(int),
                             n_train=e.n_train.astype(int))).join(s["Type"].rename("domain"))


def winners(W):
    S = W.drop(columns="MiniRocket").sub(W.MiniRocket, axis=0)
    D = descriptors().reindex(S.index)
    assert D.domain.notna().all(), D[D.domain.isna()]
    out = S.add_prefix("S_").join(D)
    out["n_enc_better"] = (S > 0).sum(1)
    out["best_S"] = S.max(1)
    out.sort_values("n_enc_better", ascending=False).to_csv(OUT / "winners_by_dataset.csv")
    rows = []
    for c in S.columns:
        for v, f in (("log_length", np.log(D.length)), ("n_classes", D.n_classes), ("log_n_train", np.log(D.n_train)),
                     ("train_per_class", D.n_train / D.n_classes)):
            rho, p = stats.spearmanr(S[c], f)
            rows.append(dict(kind="spearman", encoder=c, var=v, value=rho, p=p))
    # pooled over encoders: share of (dataset, encoder) wins per domain / length tercile / class bin
    long = S.stack().rename("S").reset_index().rename(columns={"level_1": "encoder"}).join(D, on="dataset")
    long["win"] = long.S > 0
    long["length_bin"] = pd.cut(long.length, [0, 150, 500, 3000], labels=["<=150", "151-500", ">500"])
    long["class_bin"] = pd.cut(long.n_classes, [0, 2, 5, 100], labels=["2", "3-5", ">5"])
    for g in ("domain", "length_bin", "class_bin"):
        t = long.groupby(g, observed=True).agg(win_rate=("win", "mean"), mean_S=("S", "mean"),
                                               n_datasets=("dataset", "nunique"))
        for k, r in t.iterrows():
            rows.append(dict(kind=g, encoder="pooled", var=str(k), value=r.win_rate, mean_S=r.mean_S,
                             n_datasets=r.n_datasets))
    # Mann-Whitney: is S different by domain (Kruskal over domains with >= 4 datasets), pooled mean S per dataset
    mS = S.mean(1).rename("meanS").to_frame().join(D)
    groups = [g.meanS.to_numpy() for _, g in mS.groupby("domain") if len(g) >= 4]
    h, p = stats.kruskal(*groups)
    rows.append(dict(kind="kruskal_domain_meanS", encoder="pooled", var="domain(>=4 datasets)", value=h, p=p))
    for v in ("length", "n_classes", "n_train"):
        rho, p = stats.spearmanr(mS.meanS, np.log(mS[v]) if v != "n_classes" else mS[v])
        rows.append(dict(kind="spearman_meanS", encoder="pooled", var=v, value=rho, p=p))
    pd.DataFrame(rows).to_csv(OUT / "winners_summary.csv", index=False)
    return out, pd.DataFrame(rows)


def main():
    W = wide_ridge()
    parts = [cd(W, "n5", "n = 5 labels per class, shared linear probe, 96 UCR datasets")]
    nat = ROOT / "results/native_heads/per_dataset.csv"
    if nat.exists():
        d = pd.read_csv(nat)
        for (n, tag) in (("5", "native_n5"), ("all", "native_all")):
            Wn = d[d.n.astype(str) == n].pivot(index="dataset", columns="method", values="acc")
            parts.append(cd(Wn, tag, f"own classifier heads, {'n = 5' if n == '5' else 'full training set'}"))
    pd.concat(parts).to_csv(OUT / "cd_ranks.csv", index=False)
    print(pd.concat(parts).round(3).to_string(index=False))
    out, summ = winners(W)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    print(out[out.n_enc_better >= 4][["n_enc_better", "best_S", "length", "n_classes", "n_train", "domain"]]
          .round(2).to_string())


if __name__ == "__main__":
    main()
