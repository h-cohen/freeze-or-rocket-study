"""ND aggregation (EXPLORATORY): per-dataset B per probe x encoder, bootstrap over datasets, report."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "new" / "fair_probes"
REP = ROOT / "reports" / "new" / "nd.md"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
LABEL = dict(moment="MOMENT", mantis="Mantis-8M", mantis_plus="Mantis+", mantis_v2="MantisV2", chronos="Chronos-T5")
PROBES = ["lin_frozen", "lin_grid", "rbf_grid", "tabpfn_k64", "tabpfn_k256", "mlp_k256", "knn_k256", "logreg_k256"]
NB = 10000


def boot(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.integers(0, len(x), (NB, len(x)))
    b = x[m].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    df = pd.concat([pd.read_csv(f) for f in sorted((OUT / "units").glob("*.csv"))
                    if (OUT / "units" / (f.stem + ".done")).exists()])
    nds = df.dataset.nunique()
    df["acc"] *= 100
    A = df.groupby(["dataset", "probe", "encoder", "variant"]).acc.mean().reset_index()   # mean over draws
    A.to_csv(OUT / "acc_by_dataset.csv", index=False)
    Ra = A[A.encoder == "R"].set_index(["dataset", "probe"]).acc
    rows = []
    for p in PROBES:
        if p not in set(A.probe):
            continue
        for e in ENC:
            for v in ("pre", "twin0"):
                X = A[(A.probe == p) & (A.encoder == e) & (A.variant == v)].set_index("dataset").acc
                r = Ra.xs(p, level="probe").reindex(X.index)
                B = X - r
                m, lo, hi = boot(B.values)
                rows.append(dict(probe=p, encoder=e, variant=v, n_datasets=len(B), B_mean=m, B_lo95=lo, B_hi95=hi,
                                 acc_R=r.mean(), acc_RE=X.mean()))
    S = pd.DataFrame(rows)
    # best-of-probes R: best single probe by mean acc(R) over datasets
    meanR = {p: Ra.xs(p, level="probe").mean() for p in PROBES if p in set(A.probe)}
    best = max(meanR, key=meanR.get)
    Rbest = Ra.xs(best, level="probe")
    Rmax = pd.concat([Ra.xs(p, level="probe") for p in meanR], axis=1).max(1)
    extra = []
    for _, r in S.iterrows():
        X = A[(A.probe == r.probe) & (A.encoder == r.encoder) & (A.variant == r.variant)].set_index("dataset").acc
        m1 = boot((X - Rbest.reindex(X.index)).values)
        m2 = boot((X - Rmax.reindex(X.index)).values)
        extra.append(dict(Bvs_bestR_mean=m1[0], Bvs_bestR_lo95=m1[1], Bvs_bestR_hi95=m1[2],
                          Bvs_maxR_mean=m2[0], Bvs_maxR_lo95=m2[1], Bvs_maxR_hi95=m2[2]))
    S = pd.concat([S, pd.DataFrame(extra)], axis=1)
    S["best_single_probe_R"] = best
    S["acc_R_best_single"] = meanR[best]
    S["acc_R_per_dataset_max"] = Rmax.mean()
    S["R_gap_to_lin_frozen"] = S.acc_R - meanR["lin_frozen"]
    S.to_csv(OUT / "summary_probe_x_encoder.csv", index=False)
    # paper-ready table (pre readout)
    L = [f"# ND: fair multi-probe comparison (EXPLORATORY) [derived here]\n",
         f"Datasets scored: {nds} of 96 UCR rkjepa-set datasets; n = 5 labels/class; support draws {df.draw.nunique()} "
         "(mean over draws within dataset, then bootstrap over datasets, 10,000 resamples, seed 0). "
         "Encoders at the P2 chosen readout; B = acc(R+E_pre) - acc(R) under the same probe, percentage points.\n",
         "Source: results/new/fair_probes/summary_probe_x_encoder.csv, acc_by_dataset.csv (scripts/paper/nd_fair_probes.py, nd_aggregate.py).\n",
         "## Baseline strength acc(R) per probe\n", "| probe | acc(R) | gap to lin_frozen R |", "|---|---|---|"]
    for p in PROBES:
        if p in meanR:
            L.append(f"| {p} | {meanR[p]:.2f} | {meanR[p] - meanR['lin_frozen']:+.2f} |")
    L.append(f"\nBest single-probe R: {best} ({meanR[best]:.2f}); per-dataset max over probes: {Rmax.mean():.2f} (optimistic).\n")
    L.append("## B(E_pre) per probe x encoder: mean [95% bootstrap CI]; acc(R) of the probe in the last column\n")
    L.append("| probe | " + " | ".join(LABEL[e] for e in ENC) + " | acc(R) | R within 1 pt of lin_frozen R |")
    L.append("|---|" + "---|" * (len(ENC) + 2))
    for p in PROBES:
        q = S[(S.probe == p) & (S.variant == "pre")].set_index("encoder")
        if q.empty:
            continue
        cells = [f"{q.loc[e].B_mean:+.2f} [{q.loc[e].B_lo95:+.2f}, {q.loc[e].B_hi95:+.2f}]" for e in ENC]
        full = "yes" if abs(q.acc_R.iloc[0] - meanR["lin_frozen"]) <= 1.0 else "no"
        L.append(f"| {p} | " + " | ".join(cells) + f" | {q.acc_R.iloc[0]:.2f} | {full} |")
    L.append(f"\n## B against the best single-probe R ({best}): acc(R+E_pre, probe) - acc(R, {best})\n")
    L.append("| probe | " + " | ".join(LABEL[e] for e in ENC) + " |")
    L.append("|---|" + "---|" * len(ENC))
    for p in PROBES:
        q = S[(S.probe == p) & (S.variant == "pre")].set_index("encoder")
        if q.empty:
            continue
        L.append(f"| {p} | " + " | ".join(f"{q.loc[e].Bvs_bestR_mean:+.2f} [{q.loc[e].Bvs_bestR_lo95:+.2f}, {q.loc[e].Bvs_bestR_hi95:+.2f}]" for e in ENC) + " |")
    L.append("\n## Twin 0 (noise control, same weight as E_pre): B mean [95% CI]\n")
    L.append("| probe | " + " | ".join(LABEL[e] for e in ENC) + " |")
    L.append("|---|" + "---|" * len(ENC))
    for p in PROBES:
        q = S[(S.probe == p) & (S.variant == "twin0")].set_index("encoder")
        if q.empty:
            continue
        L.append(f"| {p} | " + " | ".join(f"{q.loc[e].B_mean:+.2f} [{q.loc[e].B_lo95:+.2f}, {q.loc[e].B_hi95:+.2f}]" for e in ENC) + " |")
    REP.parent.mkdir(parents=True, exist_ok=True)
    REP.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
