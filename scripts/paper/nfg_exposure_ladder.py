"""EXPLORATORY (reports/new/XFG_deviation.md). Tasks F (exposure split) and G (label sweep), Track A, linear probe,
UCR freeze_or_rocket set (96 development datasets). No held-out collection (H, H2, W) is read. Points x 100 (accuracy).
Intervals: percentile bootstrap over datasets, 10,000 resamples, seed 0 (freeze_or_rocket.metrics.bootstrap_means).
Run: .venv/bin/python scripts/paper/nfg_exposure_ladder.py
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402

S3 = import_module("03_stats")
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
NS = ["1", "5", "10", "20", "all"]
NB, SEED = 10000, 0
OUT_E, OUT_L = ROOT / "results/new/exposure", ROOT / "results/new/ladder"


def ci(x, **kw):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(**kw, n_datasets=0, mean=np.nan, lo95=np.nan, hi95=np.nan)
    s = M.bootstrap_means(x, NB, SEED)
    lo, hi = M.ci(s)
    return dict(**kw, n_datasets=len(x), mean=float(x.mean()), lo95=lo, hi95=hi)


def diff_unpaired(a, b, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return dict(**kw, n_a=len(a), n_b=len(b), mean=np.nan, lo95=np.nan, hi95=np.nan)
    rng = np.random.default_rng(SEED)
    sa = a[rng.integers(0, len(a), (NB, len(a)))].mean(1)
    sb = b[rng.integers(0, len(b), (NB, len(b)))].mean(1)
    lo, hi = M.ci(sa - sb)
    return dict(**kw, n_a=len(a), n_b=len(b), mean=float(a.mean() - b.mean()), lo95=lo, hi95=hi)


def main():
    OUT_E.mkdir(parents=True, exist_ok=True); OUT_L.mkdir(parents=True, exist_ok=True)
    st = S3.load_all()
    A = st[st.track == "A"]
    pdf = S3.per_dataset(A, "linear")
    el = pd.read_csv(ROOT / "data/eligible.csv").set_index("name")
    freeze_or_rocket = set(el[el.audit_set].index)
    ex = pd.read_csv(ROOT / "data/exposure.csv")
    ex = ex[ex.track == "A"]

    # per (n, enc) per-dataset quantities
    Q = {(n, e): S3.quantities(pdf, n, e) for n in NS for e in ENC}
    sets = {n: set.intersection(*[set(Q[(n, e)].index) for e in ENC]) & freeze_or_rocket for n in NS}
    common = set.intersection(*sets.values())
    ladder = {d for d in common if el.loc[d, "ladder"]}
    print("freeze_or_rocket", len(freeze_or_rocket), {n: len(s) for n, s in sets.items()}, "common", len(common), "ladder&common", len(ladder))

    # ---------------- Task F
    rows, drows = [], []
    for n in ("5", "all"):
        per = {}
        for e in ENC:
            q = Q[(n, e)]
            fl = ex[ex.encoder == e].set_index("dataset").exposure
            for grp in ("exposed", "clean"):
                ds = [d for d in q.index if fl.get(d) == grp]
                for col, name in (("B_pre", "B(E_pre)"), ("G_cond", "G_cond")):
                    rows.append(ci(q.loc[ds, col], encoder=e, n=n, group="exposed" if grp == "exposed" else "unexposed",
                                   quantity=name))
            for col, name in (("B_pre", "B(E_pre)"), ("G_cond", "G_cond")):
                a = q.loc[[d for d in q.index if fl.get(d) == "exposed"], col]
                b = q.loc[[d for d in q.index if fl.get(d) == "clean"], col]
                drows.append(diff_unpaired(a, b, encoder=e, n=n, quantity=name, contrast="exposed - unexposed (within encoder)"))
            per[e] = q
        # between-encoder contrast (confounded with encoder identity), per-dataset group means, paired by dataset
        ds = sorted(set.intersection(*[set(per[e].index) for e in ENC]))
        for col, name in (("B_pre", "B(E_pre)"), ("G_cond", "G_cond")):
            xe = np.mean([per[e].loc[ds, col].values for e in ("moment", "mantis")], 0)
            xc = np.mean([per[e].loc[ds, col].values for e in ("mantis_plus", "mantis_v2", "chronos")], 0)
            r = diff_unpaired(xe, xc, encoder="exposed {moment,mantis} - clean {mantis_plus,mantis_v2,chronos}",
                              n=n, quantity=name, contrast="between encoders, confounded; unpaired bootstrap")
            dd = xe - xc
            r.update({"paired_lo95": ci(dd)["lo95"], "paired_hi95": ci(dd)["hi95"]})
            drows.append(r)
    pd.DataFrame(rows).to_csv(OUT_E / "exposure_split.csv", index=False)
    pd.DataFrame(drows).to_csv(OUT_E / "exposure_diff.csv", index=False)

    # ---------------- Task G
    for tag, subset in (("common64", common), ("ladder_common", ladder)):
        ds = sorted(subset)
        g, h = [], []
        for n in NS:
            for e in ENC:
                q = Q[(n, e)].loc[ds]
                for col, name in (("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)"), ("G_cond", "G_cond"), ("R", "acc(R)")):
                    g.append(ci(q[col], encoder=e, n=n, quantity=name, subset=tag))
            # MiniRocket accuracy (R) is encoder independent; check
            rs = np.array([Q[(n, e)].loc[ds, "R"].values for e in ENC])
            assert np.allclose(rs, rs[0]), "R differs between encoders"
            h.append(ci(rs[0], n=n, quantity="acc(MiniRocket)", subset=tag))
        pd.DataFrame(g).to_csv(OUT_L / f"ladder_{tag}.csv", index=False)
        pd.DataFrame(h).to_csv(OUT_L / f"minirocket_acc_{tag}.csv", index=False)
    (OUT_L / "common_subset_datasets.txt").write_text("\n".join(sorted(common)) + "\n")
    (OUT_L / "ladder_common_datasets.txt").write_text("\n".join(sorted(ladder)) + "\n")
    pd.DataFrame([dict(n=n, n_datasets=len(s)) for n, s in sets.items()] +
                 [dict(n="common", n_datasets=len(common)), dict(n="ladder&common", n_datasets=len(ladder))]
                 ).to_csv(OUT_L / "dataset_counts.csv", index=False)
    figure(pd.read_csv(OUT_L / "ladder_common64.csv"))


def figure(g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"moment": "#E69F00", "mantis": "#56B4E9", "mantis_plus": "#009E73", "mantis_v2": "#0072B2", "chronos": "#CC79A7"}
    mk = {"moment": "o", "mantis": "s", "mantis_plus": "^", "mantis_v2": "D", "chronos": "v"}
    lab = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2", "chronos": "Chronos"}
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    g = g[g.quantity == "B(E_pre)"]; g = g.assign(n=g.n.astype(str))
    for i, e in enumerate(ENC):
        d = g[g.encoder == e].set_index("n").loc[NS]
        x = np.arange(5) + (i - 2) * 0.09
        ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.lo95, d.hi95 - d["mean"]], color=col[e], marker=mk[e], ms=4,
                    lw=1.2, capsize=2, label=lab[e], ls="-" if e in ("moment", "mantis") else "--")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels(["1", "5", "10", "20", "all"])
    ax.set_xlabel("labelled examples per class (n)"); ax.set_ylabel(r"$B(E_{pre})$ (accuracy points)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_L / "ladder.pdf"); print("fig ok")


if __name__ == "__main__":
    main()
