"""T10 secondary analyses, plan section 7.3 items 5-9 (item 4 is the headline figure, item 3 headroom
is in results/stats/headroom_trackA.csv, items 1-2 are in results/stats). Preregistered secondary
analyses, descriptive unless stated; 7.3.9 is exploratory with Holm inside its own family.
Outputs results/secondary/*.csv.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT  # noqa: E402

S3 = import_module("03_stats")
OUT = ROOT / "results" / "secondary"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]


def ci(x, **kw):
    r = M.mean_ci(np.asarray(x, float), 10000, 0)
    return dict(**kw, n_units=r["n"], mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = S3.load_all()
    A = st[st.track == "A"]
    pdf = S3.per_dataset(A, "linear")
    exp = pd.read_csv(ROOT / "data" / "exposure.csv")

    # ---- 7.3.6 exposure table (descriptive, no test)
    rows = []
    q5 = {f: S3.quantities(pdf, "5", f) for f in ENC}
    tb = pd.read_csv(ROOT / "results" / "stats" / "trackB_n5.csv")
    for f in ENC:
        e = exp[exp.encoder == f].set_index("dataset").exposure
        q = q5[f]
        for status, g in q.groupby(e.reindex(q.index).values):
            rows.append(dict(encoder=f, track="A", exposure=status, **ci(g.G_cond, quantity="G_cond"))
                        | {"B_pre_mean": g.B_pre.mean()})
        for r in tb[tb.encoder == f].itertuples():
            rows.append(dict(encoder=f, track="B", exposure=e.get(r.dataset), dataset=r.dataset, quantity="G_cond",
                             mean=r.G_cond, lo95=r.G_cond_lo95, hi95=r.G_cond_hi95, n_units=None))
    pd.DataFrame(rows).to_csv(OUT / "exposure_table.csv", index=False)

    # ---- 7.3.5 practical comparison: acc(R + E_pre) against acc(MR-Hydra alone), each budget
    rows = []
    for n in ["1", "5", "10", "20", "all"]:
        R, a, f, w = S3.wide(pdf, n)
        for fam in ENC:
            ds = f[f"{fam}__pre"].dropna().index.intersection(a["mr_hydra"].dropna().index)
            rows.append(ci(f.loc[ds, f"{fam}__pre"] - a.loc[ds, "mr_hydra"], n=n, encoder=fam,
                           quantity="acc(R+E_pre) - acc(MR-Hydra alone)"))
        ds = a["mr_hydra"].dropna().index.intersection(R.dropna().index)
        rows.append(ci(R[ds] - a.loc[ds, "mr_hydra"], n=n, encoder="-", quantity="acc(R) - acc(MR-Hydra alone)"))
    pd.DataFrame(rows).to_csv(OUT / "practical_vs_mrhydra.csv", index=False)

    # ---- 7.3.7 low-rank residual (section 6.8): CV R^2 and G_perp at n = 5 (large-fit subset, Track B)
    r2 = pd.DataFrame([json.loads(p.read_text()) for p in (ROOT / "results" / "embedding_r2").glob("*.json")])
    r2["family"] = r2.block.str.split("__").str[0]
    r2["kind"] = np.where(r2.block.str.contains("twin"), "twin", "pre")
    rows = []
    res = st[(st.probe == "resid") & (st.n == "5") & (st.arm == "alone")]
    for track in ("A", "B"):
        for fam in ENC + ["ts2vec"]:
            rr = r2[(r2.track == track) & (r2.family == fam)]
            if not len(rr):
                continue
            per = rr.groupby(["dataset", "kind"]).cv_r2.mean().unstack()
            d = res[(res.track == track) & (res.family == fam)]
            # per unit (dataset; Track B: dataset x fold, then mean over folds per dataset)
            sc = d.groupby(["dataset", "fold", "block"]).score.mean().unstack()
            pre = sc[[c for c in sc.columns if "twin" not in c]].mean(1)
            tw = sc[[c for c in sc.columns if "twin" in c]].mean(1)
            gp = (pre - tw).groupby(level=0).mean()
            if track == "A":
                rows.append(ci(gp, track=track, encoder=fam, quantity="G_perp"))
                rows.append(ci(per["pre"], track=track, encoder=fam, quantity="CV R^2 (pre)"))
                rows.append(ci(per["twin"], track=track, encoder=fam, quantity="CV R^2 (twins)"))
            else:
                for ds in gp.index:
                    rows.append(dict(track=track, encoder=fam, dataset=ds, quantity="G_perp (mean over folds)",
                                     mean=gp[ds]))
                    rows.append(dict(track=track, encoder=fam, dataset=ds, quantity="CV R^2 pre / twins",
                                     mean=per.loc[ds, "pre"], twins=per.loc[ds, "twin"]))
    pd.DataFrame(rows).to_csv(OUT / "residual.csv", index=False)

    # ---- 7.3.8 contrast with published numbers: G_alone and S at full labels beside 2.58 points
    rows = []
    for fam in ENC:
        q = S3.quantities(pdf, "all", fam)
        rows.append(ci(q.G_alone, encoder=fam, quantity="G_alone (n = all)") | {"published_mean_gain": 2.58})
        rows.append(ci(q.S, encoder=fam, quantity="S = acc(E_pre) - acc(R) (n = all)"))
    pd.DataFrame(rows).to_csv(OUT / "published_contrast.csv", index=False)

    # ---- 7.3.9 explanation (exploratory): Spearman of G_cond (n = 5) with dataset properties, Holm
    el = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False).set_index("name")
    rows = []
    for fam in ENC:
        q = q5[fam]
        cov = pd.DataFrame({"log length": np.log(el.loc[q.index, "T"].astype(float)),
                            "log training size": np.log(el.loc[q.index, "n_train"].astype(float)),
                            "number of classes": el.loc[q.index, "n_classes"].astype(float),
                            "acc(R)": q.R})
        pre_r2 = r2[(r2.track == "A") & (r2.block == f"{fam}__pre")].set_index("dataset").cv_r2
        cov["R-to-embedding R^2 (large-fit)"] = pre_r2.reindex(q.index)
        for c in cov:
            m = cov[c].notna()
            r = spearmanr(cov[c][m], q.G_cond[m])
            rows.append(dict(encoder=fam, covariate=c, n_datasets=int(m.sum()), rho=r.statistic, p=r.pvalue))
    sp = pd.DataFrame(rows)
    sp["p_holm"] = M.holm(sp.p.values)
    sp.to_csv(OUT / "explanation_spearman.csv", index=False)
    print("secondary done")


if __name__ == "__main__":
    main()
