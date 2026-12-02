"""B3 (EXPLORATORY, DEVIATIONS X6): finer w grid, statistics side by side with the preregistered grid.

Reuses scripts/03_stats.py (quantities, validity, primary: percentile + BCa, verdict_prereg and A17.2),
scripts/17_uea_stats.py (Track U loading, ci) and scripts/15_trackB_tables.py (pooled subject-clustered
bootstrap). Arms R and alone are w-independent and come from results/audit (probe "linear"); the fused
arm comes from results/audit ("linear", grid "orig") or results/b3 ("linear_fine", grid "fine").
n = 5. Writes results/b3/summary_{primary,blocks,w,eigenworms,trackB}.csv.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import glob
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import uea_set  # noqa: E402

S = import_module("03_stats")
U = import_module("17_uea_stats")
T = import_module("15_trackB_tables")
B3 = ROOT / "results" / "b3"
ENC, TWINS, REF = S.ENC, S.TWINS, S.REF
N = "5"


def load_fine():
    fs = [f for f in glob.glob(str(B3 / "*" / "*.csv")) if not f.endswith(".tmp.csv")]
    df = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    df["n"] = df["n"].astype(str)
    df["score"] = np.where(df.track == "B", df.macro_f1, df.acc) * 100
    return df


def pdfs(orig, fine):
    L = S.per_dataset(orig, "linear")
    F = S.per_dataset(fine, "linear_fine")
    return {"orig": L, "fine": pd.concat([F[F.arm == "fused"], L[L.arm.isin(["R", "alone"])]], ignore_index=True)}


def track_tables(track, orig, fine):
    prim, blk, ew = [], [], []
    for grid, p in pdfs(orig, fine).items():
        val, pc = S.validity(p, [N])
        pr = S.primary(p, N, ENC, pc[N]).set_index("encoder")
        for fam in ENC:
            q = S.quantities(p, N, fam)
            r = dict(track=track, grid=grid, encoder=fam, n_datasets=len(q), positive_control_detected=pc[N])
            for k, lab in (("G_cond", "G_cond"), ("B_pre", "B_pre"), ("B_rand", "B_twin")):
                c = U.ci(q[k])
                r.update({lab: c["mean"], f"{lab}_lo95": c["lo95"], f"{lab}_hi95": c["hi95"],
                          f"{lab}_bca_lo95": c["bca_lo95"], f"{lab}_bca_hi95": c["bca_hi95"]})
            v = pr.loc[fam]
            r.update(G_alone=v.G_alone, p_signflip=v.p_signflip, p_holm=v.p_holm, w_pre=v.w_pre,
                     w_twin=v.w_rand, verdict_prereg=v.verdict_prereg, verdict_A17_2=v.verdict)
            prim.append(r)
            if "EigenWorms" in q.index:
                ew.append(dict(track=track, grid=grid, encoder=fam, **q.loc["EigenWorms"].to_dict()))
        for b in REF + [f"planted__g{g}" for g in S.GAMMAS]:
            c = U.ci(S.block_B(p, N, b).B)
            blk.append(dict(track=track, grid=grid, block=b, B=c["mean"], lo95=c["lo95"], hi95=c["hi95"],
                            bca_lo95=c["bca_lo95"], bca_hi95=c["bca_hi95"], n_datasets=c["n_datasets"]))
    return prim, blk, ew


def wdist(track, orig, fine):
    rows = []
    for grid, d, probe in (("orig", orig, "linear"), ("fine", fine, "linear_fine")):
        d = d[(d.probe == probe) & (d.arm == "fused") & (d.n == N)]
        for b_kind in ENC + ["reference", "planted"]:
            if b_kind in ENC:
                for var, m in (("pre", d.variant == "pre"), ("twin", d.variant.astype(str).str.startswith("twin"))):
                    x = d[(d.family == b_kind) & m].w
                    rows.append(wrow(track, grid, b_kind, var, x))
            else:
                x = d[d.family.isin(REF)].w if b_kind == "reference" else d[d.family == "planted"].w
                rows.append(wrow(track, grid, b_kind, "-", x))
    return rows


def wrow(track, grid, enc, var, x):
    r = dict(track=track, grid=grid, encoder=enc, variant=var, n_settings=len(x),
             frac_w_gt_0p9=float((x > 0.9 + 1e-9).mean()), frac_w_ge_0p9=float((x >= 0.9 - 1e-9).mean()),
             mean_w=float(x.mean()))
    for w in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 1.0):
        r[f"p_w={w}"] = float((np.abs(x - w) < 1e-9).mean())
    return r


class FineScorer(T.Scorer):
    """15_trackB_tables.Scorer with the probe tag as a parameter (fused arm: 'linear' or 'linear_fine')."""

    def score(self, root, block, arm, probe="linear"):
        ck = (str(root), block, arm, probe)
        if ck not in self._c:
            pts, sams = [], []
            for d in range(10):
                pr = np.concatenate([T.load(root, k, block, f"{probe}|{arm}|5|{d}") for k in self.keys])
                pts.append(M.macro_f1(self.y, pr, self.cls))
                sams.append(M.macro_f1_weighted_batch(self.y, pr, self.cls, self.W))
            self._c[ck] = (100 * float(np.mean(pts)), 100 * np.mean(sams, 0))
        return self._c[ck]


def trackB():
    from freeze_or_rocket.units import trackb_unit_keys
    rows = []
    for ds in T.DS:
        sc = FineScorer(trackb_unit_keys((ds,)))
        R = sc.score(T.AUD, "R", "R")
        for grid, root, probe in (("orig", T.AUD, "linear"), ("fine", B3, "linear_fine")):
            for b in REF:
                rows.append(T.row(T.sub(sc.score(root, b, "fused", probe), R), dataset=ds, grid=grid,
                                  encoder=b, quantity="B"))
            for f in ENC:
                fp = sc.score(root, f"{f}__pre", "fused", probe)
                ft = T.avg([sc.score(root, f"{f}__{t}", "fused", probe) for t in TWINS])
                for qn, x in (("G_cond", T.sub(fp, ft)), ("B(E_pre)", T.sub(fp, R)), ("B(E_twin)", T.sub(ft, R))):
                    r = T.row(x, dataset=ds, grid=grid, encoder=f, quantity=qn)
                    r["p_boot"] = min(1.0, 2 * min((x[1] <= 0).mean(), (x[1] >= 0).mean()))
                    rows.append(r)
        print("trackB", ds, flush=True)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (ds, g, qn), d in out[out.encoder.isin(ENC)].groupby(["dataset", "grid", "quantity"]):
        out.loc[d.index, "p_holm"] = M.holm(d.p_boot.values)   # Holm over the 5 encoders, as 03_stats.trackB
    return out


def main():
    orig_all = S.load_all("*")
    # Track U scores are accuracy (17_uea_stats.load); 03_stats.load_all uses macro-F1 for non-A tracks
    orig_all["score"] = np.where(orig_all.track == "B", orig_all.macro_f1, orig_all.acc) * 100
    fine_all = load_fine()
    names_u = uea_set()
    a_ds = [k[0] for k in import_module("02_embed").unit_keys("A")]
    prim, blk, ew, wd = [], [], [], []
    for track, sel in (("A", lambda d: d[(d.track == "A") & d.dataset.isin(a_ds)]),
                       ("U", lambda d: d[(d.track == "U") & d.dataset.isin(names_u)])):
        o, f = sel(orig_all), sel(fine_all)
        assert f.dataset.nunique() == o.dataset.nunique(), (track, f.dataset.nunique(), o.dataset.nunique())
        p, b, e = track_tables(track, o, f)
        prim += p; blk += b; ew += e; wd += wdist(track, o, f)
    wd += wdist("B", orig_all[orig_all.track == "B"], fine_all[fine_all.track == "B"])
    pd.DataFrame(prim).to_csv(B3 / "summary_primary.csv", index=False)
    pd.DataFrame(blk).to_csv(B3 / "summary_blocks.csv", index=False)
    pd.DataFrame(ew).to_csv(B3 / "summary_eigenworms.csv", index=False)
    pd.DataFrame(wd).to_csv(B3 / "summary_w.csv", index=False)
    trackB().to_csv(B3 / "summary_trackB.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(prim)[["track", "grid", "encoder", "G_cond", "B_pre", "B_twin", "verdict_prereg",
                              "verdict_A17_2"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
