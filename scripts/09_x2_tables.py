"""X2 parts B1, B2(a), B4, B5, C1 from Stage 1 files (EXPLORATORY; DEVIATIONS X2). Points (x 100).
Track A intervals: bootstrap over datasets (10,000, seed 0, percentile). Track B: subject-clustered
pooled bootstrap (2,000, seed 0), cached per (dataset, probe, n, block, arm) in results/x2/tb_cache.

Usage: python scripts/09_x2_tables.py [b1 b2a b4 b5 c1]   (default: all)
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")

import sys
from functools import lru_cache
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
OUT = ROOT / "results" / "x2"
AUD = ROOT / "results" / "audit"
CACHE = OUT / "tb_cache"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
FAMS = ENC + ["ts2vec"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
TB = ["uci_har", "mhealth", "harth", "wisdm"]
LIN_N = ["1", "5", "10", "20", "all"]
NL_N = ["5", "10", "20"]


def pres(f):
    return [f"{f}__pre"] if f != "ts2vec" else [f"ts2vec__s{s}" for s in (0, 1, 2)]


def twins(f):
    return [f"{f}__{t}" for t in TWINS]


def ci(x, **kw):
    x = np.asarray(x, float)
    r = M.mean_ci(x, 10000, 0)
    return dict(**kw, n_units=len(x), mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"])


@lru_cache(None)
def stage1():
    return S3.load_all()


def track_a(probe, draws=None):
    d = stage1()
    d = d[(d.track == "A") & (d.probe == probe)]
    if draws is not None:
        d = d[d.draw.isin(draws)]
    return d


def wide(d, n, arm):
    x = d[(d.n == n) & (d.arm == arm)]
    if arm == "R":
        return x.groupby("dataset").score.mean()
    return x.groupby(["dataset", "block"]).score.mean().unstack()


# ------------------------------------------------------------------ Track B pooled scores (cached)
class Pooled:
    _units = {}

    def __init__(self, ds, n_boot=2000):
        from freeze_or_rocket.units import get_unit, trackb_unit_keys
        self.ds = ds
        self.keys = trackb_unit_keys((ds,))
        ys, gs, cls = [], [], set()
        for k in self.keys:
            u = get_unit(*k)
            ys.append(u.yE[u.probeE]); gs.append(u.gE[u.probeE]); cls |= set(u.classes.tolist())
        self.y, self.g, self.cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        self.W = M.subject_weights(self.g, n_boot, 0)
        self.sizes = [len(y) for y in ys]

    @staticmethod
    def _load(k, block, key):
        ud = AUD / f"{k[0]}__f{k[1]}"
        for f in [ud / f"{block}.preds.npz"] + sorted(ud.glob(f"{block}~*.preds.npz")):
            if f.exists():
                z = np.load(f)
                if key in z:
                    return z[key]
        raise KeyError(f"{k} {block} {key}")

    def folds_with(self, probe, n):
        """Folds where budget n was run (the budget rule can skip a fold, e.g. HARTH fold 1 at n = 20)."""
        ok = []
        for k in self.keys:
            try:
                self._load(k, "R", f"{probe}|R|{n}|0"); ok.append(True)
            except KeyError:
                ok.append(False)
        return ok

    def preds(self, probe, n, block, arm, d, ok):
        return np.concatenate([self._load(k, block, f"{probe}|{arm}|{n}|{d}") for k, o in zip(self.keys, ok) if o])

    def score(self, probe, n, block, arm):
        """Mean over draws of pooled macro-F1, x100: (point, bootstrap samples)."""
        f = CACHE / f"{self.ds}__{probe}__{n}__{block}__{arm}.npz"
        if f.exists():
            z = np.load(f)
            return float(z["pt"]), z["s"]
        draws = [0] if n == "all" else (range(10) if probe != "nonlinear" else range(3))
        ok = self.folds_with(probe, n)
        mask = np.concatenate([np.full(sz, o) for sz, o in zip(self.sizes, ok)])
        y, W = self.y[mask], self.W[:, mask]
        pts, sams = [], []
        for d in draws:
            pr = self.preds(probe, n, block, arm, d, ok)
            pts.append(M.macro_f1(y, pr, self.cls))
            sams.append(M.macro_f1_weighted_batch(y, pr, self.cls, W))
        pt, s = 100 * float(np.mean(pts)), 100 * np.mean(sams, 0)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".{_os.getpid()}.tmp.npz")
        np.savez(tmp, pt=pt, s=s)
        _os.replace(tmp, f)   # atomic: several processes share the cache
        return pt, s


def avg(xs):
    return float(np.mean([x[0] for x in xs])), np.mean([x[1] for x in xs], 0)


def diff(a, b, **kw):
    d, s = a[0] - b[0], a[1] - b[1]
    return dict(**kw, n_units=None, mean=d, lo95=float(np.percentile(s, 2.5)), hi95=float(np.percentile(s, 97.5)))


def r_block(probe):
    return "R"


# ------------------------------------------------------------------ B1
def b1():
    rows = []
    for probe, ns in [("linear", LIN_N), ("nonlinear", NL_N)]:
        d = track_a(probe)
        for n in ns:
            R, F = wide(d, n, "R"), wide(d, n, "fused")
            for f in FAMS:
                cols = pres(f) + twins(f)
                if not set(cols) <= set(F.columns):
                    continue
                ds = F[cols].dropna().index.intersection(R.dropna().index)
                bp = F.loc[ds, pres(f)].mean(1) - R[ds]
                bt = F.loc[ds, twins(f)].mean(1) - R[ds]
                for q, x in [("B(E_pre)", bp), ("B(E_twin)", bt), ("G_cond", bp - bt)]:
                    rows.append(ci(x, track="A", dataset="audit set", probe=probe, n=n, encoder=f, quantity=q))
    for ds in TB:
        P = Pooled(ds)
        for probe, ns in [("linear", LIN_N), ("nonlinear", NL_N)]:
            for n in ns:
                if ds == "wisdm" and n == "all":
                    continue   # A17.1: not computed
                R = P.score(probe, n, "R", "R")
                for f in FAMS:
                    fp = avg([P.score(probe, n, b, "fused") for b in pres(f)])
                    ft = avg([P.score(probe, n, b, "fused") for b in twins(f)])
                    for q, a, b in [("B(E_pre)", fp, R), ("B(E_twin)", ft, R), ("G_cond", fp, ft)]:
                        rows.append(diff(a, b, track="B", dataset=ds, probe=probe, n=n, encoder=f, quantity=q))
        print("b1", ds, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b1_split.csv", index=False)
    return out


# ------------------------------------------------------------------ B2 (a)
def b2a():
    rows, curve = [], []
    lin, nl = track_a("linear", [0, 1, 2]), track_a("nonlinear")
    for n in NL_N:
        Rl, Rt = wide(lin, n, "R"), wide(nl, n, "R")
        Fl, Ft = wide(lin, n, "fused"), wide(nl, n, "fused")
        better_avg = "linear" if Rl.mean() >= Rt.mean() else "tabpfn"
        for f in ENC:
            ds = Ft[pres(f) + twins(f)].dropna().index.intersection(Fl.dropna(how="all").index)
            ds = ds.intersection(Rl.index).intersection(Rt.index)
            sc = pd.DataFrame({"lin_R": Rl[ds], "tab_R": Rt[ds], "lin_pre": Fl.loc[ds, pres(f)[0]],
                               "tab_pre": Ft.loc[ds, pres(f)[0]], "lin_twin": Fl.loc[ds, twins(f)].mean(1),
                               "tab_twin": Ft.loc[ds, twins(f)].mean(1)})
            for c in sc.columns:
                rows.append(ci(sc[c], track="A", n=n, encoder=f, quantity=f"score {c}"))
            best = np.maximum(sc.lin_R, sc.tab_R)
            rows.append(ci(sc.tab_pre - best, track="A", n=n, encoder=f,
                           quantity="tab(R+E_pre) - max(lin R, tab R) per dataset [oracle]"))
            rows.append(ci(sc.tab_pre - (sc.lin_R if better_avg == "linear" else sc.tab_R), track="A", n=n,
                           encoder=f, quantity=f"tab(R+E_pre) - better-on-average R probe ({better_avg})"))
            rows.append(ci(sc.tab_twin - best, track="A", n=n, encoder=f,
                           quantity="tab(R+E_twin) - max(lin R, tab R) per dataset [oracle]"))
            rows.append(ci(sc.lin_pre - best, track="A", n=n, encoder=f,
                           quantity="lin(R+E_pre) - max(lin R, tab R) per dataset [oracle]"))
    # B(Hydra) and the planted curve under TabPFN (same function as section 7.1)
    pdf = S3.per_dataset(stage1()[stage1().track == "A"], "nonlinear")
    val, _ = S3.validity(pdf, NL_N)
    val.to_csv(OUT / "b2a_validity_tabpfn.csv", index=False)
    # Track B absolute scores (pooled)
    for ds in TB:
        P = Pooled(ds)
        for n in NL_N:
            sc = {("linear", "R"): P.score("linear", n, "R", "R"), ("nonlinear", "R"): P.score("nonlinear", n, "R", "R")}
            for f in ENC:
                for pr in ("linear", "nonlinear"):
                    sc[(pr, "pre")] = P.score(pr, n, pres(f)[0], "fused")
                    sc[(pr, "twin")] = avg([P.score(pr, n, b, "fused") for b in twins(f)])
                for (pr, a), v in sc.items():
                    if a == "R" and f != ENC[0]:
                        continue
                    rows.append(dict(track="B", dataset=ds, n=n, encoder=f if a != "R" else "-",
                                     quantity=f"score {'lin' if pr == 'linear' else 'tab'}_{a}", mean=v[0],
                                     lo95=np.percentile(v[1], 2.5), hi95=np.percentile(v[1], 97.5)))
                best = sc[("linear", "R")] if sc[("linear", "R")][0] >= sc[("nonlinear", "R")][0] else sc[("nonlinear", "R")]
                rows.append(diff(sc[("nonlinear", "pre")], best, track="B", dataset=ds, n=n, encoder=f,
                                 quantity="tab(R+E_pre) - better R probe (pooled)"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b2a_tabpfn_strength.csv", index=False)
    return out


# ------------------------------------------------------------------ B4
def b4():
    d = track_a("linear")
    d = d[d.n == "5"]
    odd, even = d[d.draw % 2 == 1], d[d.draw % 2 == 0]
    R_odd = wide(odd, "5", "R")
    Re, Fe = wide(even, "5", "R"), wide(even, "5", "fused")
    rows, units = [], []
    st = stage1()
    for f in ENC:
        ds = Fe[pres(f) + twins(f)].dropna().index.intersection(R_odd.index)
        bp = Fe.loc[ds, pres(f)[0]] - Re[ds]
        gc = Fe.loc[ds, pres(f)[0]] - Fe.loc[ds, twins(f)].mean(1)
        cuts = np.quantile(R_odd[ds], [1 / 3, 2 / 3])
        binA = np.digitize(R_odd[ds], cuts)
        rng = np.random.default_rng(0)
        for q, x in [("B(E_pre)", bp), ("G_cond", gc)]:
            rho = spearmanr(R_odd[ds], x).statistic
            bs = [spearmanr(R_odd[ds].values[i], x.values[i]).statistic
                  for i in (rng.integers(0, len(ds), len(ds)) for _ in range(2000))]
            rows.append(dict(encoder=f, quantity=q, track="A", spearman_vs_R_odd=rho,
                             lo95=np.nanpercentile(bs, 2.5), hi95=np.nanpercentile(bs, 97.5), n_units=len(ds)))
            for b in range(3):
                m = binA == b
                r = ci(x[m], encoder=f, quantity=q, track="A", bin=["low R", "mid R", "high R"][b])
                r["R_odd_mean"] = float(R_odd[ds][m].mean())
                rows.append(r)
        # Track B units (dataset x fold), same cut points; per-fold macro-F1
        tb = st[(st.track == "B") & (st.probe == "linear") & (st.n == "5")]
        for (dsn, fold), g in tb.groupby(["dataset", "fold"]):
            Ro = g[(g.arm == "R") & (g.draw % 2 == 1)].score.mean()
            ge = g[g.draw % 2 == 0]
            Rev = ge[ge.arm == "R"].score.mean()
            fp = ge[(ge.arm == "fused") & (ge.block == pres(f)[0])].score.mean()
            ft = ge[(ge.arm == "fused") & ge.block.isin(twins(f))].score.mean()
            units.append(dict(encoder=f, track="B", unit=f"{dsn}__f{fold}", R_odd=Ro, B_pre=fp - Rev, G_cond=fp - ft,
                              bin=["low R", "mid R", "high R"][int(np.digitize(Ro, cuts))]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b4_headroom.csv", index=False)
    pd.DataFrame(units).to_csv(OUT / "b4_trackB_units.csv", index=False)
    return out


# ------------------------------------------------------------------ B5
def b5():
    from freeze_or_rocket.units import get_unit, trackb_unit_keys
    rows = []
    for ds in ("mhealth", "harth", "wisdm"):
        for k in trackb_unit_keys((ds,)):
            u = get_unit(*k)
            y, g = u.yE[u.probeE], u.gE[u.probeE]
            cls = np.array(sorted(set(u.classes.tolist())))
            W = M.subject_weights(g, 2000, 0)

            def sc(block, arm):
                pts, sams = [], []
                for d in range(10):
                    pr = Pooled._load(k, block, f"linear|{arm}|5|{d}")
                    pts.append(M.macro_f1(y, pr, cls)); sams.append(M.macro_f1_weighted_batch(y, pr, cls, W))
                return 100 * np.mean(pts), 100 * np.mean(sams, 0)
            R = sc("R", "R")
            for f in FAMS:
                fp = avg([sc(b, "fused") for b in pres(f)])
                ft = avg([sc(b, "fused") for b in twins(f)])
                for q, a, b in [("B(E_pre)", fp, R), ("B(E_twin)", ft, R), ("G_cond", fp, ft)]:
                    r = diff(a, b, dataset=ds, fold=k[1], encoder=f, quantity=q)
                    r["n_subjects_E"] = len(np.unique(g))
                    rows.append(r)
            print("b5", k, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b5_trackB_per_fold.csv", index=False)
    return out


# ------------------------------------------------------------------ C1
def c1():
    rows = []
    d = track_a("linear")
    for n in ("5", "all"):
        R, A, F = wide(d, n, "R"), wide(d, n, "alone"), wide(d, n, "fused")
        for f in FAMS:
            ds = F[pres(f) + twins(f)].dropna().index.intersection(A[pres(f) + twins(f) + ["hydra"]].dropna().index)
            Ep, Et, H = A.loc[ds, pres(f)].mean(1), A.loc[ds, twins(f)].mean(1), A.loc[ds, "hydra"]
            RE = F.loc[ds, pres(f)].mean(1)
            for q, x in [("score R", R[ds]), ("score E_pre", Ep), ("score E_twin", Et), ("score Hydra", H),
                         ("score R+E_pre", RE), ("B(E_pre | R)", RE - R[ds]), ("B(R | E_pre)", RE - Ep)]:
                rows.append(ci(x, track="A", dataset="audit set", n=n, encoder=f, quantity=q))
    for ds in TB:
        P = Pooled(ds)
        for n in ("5", "all"):
            if ds == "wisdm" and n == "all":
                continue
            R, H = P.score("linear", n, "R", "R"), P.score("linear", n, "hydra", "alone")
            for f in FAMS:
                Ep = avg([P.score("linear", n, b, "alone") for b in pres(f)])
                Et = avg([P.score("linear", n, b, "alone") for b in twins(f)])
                RE = avg([P.score("linear", n, b, "fused") for b in pres(f)])
                for q, v in [("score R", R), ("score E_pre", Ep), ("score E_twin", Et), ("score Hydra", H),
                             ("score R+E_pre", RE)]:
                    rows.append(dict(track="B", dataset=ds, n=n, encoder=f, quantity=q, mean=v[0],
                                     lo95=np.percentile(v[1], 2.5), hi95=np.percentile(v[1], 97.5)))
                rows.append(diff(RE, R, track="B", dataset=ds, n=n, encoder=f, quantity="B(E_pre | R)"))
                rows.append(diff(RE, Ep, track="B", dataset=ds, n=n, encoder=f, quantity="B(R | E_pre)"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "c1_asymmetry.csv", index=False)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["b1", "b2a", "b4", "b5", "c1"]
    for t in todo:
        globals()[t]()
        print("done", t, flush=True)



# ------------------------------------------------------------------ B3 (after b1: uses its cache)
EXPOSURE_B3 = {
    # Track A (UCR audit set) and Track B status per checkpoint, from the papers (reports/exploratory.md B3)
    "moment": {"A": "exposed (UCR train splits)", "uci_har": "not listed", "mhealth": "not listed",
               "harth": "not listed", "wisdm": "not listed"},
    "mantis": {"A": "exposed (UCR train splits)", "uci_har": "exposed (UCI HAR; split not stated)",
               "mhealth": "not listed", "harth": "not listed", "wisdm": "not listed"},
    "mantis_plus": {k: "clean (synthetic only)" for k in ["A", "uci_har", "mhealth", "harth", "wisdm"]},
    "mantis_v2": {k: "clean (synthetic only)" for k in ["A", "uci_har", "mhealth", "harth", "wisdm"]},
    "chronos": {k: "clean (no UCR/UEA/HAR)" for k in ["A", "uci_har", "mhealth", "harth", "wisdm"]},
}


def b3():
    b = pd.read_csv(OUT / "b1_split.csv")
    b["n"] = b.n.astype(str)
    b = b[(b.n == "5") & b.encoder.isin(ENC)]
    rows = []
    for r in b.itertuples():
        unit = "A" if r.track == "A" else r.dataset
        st = EXPOSURE_B3[r.encoder][unit]
        placebo = EXPOSURE_B3["mantis"][unit] if r.encoder == "mantis_plus" else None
        rows.append(dict(encoder=r.encoder, track=r.track, dataset=r.dataset, probe=r.probe,
                         quantity=r.quantity, mean=r.mean, lo95=r.lo95, hi95=r.hi95, exposure=st,
                         split_by_mantis8m=placebo))
    # Mantis-8M minus Mantis+ (identical twins: difference of fused pre scores, twin noise cancels)
    d = track_a("linear")
    F = wide(d, "5", "fused")
    x = F["mantis__pre"] - F["mantis_plus__pre"]
    rows.append(ci(x.dropna(), encoder="mantis - mantis_plus", track="A", dataset="audit set", probe="linear",
                   quantity="G_cond difference", exposure="exposed vs clean"))
    for probe in ("linear", "nonlinear"):
        for ds in TB:
            P = Pooled(ds)
            rows.append(diff(P.score(probe, "5", "mantis__pre", "fused"), P.score(probe, "5", "mantis_plus__pre", "fused"),
                             encoder="mantis - mantis_plus", track="B", dataset=ds, probe=probe,
                             quantity="G_cond difference", exposure=EXPOSURE_B3["mantis"][ds] + " vs clean"))
    dn = track_a("nonlinear")
    Fn = wide(dn, "5", "fused")
    rows.append(ci((Fn["mantis__pre"] - Fn["mantis_plus__pre"]).dropna(), encoder="mantis - mantis_plus", track="A",
                   dataset="audit set", probe="nonlinear", quantity="G_cond difference", exposure="exposed vs clean"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b3_exposure.csv", index=False)
    return out


if __name__ == "__main__":
    main()
