"""EXPLORATORY R1 (DEVIATIONS X18): one per-dataset table across benchmarks, n = 5, linear probe, learned w.

No new score: every value is read from a committed summary file or recomputed (point value only) from the
committed per-unit probe outputs with the same functions as the source stats script; recomputed values are
checked against the committed summaries (max |diff| printed, written to results/paper/r1_checks.csv).
Writes results/paper/per_dataset_all.csv (see results/paper/README.md).
Usage: PYTHONPATH=src .venv/bin/python scripts/paper/r1_per_dataset_all.py [--no-r3]
(--no-r3: leave out the R3 @L rows of MONSTER and UEA, e.g. while R3 runs)
"""
import json
import re
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/b"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import all_unit_keys, get_unit, monster_set, trackb_unit_keys, uea_set  # noqa: E402

S = import_module("03_stats")
A2 = import_module("20_a2_stats")
BS = import_module("bstats")
B45 = import_module("b45_stats")
AUD = ROOT / "results" / "audit"
B5 = ROOT / "results" / "b5"
R3 = ROOT / "results" / "r3"
OUT = ROOT / "results" / "paper"
META = ROOT / "results" / "paper" / "sources"
TW = [f"twin{s}" for s in (0, 7, 42, 123, 2026)]

NAME = {"moment": "MOMENT", "mantis": "Mantis-8M", "mantis_plus": "Mantis+", "mantis_v2": "MantisV2",
        "chronos": "Chronos-T5", "chronos2": "Chronos-2", "timesfm": "TimesFM-2.5", "toto": "Toto",
        "hydra": "Hydra", "mr_hydra": "MR-Hydra"}
LNAME = {"mantis": "Mantis-8M@L2", "mantis_plus": "Mantis+@L1", "mantis_v2": "MantisV2@L2"}
LAYER = {"mantis": 2, "mantis_plus": 1, "mantis_v2": 2}
PRIMARY = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
NEW = ["chronos2", "timesfm", "toto"]
WEAR_ORIG = ["uci_har", "mhealth", "harth", "wisdm"]
WEAR_A2 = ["capture24", "hhar", "pamap2"]
A3 = ["ptbxl", "sleep_edf"]
COLS = ["benchmark", "dataset", "encoder", "row_type", "score_type", "units", "acc_R", "acc_E_pre", "acc_E_twin",
        "acc_R_E_pre", "acc_R_E_twin", "B_pre", "B_twin", "G_cond", "G_alone", "B_R_given_E_pre", "mean_w_pre",
        "mean_w_twin", "length", "channels", "classes", "n_fit", "n_eval", "domain", "exposure", "exposure_note",
        "source"]
CHECKS = []


# ------------------------------------------------------------------ helpers
def from_q(q, bench, enc, src, score="accuracy", units=1, rtype="encoder"):
    rows = []
    for ds, r in q.iterrows():
        rows.append(dict(benchmark=bench, dataset=ds, encoder=enc, row_type=rtype, score_type=score, units=units,
                         acc_R=r.R, acc_E_pre=r.alone_pre, acc_E_twin=r.alone_rand, acc_R_E_pre=r.fused_pre,
                         acc_R_E_twin=r.fused_rand, B_pre=r.B_pre, B_twin=r.B_rand, G_cond=r.G_cond,
                         G_alone=r.G_alone, mean_w_pre=r.w_pre, mean_w_twin=r.w_rand, source=src))
    return rows


def committed(path, bench, encoders, n=None):
    d = pd.read_csv(ROOT / path)
    if n is not None and "n" in d:
        d = d[d.n.astype(str) == str(n)]
    rows = []
    for enc in encoders:
        q = d[d.encoder == enc].set_index("dataset")
        rows += from_q(q, bench, NAME[enc], path)
    return rows


def ref_rows_single(names, bench, track_pattern):
    """Hydra / MR-Hydra on single-unit benchmarks: accuracy, from results/audit/<ds>__f0/<block>*.csv."""
    rows = []
    for ds in names:
        for b in ("hydra", "mr_hydra"):
            fs = sorted((AUD / f"{ds}__f0").glob(f"{b}*.csv"))
            fs = [f for f in fs if not f.name.endswith(".tmp.csv") and re.fullmatch(rf"{b}(~[0-9a-z-]+)?\.csv", f.name)]
            Rf = [f for f in sorted((AUD / f"{ds}__f0").glob("R*.csv")) if re.fullmatch(r"R(~[0-9a-z-]+)?\.csv", f.name)]
            if not fs:
                continue
            d = pd.concat([pd.read_csv(f) for f in fs + Rf], ignore_index=True)
            d = d[(d.probe == "linear") & (d.n.astype(str) == "5")]
            R = d[d.arm == "R"].acc.mean() * 100
            a = d[(d.arm == "alone") & (d.block == b)].acc.mean() * 100
            f = d[(d.arm == "fused") & (d.block == b)].acc.mean() * 100
            w = d[(d.arm == "fused") & (d.block == b)].w.mean()
            rows.append(dict(benchmark=bench, dataset=ds, encoder=NAME[b], row_type="reference",
                             score_type="accuracy", units=1, acc_R=R, acc_E_pre=a, acc_R_E_pre=f, B_pre=f - R,
                             mean_w_pre=w, source=f"results/audit/{ds}__f0/{b}*.csv"))
    return rows


class Point:
    """Point value of the Track B / A3 score: macro-F1 x 100 over the pooled eval rows of all folds, mean over
    draws (20_a2_stats.Scorer / 23_a3_stats.FastScorer point value, without the bootstrap)."""

    def __init__(self, ds):
        self.keys = [f"{d}__f{f}" for d, f in trackb_unit_keys((ds,))]
        ys, cls, self.meta = [], set(), []
        for i, k in enumerate(self.keys):
            u = get_unit(ds, i)
            ys.append(u.yE[u.probeE]); cls |= set(u.classes.tolist())
            self.meta.append((u.XF.shape, int(u.probeE.sum()), len(u.classes)))
        self.y, self.cls = np.concatenate(ys), np.array(sorted(cls))
        self._c = {}

    def score(self, root, block, arm, n="5"):
        ck = (str(root), block, arm, n)
        if ck not in self._c:
            self._c[ck] = 100 * np.mean([M.macro_f1(self.y, np.concatenate(
                [A2.load_pred(root, k, block, f"linear|{arm}|{n}|{d}") for k in self.keys]), self.cls)
                for d in range(10)])
        return self._c[ck]

    def w(self, root, block):
        ws = []
        for k in self.keys:
            for f in [root / k / f"{block}.csv"] + sorted((root / k).glob(f"{block}~*.csv")):
                if f.exists():
                    d = pd.read_csv(f)
                    d = d[(d.arm == "fused") & (d.probe == "linear") & (d.n.astype(str) == "5")]
                    if len(d):
                        ws.append(d.w.mean()); break
        return float(np.mean(ws)) if ws else np.nan


def multi_rows(ds, bench, fams, root=AUD, pre="pre", twins=None, names=NAME, R_root=None, src=None):
    sc = POINT[ds]
    out = []
    R = sc.score(R_root or root, "R", "R")
    for fam in fams:
        p = f"{fam}__{pre(fam) if callable(pre) else pre}"
        tw = [f"{fam}__{t}" for t in (twins(fam) if callable(twins) else (twins or TW))]
        try:
            ap, fp = sc.score(root, p, "alone"), sc.score(root, p, "fused")
            at = np.mean([sc.score(root, t, "alone") for t in tw])
            ft = np.mean([sc.score(root, t, "fused") for t in tw])
        except KeyError as e:
            MISSING.append(dict(benchmark=bench, dataset=ds, encoder=names[fam], reason=f"no predictions: {e}"))
            continue
        out.append(dict(benchmark=bench, dataset=ds, encoder=names[fam], row_type="encoder", score_type="macro-F1",
                        units=len(sc.keys), acc_R=R, acc_E_pre=ap, acc_E_twin=at, acc_R_E_pre=fp, acc_R_E_twin=ft,
                        B_pre=fp - R, B_twin=ft - R, G_cond=fp - ft, G_alone=ap - at, mean_w_pre=sc.w(root, p),
                        mean_w_twin=float(np.mean([sc.w(root, t) for t in tw])),
                        source=src or f"{root.relative_to(ROOT)}/{ds}__f*/ (preds.npz)"))
    for b in ("hydra", "mr_hydra"):
        if root is not AUD:
            continue
        try:
            a, f = sc.score(AUD, b, "alone"), sc.score(AUD, b, "fused")
        except KeyError as e:
            MISSING.append(dict(benchmark=bench, dataset=ds, encoder=NAME[b], reason=f"no predictions: {e}"))
            continue
        out.append(dict(benchmark=bench, dataset=ds, encoder=NAME[b], row_type="reference", score_type="macro-F1",
                        units=len(sc.keys), acc_R=R, acc_E_pre=a, acc_R_E_pre=f, B_pre=f - R,
                        mean_w_pre=sc.w(AUD, b), source=f"results/audit/{ds}__f*/{b}*.preds.npz"))
    return out


def check(rows, path, bench, encs, n=None, key_cols=("acc_R", "acc_E_pre", "acc_E_twin", "acc_R_E_pre",
                                                      "acc_R_E_twin", "B_pre", "B_twin", "G_cond", "G_alone")):
    d = pd.read_csv(ROOT / path)
    if n is not None and "n" in d:
        d = d[d.n.astype(str) == str(n)]
    mine = pd.DataFrame([r for r in rows if r["benchmark"] == bench])
    inv = {v: k for k, v in {**NAME, **LNAME}.items()}
    for _, c in d.iterrows():
        if c.encoder not in encs:
            continue
        m = mine[(mine.dataset == c.dataset) & (mine.encoder.map(lambda e: inv.get(e)) == c.encoder)]
        if bench in ("UCR", "wearables (original)") and "@" not in str(m.encoder.iloc[0] if len(m) else ""):
            m = m[~m.encoder.str.contains("@")]
        if len(m) != 1:
            continue
        for k in key_cols:
            if k in c and pd.notna(c[k]):
                CHECKS.append(dict(source=path, dataset=c.dataset, encoder=c.encoder, column=k,
                                   committed=c[k], table=m.iloc[0][k], abs_diff=abs(c[k] - m.iloc[0][k])))


# ------------------------------------------------------------------ metadata
def domain_maps():
    ucr = pd.read_csv(META / "ucr_DataSummary.csv", encoding="utf-8-sig")
    ucr.columns = [c.strip() for c in ucr.columns]
    dom = {("UCR", r.Name.strip()): r.Type.strip() for r in ucr.itertuples()}
    for r in pd.read_csv(META / "uea_categories.csv").itertuples():
        dom[("UEA", r.dataset)] = r.category
    for r in pd.read_csv(META / "monster_categories.csv").itertuples():
        dom[("MONSTER", r.dataset)] = r.category
    return dom


EXPOSED_M8_UEA_EXCLUDED = {"EigenWorms"}


def exposure(bench, ds, enc):
    """Flag from reports/exposure.md and reports/new_data_candidates.md (rules in results/paper/README.md)."""
    base = enc.split("@")[0]
    note = ""
    if base in ("Hydra", "MR-Hydra"):
        return "not applicable", "reference block, no pretraining"
    if base in ("TimesFM-2.5", "Toto"):
        return "not documented", "corpus partly not enumerated (exposure.md, Addendum 2)"
    if base in ("Mantis+", "MantisV2"):
        return "not named", "synthetic-only corpus (CauKer)"
    if base in ("Chronos-T5", "Chronos-2"):
        return "not named", ""
    if bench == "MONSTER" and ds == "InsectSound" and base in ("MOMENT", "Mantis-8M"):
        note = "partial source overlap with UCR InsectWingbeatSound, by our reading (new_data_candidates.md)"
    if base == "MOMENT":
        if bench in ("UCR", "UEA"):
            return "exposed", "train splits (Table 16)"
        return "not named", note
    if base == "Mantis-8M":
        if bench == "UCR" or (bench == "UEA" and ds not in EXPOSED_M8_UEA_EXCLUDED):
            return "exposed", "train splits (2502.15637 v1 Sec. 2.4)"
        if bench == "UEA":
            return "not named", "excluded from the corpus by 2502.15637 v1 Sec. 2.4"
        if ds == "uci_har":
            return "exposed", "HAR (Anguita et al., 2013); split not stated"
        if ds == "sleep_edf":
            return "exposed", "SleepEEG (Kemp et al., 2000) = Sleep-EDF, our inference"
        return "not named", note
    return "not documented", "no rule"


def unit_meta(bench, ds):
    if bench == "MONSTER":
        c = pd.read_csv(ROOT / "results/a4/chance_and_classes.csv").set_index("dataset").loc[ds]
        return dict(length=c.length, channels=c.channels, classes=c.classes_probed, n_fit=c.n_fit,
                    n_eval=c.n_eval_probed)
    if ds in POINT:
        m = POINT[ds].meta
        return dict(length=m[0][0][2], channels=m[0][0][1], classes=len(POINT[ds].cls),
                    n_fit=float(np.mean([x[0][0] for x in m])), n_eval=int(sum(x[1] for x in m)))
    u = get_unit(ds, 0)
    return dict(length=u.XF.shape[2], channels=u.XF.shape[1], classes=len(u.classes), n_fit=len(u.XF),
                n_eval=int(u.probeE.sum()))


# ------------------------------------------------------------------ main
MISSING = []
POINT = {}


def r3_rows(bench, names):
    """R3 @L rows (MONSTER, UEA), accuracy, as A4 / Track U: R and blocks from results/r3."""
    if not R3.exists() or "--no-r3" in sys.argv:
        return []
    rows = []
    d = BS.load_dir(R3)
    d = d[d.dataset.isin(names)].copy()
    if not len(d):
        return []
    d["score"] = d.acc * 100
    lin = S.per_dataset(B45.rename_layer(d))
    for fam in LNAME:
        try:
            q = S.quantities(lin, "5", fam)
        except KeyError as e:
            MISSING.append(dict(benchmark=bench, dataset="*", encoder=LNAME[fam], reason=f"R3 incomplete: {e}"))
            continue
        rows += from_q(q, bench, LNAME[fam], f"results/r3/<ds>__f0/ ({bench}, R3 exploratory)")
    return rows


def main():
    rows = []
    ucr_names = [k[0] for k in all_unit_keys("A")]
    # UCR: primary (Stage 1), new (A1), B5 layer rows
    rows += committed("results/stats/per_dataset_trackA_n5.csv", "UCR", PRIMARY)
    rows += committed("results/a1/per_dataset.csv", "UCR", NEW, n=5)
    b5 = B45.ucr(B45.rename_layer(BS.load_dir(B5)))
    lin = S.per_dataset(b5)
    for fam in LNAME:
        rows += from_q(S.quantities(lin, "5", fam), "UCR", LNAME[fam], "results/b5/<ds>__f0/ (b45_stats b5 inputs)")
    rows += ref_rows_single(ucr_names, "UCR", "A")
    # UEA
    rows += committed("results/uea/per_dataset_n5.csv", "UEA", PRIMARY)
    rows += committed("results/uea_new/per_dataset_n5.csv", "UEA", NEW)
    rows += ref_rows_single(uea_set(), "UEA", "U")
    rows += r3_rows("UEA", uea_set())
    # MONSTER
    rows += committed("results/a4/per_dataset.csv", "MONSTER", PRIMARY + NEW, n=5)
    rows += ref_rows_single(monster_set(), "MONSTER", "M")
    rows += r3_rows("MONSTER", monster_set())
    for r in rows:
        r["units"] = 1
    # Wearables and A3: pooled macro-F1 point values from stored predictions
    for ds in WEAR_ORIG + WEAR_A2 + A3:
        POINT[ds] = Point(ds)
    for ds in WEAR_ORIG:
        rows += multi_rows(ds, "wearables (original)", PRIMARY + NEW)
        rows += multi_rows(ds, "wearables (original)", list(LNAME), root=B5, pre=lambda f: f"L{LAYER[f]}pre",
                           twins=lambda f: [f"L{LAYER[f]}{t}" for t in TW], names=LNAME,
                           src=f"results/b5/{ds}__f*/ (preds.npz, b45_stats b5 inputs)")
    for ds in WEAR_A2:
        rows += multi_rows(ds, "wearables (A2)", PRIMARY + NEW)
    for ds in A3:
        rows += multi_rows(ds, "A3", PRIMARY + NEW)
    # checks against committed summaries
    check(rows, "results/a2/a5_report_n5.csv", "wearables (A2)", PRIMARY + NEW)
    check(rows, "results/a1b_wearables/table.csv", "wearables (original)", NEW)
    check(rows, "results/a3/a5_report_n5.csv", "A3", PRIMARY + NEW)
    check(rows, "results/b5/b5_trackB.csv", "wearables (original)", list(LNAME))
    t = pd.DataFrame(rows)
    t["B_R_given_E_pre"] = t.acc_R_E_pre - t.acc_E_pre
    dom = domain_maps()
    t["domain"] = [("motion" if b.startswith("wearables") else {"ptbxl": "ECG", "sleep_edf": "EEG"}.get(d)
                    if b == "A3" else dom.get((b, d), "none")) for b, d in zip(t.benchmark, t.dataset)]
    ex = [exposure(b, d, e) for b, d, e in zip(t.benchmark, t.dataset, t.encoder)]
    t["exposure"], t["exposure_note"] = [x[0] for x in ex], [x[1] for x in ex]
    meta = {}
    for b, d in set(zip(t.benchmark, t.dataset)):
        meta[(b, d)] = unit_meta(b, d)
    for k in ("length", "channels", "classes", "n_fit", "n_eval"):
        t[k] = [meta[(b, d)][k] for b, d in zip(t.benchmark, t.dataset)]
    t.loc[t.row_type == "reference", "acc_E_twin"] = np.nan
    t = t[COLS]
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "per_dataset_all.csv", index=False)
    pd.DataFrame(MISSING).to_csv(OUT / "r1_missing.csv", index=False)
    c = pd.DataFrame(CHECKS)
    c.to_csv(OUT / "r1_checks.csv", index=False)
    print(t.groupby("benchmark").size().to_string())
    print(t.groupby("encoder").size().to_string())
    print(pd.crosstab(t.encoder, t.benchmark).to_string())
    if len(c):
        print("checks:", len(c), "max |diff|", c.abs_diff.max())
        print(c.groupby("source").abs_diff.max().to_string())
    print("missing:", MISSING)


if __name__ == "__main__":
    main()
