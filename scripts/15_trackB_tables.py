"""Track B tables for steering item 4 (EXPLORATORY, DEVIATIONS X3). Reads stored predictions only.
Scores are macro-F1 x 100, n = 5, linear probe, mean over draws 0-9.
  pooled  per dataset: folds pooled, subject-clustered bootstrap (2,000, seed 0), as Stage 1 Track B
  unit    per dataset x fold: subject bootstrap within the fold (2,000, seed 0)
Outputs results/steering/4a_trackB_{dataset,unit}.csv, 4b_x3a_{dataset,unit}.csv, 4c_x3b_{dataset,unit}.csv
Usage: python scripts/15_trackB_tables.py [4a] [x3a] [x3b]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT  # noqa: E402

AUD = ROOT / "results" / "audit"
E1 = ROOT / "results" / "exploratory" / "e1"
X3 = ROOT / "results" / "x3"
OUT = ROOT / "results" / "steering"
DS = ("uci_har", "mhealth", "harth", "wisdm")
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]


def load(root, k, block, key):
    ud = root / f"{k[0]}__f{k[1]}"
    for f in [ud / f"{block}.preds.npz"] + sorted(ud.glob(f"{block}~*.preds.npz")):
        if f.exists():
            z = np.load(f)
            if key in z:
                return z[key]
    raise KeyError(f"{root.name} {k} {block} {key}")


class Scorer:
    """Pooled (all folds of a dataset) or single-unit scorer with a subject bootstrap."""

    def __init__(self, keys):
        from freeze_or_rocket.units import get_unit
        self.keys = keys
        ys, gs, cls = [], [], set()
        for k in keys:
            u = get_unit(*k)
            ys.append(u.yE[u.probeE]); gs.append(u.gE[u.probeE]); cls |= set(u.classes.tolist())
        self.y, g, self.cls = np.concatenate(ys), np.concatenate(gs), np.array(sorted(cls))
        self.W = M.subject_weights(g, 2000, 0)
        self.n_subj = len(np.unique(g))
        self._c = {}

    def score(self, root, block, arm):
        ck = (str(root), block, arm)
        if ck not in self._c:
            pts, sams = [], []
            for d in range(10):
                pr = np.concatenate([load(root, k, block, f"linear|{arm}|5|{d}") for k in self.keys])
                pts.append(M.macro_f1(self.y, pr, self.cls))
                sams.append(M.macro_f1_weighted_batch(self.y, pr, self.cls, self.W))
            self._c[ck] = (100 * float(np.mean(pts)), 100 * np.mean(sams, 0))
        return self._c[ck]


def avg(xs):
    return float(np.mean([x[0] for x in xs])), np.mean([x[1] for x in xs], 0)


def row(x, **kw):
    return dict(**kw, mean=x[0], lo95=float(np.percentile(x[1], 2.5)), hi95=float(np.percentile(x[1], 97.5)))


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def table(sc, base_root, base_block, alone_root, fused_root, extra_refs=(), **kw):
    """Rows of absolute scores and differences for one scorer (dataset or unit)."""
    rows = []
    R = sc.score(base_root, base_block, "R")
    rows.append(row(R, encoder="-", quantity="score(baseline)", **kw))
    for ref_name, ref_root, ref_block in extra_refs:
        rows.append(row(sub(sc.score(ref_root, ref_block, "fused"), R), encoder="-", quantity=f"B({ref_name})", **kw))
    for f in ENC:
        pre, tw = f"{f}__pre", [f"{f}__{t}" for t in TWINS]
        ap, at = sc.score(alone_root, pre, "alone"), avg([sc.score(alone_root, t, "alone") for t in tw])
        fp, ft = sc.score(fused_root, pre, "fused"), avg([sc.score(fused_root, t, "fused") for t in tw])
        for q, x in [("score(E_pre)", ap), ("score(E_twin)", at), ("score(baseline+E_pre)", fp),
                     ("score(baseline+E_twin)", ft), ("B(E_pre)", sub(fp, R)), ("B(E_twin)", sub(ft, R)),
                     ("G_cond", sub(fp, ft)), ("G_alone", sub(ap, at))]:
            rows.append(row(x, encoder=f, quantity=q, **kw))
    return rows


def run(name, base_root, base_block, alone_root, fused_root, refs):
    from freeze_or_rocket.units import trackb_unit_keys
    rd, ru = [], []
    for ds in DS:
        keys = trackb_unit_keys((ds,))
        rd += table(Scorer(keys), base_root, base_block, alone_root, fused_root, refs, dataset=ds, unit="pooled")
        for k in keys:
            ru += table(Scorer([k]), base_root, base_block, alone_root, fused_root, refs, dataset=ds,
                        unit=f"{k[0]}__f{k[1]}")
        print(name, ds, flush=True)
    pd.DataFrame(rd).to_csv(OUT / f"{name}_dataset.csv", index=False)
    pd.DataFrame(ru).to_csv(OUT / f"{name}_unit.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["4a", "x3a", "x3b"]
    if "4a" in todo:
        run("4a_trackB", AUD, "R", AUD, AUD, [("Hydra", AUD, "hydra"), ("QUANT", AUD, "quant"),
                                              ("MR-Hydra", AUD, "mr_hydra"), ("Catch22", AUD, "catch22")])
    if "x3a" in todo:
        run("4b_x3a", X3 / "x3a", "R_perchannel", AUD, X3 / "x3a", [])
    if "x3b" in todo:
        run("4c_x3b", X3 / "x3b", "R_ch0", X3 / "x3b", X3 / "x3b", [])


if __name__ == "__main__":
    main()
