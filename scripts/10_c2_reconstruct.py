"""X2 part C2 (EXPLORATORY): how much of each encoder block is a linear function of MiniRocket?

Units: large-fit subset of Track A and all Track B units. For each block X in {E_pre, 5 twins}
(prepared as in Stage 1), no labels:
  ridge map from prepared R to X (PCA of R, p in {16, 64, 256}; alpha in residual.ALPHA_GRID),
  cross-fitted in 5 folds over ALL rows of the unit (F and E; random folds in Track A, by subject in
  Track B), so every row's X_hat is out-of-fold. (p, alpha) = argmax pooled held-out R^2 (rule of
  residual.py). X_res = X - X_hat. Fit-row curve: map fitted on m random training rows per fold,
  m in {250, 1000, 4000, all} (levels >= available rows skipped except "all").
Scored with the section 6.4 linear probe at n = 5, draws 0-9 (support rows only; same supports as
Stage 1): X_hat alone, X_res alone, R + X_res (learned w); calibration: Gaussian random projection
of prepared R to the width of X (seed 0), alone.
Output: results/x2/c2/<unit>.csv (one row per block, m, quantity, draw).

Usage: python scripts/10_c2_reconstruct.py --units large --gpu 5 [--shard i/k]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import argparse
import os
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket.common import ROOT, config_hash, gpu_visible  # noqa: E402

OUT = ROOT / "results" / "x2" / "c2"
LOG = ROOT / "results" / "logs" / "c2_failures.log"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
P_GRID = (16, 64, 256)
M_LEVELS = (250, 1000, 4000, "all")


def unit_keys(spec):
    from freeze_or_rocket.units import is_large_fit, trackb_unit_keys
    A = [k for k in import_module("02_embed").unit_keys("A") if is_large_fit(k[0])]
    B = trackb_unit_keys()
    return {"large": A + B, "A": A, "B": B}[spec]


class Maps:
    """R-side objects per fit-row level: per fold PCA scores of train and test rows."""

    def __init__(self, Rp, folds, m, seed=0):
        self.fits = []
        rng = np.random.default_rng(seed)
        for f in range(folds.max() + 1):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            if m != "all":
                tr = np.sort(rng.choice(tr, m, replace=False))
            k = min(max(P_GRID), len(tr) - 1, Rp.shape[1])
            pca = PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(Rp[tr])
            self.fits.append((tr, te, pca.transform(Rp[tr]), pca.transform(Rp[te])))

    def predict(self, X):
        from freeze_or_rocket.residual import ALPHA_GRID, _ridge_paths
        sse = np.zeros((len(P_GRID), len(ALPHA_GRID)))
        sst = 0.0
        for tr, te, Str, Ste in self.fits:
            sst += ((X[te] - X[tr].mean(0)) ** 2).sum()
            for i, p in enumerate(P_GRID):
                pp = min(p, Str.shape[1])
                for j, (W, am, ym) in enumerate(_ridge_paths(Str[:, :pp], X[tr], ALPHA_GRID)):
                    sse[i, j] += ((X[te] - ((Ste[:, :pp] - am) @ W + ym)) ** 2).sum()
        r2 = 1 - sse / sst
        i, j = np.unravel_index(np.argmax(r2), r2.shape)
        Xhat = np.empty_like(X)
        for tr, te, Str, Ste in self.fits:     # second pass at the chosen (p, alpha) only (memory)
            pp = min(P_GRID[i], Str.shape[1])
            W, am, ym = _ridge_paths(Str[:, :pp], X[tr], [ALPHA_GRID[j]])[0]
            Xhat[te] = (Ste[:, :pp] - am) @ W + ym
        return Xhat, dict(r2=float(r2[i, j]), p=int(P_GRID[i]), alpha=float(ALPHA_GRID[j]))


def run_unit(key):
    import torch
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.metrics import accuracy, macro_f1
    from freeze_or_rocket.pipeline import prepared_block
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.residual import cv_folds
    from freeze_or_rocket.units import budget_ok, draw_support, get_unit

    u = get_unit(*key)
    out = OUT / f"{u.key}.csv"
    if out.exists():
        return
    t0 = time.time()
    nF = len(u.yF)
    P = np.flatnonzero(u.probeF)
    Erows = nF + np.flatnonzero(u.probeE)
    yE = u.yE[u.probeE]
    yP = u.yF[P]
    if not budget_ok(yP, u.classes, 5):
        return
    supports = [draw_support(u.yF, u.classes, 5, d) for d in range(10)]   # indices into F (= rows)
    score = (lambda p: 100 * accuracy(yE, p)) if u.track == "A" else (lambda p: 100 * macro_f1(yE, p, u.classes))
    dev = "cuda"

    def gram(X, rows_a, rows_b):
        return PL.gram(X[rows_a], X[rows_b], dev)

    def probe(X1, X2=None):
        res = []
        for d, s in enumerate(supports):
            K1 = (gram(X1, s, s), gram(X1, Erows, s))
            if X2 is None:
                r = PL.fit_predict(K1[0], K1[1], u.yF[s], u.classes, device=dev)
            else:
                K2 = (gram(X2, s, s), gram(X2, Erows, s))
                r = PL.fit_predict(K1[0], K1[1], u.yF[s], u.classes, K2[0], K2[1], device=dev)
            res.append((d, score(r.pred), r.w))
        return res

    Rp, _ = prepared_block(u, "R")
    Rp = Rp.astype(np.float32)
    groups = np.concatenate([u.gF, u.gE]) if u.track == "B" else None
    folds = cv_folds(len(Rp), groups, 5, 0)
    n_rows = len(Rp)
    rows = []

    def add(block, m, q, res, **kw):
        for d, sc, w in res:
            rows.append(dict(block=block, m=str(m), quantity=q, draw=d, score=sc, w=w, **kw))

    for fam in ENC:
        Xs = {v: prepared_block(u, f"{fam}__{v}")[0].astype(np.float64) for v in ["pre"] + TWINS}
        width = Xs["pre"].shape[1]
        # (iv) calibration: Gaussian random projection of R to the width of X, scored alone
        G = np.random.default_rng(0).standard_normal((Rp.shape[1], width)) / np.sqrt(width)
        RPj = BlockPrep.fit((Rp @ G)[u.cap]).transform(Rp @ G)
        add(f"{fam}__randproj", "-", "alone", probe(RPj))
        del RPj
        for m in M_LEVELS:
            avail = int(np.min([np.sum(folds != f) for f in range(5)]))
            if m != "all" and m >= avail:
                continue
            maps = Maps(Rp, folds, m)
            for v, X in Xs.items():
                b = f"{fam}__{v}"
                Xhat, info = maps.predict(X)
                Xres = X - Xhat
                Hp = BlockPrep.fit(Xhat[u.cap]).transform(Xhat)
                Zp = BlockPrep.fit(Xres[u.cap]).transform(Xres)
                add(b, m, "X_hat alone", probe(Hp), r2=info["r2"], p=info["p"], alpha=info["alpha"])
                add(b, m, "X_res alone", probe(Zp), r2=info["r2"])
                add(b, m, "R + X_res", probe(Rp, Zp), r2=info["r2"])
            del maps
        torch.cuda.empty_cache()
        print(u.key, fam, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("n_rows", n_rows)][::-1]:
        df.insert(0, c, v)
    df["config_hash"] = config_hash()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{u.key}.tmp.csv", index=False)
    os.replace(OUT / f"{u.key}.tmp.csv", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="large")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    keys = unit_keys(a.units)
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{key}\t{e!r}\n")


if __name__ == "__main__":
    main()
