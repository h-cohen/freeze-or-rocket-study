"""Same-head comparison, full training set: MiniRocket features under the encoders' heads (RF, SVM).

Completes s2_native_heads.py, which skips MiniRocket at the full budget. Heads are identical to s2:
  rf   RandomForestClassifier(n_estimators=200, random_state in {0, 1, 2})
  svm  MOMENT fit_svm (C=100000 if train_size // n_classes < 5 or train_size < 50, else 5-fold grid over
       C in {1e-4..1e4}, stratified subsample to 10,000 rows, random_state 0), with gamma='scale'.
The SVM grid is run on precomputed RBF kernels: squared distances are computed once, and each fold's kernel
uses gamma = 1 / (n_features * X_fold.var()), exactly as sklearn's gamma='scale' on that fold. Folds are
sklearn's default StratifiedKFold(5) (no shuffle), the best C is the first with the highest mean accuracy
(GridSearchCV's rule), and the refit uses the full support set. Results equal GridSearchCV(SVC(gamma='scale'))
up to floating-point rounding; tests/test_native_svm.py checks this on small data.
Output rows are appended to results/native_heads/per_dataset_raw.csv (same columns).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4]


def sqdist(A, B):
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def gamma_scale(X):
    return 1.0 / (X.shape[1] * X.var())


def fit_svm_precomputed(X, y, Xte, max_samples=10000):
    """Predictions of MOMENT's fit_svm on Xte (see module docstring)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.svm import SVC

    k = len(np.unique(y))
    if len(y) // k < 5 or len(y) < 50:
        g = gamma_scale(X)
        m = SVC(C=100000, kernel="precomputed").fit(np.exp(-g * sqdist(X, X)), y)
        return m.predict(np.exp(-g * sqdist(Xte, X)))
    if len(y) > max_samples:
        X, _, y, _ = train_test_split(X, y, train_size=max_samples, random_state=0, stratify=y)
    D = sqdist(X, X)
    scores = np.zeros(len(C_GRID))
    for tr, va in StratifiedKFold(5).split(X, y):
        g = gamma_scale(X[tr])
        Ktr, Kva = np.exp(-g * D[np.ix_(tr, tr)]), np.exp(-g * D[np.ix_(va, tr)])
        for i, C in enumerate(C_GRID):
            m = SVC(C=C, kernel="precomputed", max_iter=10_000_000).fit(Ktr, y[tr])
            scores[i] += (m.predict(Kva) == y[va]).mean() / 5
    C = C_GRID[int(np.argmax(scores))]
    g = gamma_scale(X)
    m = SVC(C=C, kernel="precomputed", max_iter=10_000_000).fit(np.exp(-g * D), y)
    return m.predict(np.exp(-g * sqdist(Xte, X)))


def run_one(ds, emb, lab):
    from sklearn.ensemble import RandomForestClassifier

    yF, yE = lab["yF"], lab["yE"]
    Z = np.nan_to_num(np.load(Path(emb) / f"{ds}__f0" / "R.npy").astype(np.float64))
    nF = len(yF)
    assert len(Z) == nF + len(yE)
    ok = yE >= 0
    ZF, ZE, yEv = Z[:nF], Z[nF:][ok], yE[ok]
    s = np.flatnonzero(np.isin(yF, lab["classes"]))
    rows = []
    for d in (0, 1, 2):
        t0 = time.time()
        p = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=d).fit(ZF[s], yF[s]).predict(ZE)
        rows.append(dict(dataset=ds, block="R", encoder="MiniRocket", head="rf", n="all", draw=d,
                         acc=100.0 * (p == yEv).mean(), n_support=len(s), n_eval=len(yEv), sec=time.time() - t0))
    t0 = time.time()
    p = fit_svm_precomputed(ZF[s], yF[s], ZE)
    rows.append(dict(dataset=ds, block="R", encoder="MiniRocket", head="svm", n="all", draw=0,
                     acc=100.0 * (p == yEv).mean(), n_support=len(s), n_eval=len(yEv), sec=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--emb", default=os.environ.get("FREEZE_OR_ROCKET_EMB", str(ROOT / "data/emb")))
    ap.add_argument("--out", default=str(ROOT / "results/native_heads/per_dataset_raw_R_full.csv"))
    a = ap.parse_args()
    from joblib import Parallel, delayed
    import freeze_or_rocket.data_ucr as DU
    from freeze_or_rocket.units import ucr_set, ucr_unit

    if os.environ.get("FREEZE_OR_ROCKET_UCR_RAW"):
        DU.RAW = Path(os.environ["FREEZE_OR_ROCKET_UCR_RAW"])
    dss = a.datasets or ucr_set("audit_set")
    out = Path(a.out)
    done = set(pd.read_csv(out).dataset) if out.exists() else set()
    dss = [d for d in dss if d not in done]
    labs = {}
    for ds in dss:
        u = ucr_unit(ds)
        labs[ds] = dict(yF=u.yF, yE=u.yE, classes=u.classes)
    dss.sort(key=lambda d: -len(labs[d]["yF"]))
    print(f"{len(dss)} datasets", flush=True)
    header = not out.exists()
    for res in Parallel(n_jobs=a.jobs, return_as="generator_unordered", verbose=5)(
            delayed(run_one)(ds, a.emb, labs[ds]) for ds in dss):
        pd.DataFrame(res).to_csv(out, mode="a", header=header, index=False)
        header = False


if __name__ == "__main__":
    main()
