"""Classifier-fairness arm: every frozen encoder (and MiniRocket) under each model family's own classifier head.

Heads (fit on the raw block output, no standardisation, as in the authors' code):
  rf   Random Forest, 200 trees, n_jobs=1 per fit, random_state = draw  (Mantis protocol)
  svm  RBF SVM, MOMENT's fit_svm (momentfm/models/statistical_classifiers.py @38f7310): SVC(C=100000,
       gamma='scale') if train_size // n_classes < 5 or train_size < 50, else 5-fold grid search over
       C in {1e-4, ..., 1e4}; training sets above 10,000 rows are stratified-subsampled (random_state 0).
  ridge  (MiniRocket's own head) is the kernel-ridge probe of the main study; its numbers are read from
       the existing per-dataset files, not recomputed here.

Same 96 UCR development datasets, same support draws (freeze_or_rocket.units.draw_support) as the main study:
n = 5 labels per class (10 draws; RF random_state = draw) and the full training set (RF: 3 seeds, as in the
Mantis papers; SVM: one fit). Blocks: default outputs of all eight encoders, plus the authors' recommended
readouts for Mantis+ (layer 1) and MantisV2 (layer 2), CLS and token mean concatenated ("combined").
Embeddings: the cached raw blocks (data/emb/<dataset>__f0/<block>.npy, rows = train then test), read from
--emb (default: $FREEZE_OR_ROCKET_EMB or data/emb).

Output: results/native_heads/per_dataset_raw.csv (one row per dataset x block x head x budget x draw).
Usage: python scripts/paper/s2_native_heads.py [--jobs 36] [--datasets A B ...]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.units import budget_ok, draw_support, ucr_set, ucr_unit  # noqa: E402

BLOCKS = {"R": "MiniRocket", "mantis__pre": "Mantis-8M", "mantis_plus__pre": "Mantis+",
          "mantis_v2__pre": "MantisV2", "moment__pre": "MOMENT-1-large", "chronos__pre": "Chronos-T5-large",
          "chronos2__pre": "Chronos-2", "timesfm__pre": "TimesFM-2.5-200M", "toto__pre": "Toto-Open-Base-1.0",
          "mantis_plus__L1pre": "Mantis+ (L1 combined)", "mantis_v2__L2pre": "MantisV2 (L2 combined)"}
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4]
OUT = ROOT / "results/native_heads"


def fit_svm(X, y, max_samples=10000):
    """MOMENT fit_svm."""
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.svm import SVC

    k = len(np.unique(y))
    if len(y) // k < 5 or len(y) < 50:
        return SVC(C=100000, gamma="scale").fit(X, y)
    if len(y) > max_samples:
        X, _, y, _ = train_test_split(X, y, train_size=max_samples, random_state=0, stratify=y)
    gs = GridSearchCV(SVC(gamma="scale", max_iter=10_000_000), {"C": C_GRID}, cv=5, n_jobs=1)
    gs.fit(X, y)
    return gs.best_estimator_


def fit_rf(X, y, seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X, y)


def labels(ds):
    """Labels only (loaded once per dataset in the parent; workers never read the .ts files).
    $FREEZE_OR_ROCKET_UCR_RAW overrides the UCR .ts directory (default data/raw/ucr)."""
    if os.environ.get("FREEZE_OR_ROCKET_UCR_RAW"):
        import freeze_or_rocket.data_ucr as DU
        DU.RAW = Path(os.environ["FREEZE_OR_ROCKET_UCR_RAW"])
    u = ucr_unit(ds)
    return dict(yF=u.yF, yE=u.yE, classes=u.classes)


def run_one(ds, block, emb, lab):
    from types import SimpleNamespace
    u = SimpleNamespace(**lab)
    u.probeE, u.probeF = u.yE >= 0, u.yF >= 0
    Z = np.load(Path(emb) / f"{ds}__f0" / f"{block}.npy").astype(np.float64)
    nF = len(u.yF)
    assert len(Z) == nF + len(u.yE), (ds, block, Z.shape, nF, len(u.yE))
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    ZF, ZE = Z[:nF], Z[nF:][u.probeE]
    yE = u.yE[u.probeE]
    yP = u.yF[u.probeF]
    rows = []
    for n in (5, "all"):
        if n == "all" and block == "R":   # MiniRocket's own head is ridge; RF/SVM on 9,996 columns at full
            continue                      # labels (SVM grid: 45 libsvm fits) is too slow and not needed
        if not budget_ok(yP, u.classes, n):
            continue
        for d in ([0, 1, 2] if n == "all" else range(10)):
            s = draw_support(u.yF, u.classes, n, d)
            for head in (("rf",) if (n == "all" and d > 0) else ("rf", "svm")):
                t0 = time.time()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = fit_rf(ZF[s], u.yF[s], d) if head == "rf" else fit_svm(ZF[s], u.yF[s])
                acc = 100.0 * float((m.predict(ZE) == yE).mean())
                rows.append(dict(dataset=ds, block=block, encoder=BLOCKS[block], head=head, n=str(n), draw=d,
                                 acc=acc, n_support=len(s), n_eval=len(yE), sec=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=36)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--emb", default=os.environ.get("FREEZE_OR_ROCKET_EMB", str(ROOT / "data/emb")))
    a = ap.parse_args()
    from joblib import Parallel, delayed

    dss = a.datasets or ucr_set("audit_set")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("per_dataset_raw.csv" if not a.datasets else "per_dataset_raw_subset.csv")
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old.dataset, old.block))
    tasks = [(ds, b) for ds in dss for b in BLOCKS if (ds, b) not in done]
    # big blocks first so the tail of the run is short
    tasks.sort(key=lambda t: -os.path.getsize(Path(a.emb) / f"{t[0]}__f0" / f"{t[1]}.npy"))
    print(f"{len(tasks)} tasks, {len(done)} already done", flush=True)
    labs = {ds: labels(ds) for ds in sorted({t[0] for t in tasks})}
    header = not out.exists()
    for res in Parallel(n_jobs=a.jobs, return_as="generator_unordered", verbose=5)(
            delayed(run_one)(ds, b, a.emb, labs[ds]) for ds, b in tasks):
        pd.DataFrame(res).to_csv(out, mode="a", header=header, index=False)
        header = False


if __name__ == "__main__":
    main()
