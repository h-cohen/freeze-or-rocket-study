"""The precomputed-kernel SVM grid (s2c) gives the same predictions as GridSearchCV(SVC(gamma='scale'))."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s2c", ROOT / "scripts/paper/s2c_minirocket_full_heads.py")
s2c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s2c)


def _reference(X, y, Xte):
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC

    gs = GridSearchCV(SVC(gamma="scale", max_iter=10_000_000), {"C": s2c.C_GRID}, cv=5).fit(X, y)
    return gs.best_estimator_.predict(Xte)


def test_grid_branch_matches_gridsearchcv():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 30)
    X = rng.normal(size=(90, 40)) + y[:, None] * 0.4
    Xte = rng.normal(size=(60, 40)) + np.repeat(np.arange(3), 20)[:, None] * 0.4
    assert (s2c.fit_svm_precomputed(X, y, Xte) == _reference(X, y, Xte)).mean() == 1.0


def test_small_branch_matches_svc():
    from sklearn.svm import SVC

    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(2), 10)
    X = rng.normal(size=(20, 30)) + y[:, None]
    Xte = rng.normal(size=(40, 30))
    ref = SVC(C=100000, gamma="scale").fit(X, y).predict(Xte)
    assert (s2c.fit_svm_precomputed(X, y, Xte) == ref).all()
