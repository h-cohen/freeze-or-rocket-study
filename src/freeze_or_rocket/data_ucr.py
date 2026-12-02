"""Track A: UCR archive loading and eligibility (plan section 4.1).

Loading code copied from decomp/src/decomp/data_ucr.py (commit 1bdb429); eligibility rules are the
audit plan's: audit set, large-fit subset, ladder subset.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "ucr"


def ucr_names() -> list[str]:
    from aeon.datasets.tsc_datasets import univariate

    names = sorted(univariate)
    assert len(names) == 128, len(names)
    return names


def _load_split(name: str, split: str):
    from aeon.datasets import load_classification

    RAW.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = load_classification(name, split=split, extract_path=str(RAW))
    return X, np.asarray(y)


def _describe(X):
    """Return (lengths list, equal_length flag, has_missing flag)."""
    if isinstance(X, np.ndarray) and X.ndim == 3:
        return [X.shape[2]] * X.shape[0], True, bool(np.isnan(X).any())
    lengths, missing = [], False
    for x in X:
        x = np.asarray(x)
        lengths.append(x.shape[-1])
        missing |= bool(np.isnan(x).any())
    return lengths, len(set(lengths)) == 1, missing


def describe_dataset(name: str, cfg: dict) -> dict:
    ta = cfg["track_a"]
    Xtr, ytr = _load_split(name, "train")
    Xte, yte = _load_split(name, "test")
    ltr, eq_tr, miss_tr = _describe(Xtr)
    lte, eq_te, miss_te = _describe(Xte)
    equal = eq_tr and eq_te and ltr[0] == lte[0]
    missing = miss_tr or miss_te
    classes, counts = np.unique(ytr, return_counts=True)
    T = ltr[0] if equal else int(min(ltr + lte))
    row = dict(name=name, T=T, T_max=int(max(ltr + lte)), n_train=len(ytr), n_test=len(yte),
               n_classes=len(classes), n_classes_test=len(np.unique(yte)),
               min_class_train=int(counts.min()), equal_length=equal, missing=missing)
    a = ta["audit_set"]
    fails = []
    if a["equal_length"] and not equal:
        fails.append("unequal_length")
    if a["no_missing"] and missing:
        fails.append("missing_values")
    if T < a["min_length"]:
        fails.append(f"T<{a['min_length']}")
    if counts.min() < a["min_class_train"]:
        fails.append(f"min_class_train<{a['min_class_train']}")
    row["audit_set"] = not fails
    row["audit_fail"] = ";".join(fails)
    lf_fail = list(fails) + ([f"n_train<{ta['large_fit']['min_train_size']}"]
                             if len(ytr) < ta["large_fit"]["min_train_size"] else [])
    row["large_fit"] = not lf_fail
    row["large_fit_fail"] = ";".join(lf_fail)
    ld_fail = list(lf_fail) + ([f"T<{ta['ladder']['min_length']}"] if T < ta["ladder"]["min_length"] else [])
    row["ladder"] = not ld_fail
    row["ladder_fail"] = ";".join(ld_fail)
    row["pilot"] = name in ta["pilots"]
    row["error"] = ""
    return row


def load_ucr(name: str):
    """Return Xtr, ytr, Xte, yte as float32 arrays (n, 1, T) and label arrays."""
    Xtr, ytr = _load_split(name, "train")
    Xte, yte = _load_split(name, "test")
    return (np.asarray(Xtr, dtype=np.float32), ytr, np.asarray(Xte, dtype=np.float32), yte)
