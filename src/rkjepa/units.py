"""Units (plan section 6.1): one (dataset, fold) with fit set F and evaluation set E.

Track A: official train (F) / test (E) split. Track B: windows of fit subjects (F) and held-out
subjects (E), from decomp's parsers and the fold rules of section 4.2 (splits asserted identical
to decomp's).

Fields
------
XF, XE   float32 (n, C, T), raw (not normalised)
yF, yE   int64 labels; -1 = no usable label (impure window, class unseen in F, or class not
         in the fold's probe classes)
gF, gE   subject ids (Track B) or None
cap      sorted int indices into F used for every unsupervised fit (section 6.1 caps)
classes  probe classes (label values)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .common import ROOT, load_config

TRACK_B = ("uci_har", "mhealth", "harth", "wisdm", "pamap2",
           # PREREG-ADDENDUM-2 A2 (new datasets) and A2b (the same windows split by window: "<ds>_win")
           "capture24", "hhar", "capture24_win", "hhar_win", "pamap2_win",
           # PREREG-ADDENDUM-2 A3 (subject-split data that is not motion; DEVIATIONS X9)
           "ptbxl", "sleep_edf")
# A3 datasets (DEVIATIONS X9, disk): frozen encoder blocks are not copied per fold (read as row slices of
# "<ds>__all"), and the widest fitted blocks are computed per fold in memory instead of cached.
LAZY_DATASETS = ("ptbxl", "sleep_edf")


def fold_rows(ds: str, fold: int) -> np.ndarray:
    """Rows of the dataset-level cache (data_har order) that form unit (ds, fold): F rows, then E rows."""
    from . import data_har

    sp = json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text())["folds"][fold]
    if "fit_idx" in sp:   # explicit split (A2b window split, A3 PTB-XL with the fit cap)
        return np.concatenate([np.asarray(sp["fit_idx"]), np.asarray(sp["eval_idx"])])
    subj = data_har.load(base_dataset(ds), ROOT)["subject"]
    iF, iE = np.isin(subj, sp["fit_subjects"]), np.isin(subj, sp["eval_subjects"])
    return np.concatenate([np.flatnonzero(iF), np.flatnonzero(iE)])


def base_dataset(name: str) -> str:
    """Dataset whose window cache a Track B unit uses ("<ds>_win" -> "<ds>")."""
    return name[:-4] if name.endswith("_win") else name


@dataclass
class Unit:
    dataset: str
    fold: int
    track: str
    XF: np.ndarray
    yF: np.ndarray
    XE: np.ndarray
    yE: np.ndarray
    gF: np.ndarray | None
    gE: np.ndarray | None
    cap: np.ndarray
    classes: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.dataset}__f{self.fold}"

    @property
    def probeF(self) -> np.ndarray:
        return self.yF >= 0

    @property
    def probeE(self) -> np.ndarray:
        return self.yE >= 0


def draw_cap(n: int, cap: int, seed: int = 0) -> np.ndarray:
    """At most ``cap`` indices of range(n), drawn once with default_rng(seed), sorted."""
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


@lru_cache(maxsize=1)
def _eligible() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False)
    for c in ("audit_set", "large_fit", "ladder", "pilot"):
        df[c] = df[c].astype(str).eq("True")
    return df


def ucr_set(which: str = "audit_set") -> list[str]:
    df = _eligible()
    return sorted(df.loc[df[which], "name"].tolist())


def is_large_fit(dataset: str) -> bool:
    if dataset in TRACK_B:
        return True
    if dataset in monster_set():  # A4 (DEVIATIONS X10): as Track U, no TS2Vec block, no residual probe
        return False
    if dataset in uea_set():  # Track U: no large-fit subset, no TS2Vec block (PREREG-ADDENDUM)
        return False
    df = _eligible()
    return bool(df.loc[df.name == dataset, "large_fit"].iloc[0])


def ucr_unit(name: str, cfg: dict | None = None) -> Unit:
    from .data_ucr import load_ucr

    cfg = cfg or load_config()
    Xtr, ytr, Xte, yte = load_ucr(name)
    cls = np.unique(ytr)
    m = {c: i for i, c in enumerate(cls)}
    yF = np.array([m[v] for v in ytr], np.int64)
    yE = np.array([m.get(v, -1) for v in yte], np.int64)
    cap = draw_cap(len(yF), cfg["units"]["fit_cap_a"], cfg["units"]["fit_cap_seed"])
    return Unit(name, 0, "A", Xtr, yF, Xte, yE, None, None, cap, np.arange(len(cls)))


def har_units(name: str, cfg: dict | None = None):
    """Yield one Unit per fold of a Track B dataset. Labels outside the fold's probe classes -> -1."""
    from . import data_har

    cfg = cfg or load_config()
    d = data_har.load(base_dataset(name), ROOT)
    sp = json.loads((ROOT / "data" / "splits" / f"{name}.json").read_text())
    X, subj, lab, pure = d["X"], d["subject"], d["label"], d["pure"]
    for fi, fold in enumerate(sp["folds"]):
        if "fit_idx" in fold:   # A2b window split: explicit window indices
            iF, iE = np.array(fold["fit_idx"]), np.array(fold["eval_idx"])
            assert not set(iF.tolist()) & set(iE.tolist())
            classes = np.array(fold["probe_classes"], np.int64)
            ok = pure & np.isin(lab, classes)
            yF = np.where(ok[iF], lab[iF], -1).astype(np.int64)
            yE = np.where(ok[iE], lab[iE], -1).astype(np.int64)
            cap = draw_cap(len(iF), cfg["units"]["fit_cap_b"], cfg["units"]["fit_cap_seed"])
            yield Unit(name, fi, "B", X[iF], yF, X[iE], yE, subj[iF], subj[iE], cap, classes)
            continue
        fit_s, ev_s = np.array(fold["fit_subjects"]), np.array(fold["eval_subjects"])
        assert not set(fit_s.tolist()) & set(ev_s.tolist())
        iF, iE = np.isin(subj, fit_s), np.isin(subj, ev_s)
        classes = np.array(fold["probe_classes"], np.int64)
        ok = pure & np.isin(lab, classes)
        yF = np.where(ok[iF], lab[iF], -1).astype(np.int64)
        yE = np.where(ok[iE], lab[iE], -1).astype(np.int64)
        cap = draw_cap(int(iF.sum()), cfg["units"]["fit_cap_b"], cfg["units"]["fit_cap_seed"])
        yield Unit(name, fi, "B", X[iF], yF, X[iE], yE, subj[iF], subj[iE], cap, classes)


def uea_set() -> list[str]:
    """Part D (X2): UEA datasets admitted by the size rule of PREREG-ADDENDUM.md (data/uea/admitted.txt)."""
    p = ROOT / "data" / "uea" / "admitted.txt"
    return p.read_text().split() if p.exists() else []


@lru_cache(maxsize=1)
def uea_unit(name: str, cfg: dict | None = None) -> Unit:
    """Track "U" (UEA replication, part D): official train (F) / test (E), several channels handled as in
    Track B (each channel encoded separately; PCA rule of section 5.3 above 4,096 columns)."""
    cfg = cfg or load_config()
    d = ROOT / "data" / "uea" / name
    Xtr, Xte = np.load(d / "X_train.npy"), np.load(d / "X_test.npy")
    ytr, yte = np.load(d / "y_train.npy", allow_pickle=True), np.load(d / "y_test.npy", allow_pickle=True)
    cls = np.unique(ytr)
    m = {c: i for i, c in enumerate(cls)}
    yF = np.array([m[v] for v in ytr], np.int64)
    yE = np.array([m.get(v, -1) for v in yte], np.int64)
    cap = draw_cap(len(yF), cfg["units"]["fit_cap_a"], cfg["units"]["fit_cap_seed"])
    return Unit(name, 0, "U", Xtr.astype(np.float32), yF, Xte.astype(np.float32), yE, None, None, cap,
                np.arange(len(cls)))


def monster_set() -> list[str]:
    """PREREG-ADDENDUM-2 A4: the 22 included MONSTER datasets (data_monster.DATASETS)."""
    from .data_monster import DATASETS
    return list(DATASETS)


@lru_cache(maxsize=2)
def monster_unit(name: str, cfg: dict | None = None) -> Unit:
    """Track "M" (A4, DEVIATIONS X10): fold 0 of the official split, F <= 5,000, E <= 10,000 (data_monster).
    Labels mapped to 0..K-1 over the F labels; classes dropped by the minimum-count rule and E labels
    absent from F -> -1. Channels handled as Track U."""
    cfg = cfg or load_config()
    d = ROOT / "data" / "monster" / name
    info = json.loads((d / "info.json").read_text())
    XF, XE = np.load(d / "X_fit.npy"), np.load(d / "X_eval.npy")
    yFr, yEr = np.load(d / "y_fit.npy"), np.load(d / "y_eval.npy")
    cls = np.array(info["fit_labels"])
    m = {c: i for i, c in enumerate(cls.tolist())}
    keep = np.array([m[c] for c in info["probe_labels"]], np.int64)
    yF = np.array([m[v] for v in yFr.tolist()], np.int64)
    yE = np.array([m.get(v, -1) for v in yEr.tolist()], np.int64)
    yF[~np.isin(yF, keep)] = -1
    yE[~np.isin(yE, keep)] = -1
    cap = draw_cap(len(yF), cfg["units"]["fit_cap_a"], cfg["units"]["fit_cap_seed"])
    return Unit(name, 0, "M", XF.astype(np.float32), yF, XE.astype(np.float32), yE, None, None, cap, keep)


def get_unit(dataset: str, fold: int = 0, cfg: dict | None = None) -> Unit:
    if dataset in monster_set():
        return monster_unit(dataset, cfg)
    if dataset in uea_set():
        return uea_unit(dataset, cfg)
    if dataset in TRACK_B:
        for u in har_units(dataset, cfg):
            if u.fold == fold:
                return u
        raise KeyError(fold)
    return ucr_unit(dataset, cfg)


def trackb_unit_keys(datasets=("uci_har", "mhealth", "harth", "wisdm")) -> list[tuple[str, int]]:
    out = []
    for name in datasets:
        p = ROOT / "data" / "splits" / f"{name}.json"
        if p.exists():
            out += [(name, i) for i in range(len(json.loads(p.read_text())["folds"]))]
    return out


def all_unit_keys(track: str) -> list[tuple[str, int]]:
    if track == "A":
        return [(n, 0) for n in ucr_set("audit_set")]
    return trackb_unit_keys()


# ---------------------------------------------------------------- label budgets and draws
def budget_ok(y_pool: np.ndarray, classes: np.ndarray, n) -> bool:
    """A setting is run only if every class has at least n labelled fit series (section 6.3)."""
    if n == "all":
        return True
    return all(int((y_pool == c).sum()) >= n for c in classes)


def draw_support(yF: np.ndarray, classes: np.ndarray, n, draw: int) -> np.ndarray:
    """Support indices into F: n per class, drawn with default_rng(draw), classes in sorted order.

    Identical for every arm and block (depends only on labels, n and draw). n='all': every
    labelled F row (deterministic; draw ignored).
    """
    if n == "all":
        return np.flatnonzero(np.isin(yF, classes))
    rng = np.random.default_rng(draw)
    idx = [rng.choice(np.flatnonzero(yF == c), n, replace=False) for c in np.sort(classes)]
    return np.sort(np.concatenate(idx))
