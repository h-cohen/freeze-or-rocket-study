"""Per-unit audit pipeline (plan sections 6.1-6.6): prepared blocks, Gram matrices, label draws, arms.

Block naming: "<family>__<variant>", e.g. "R", "hydra", "mantis__pre", "mantis__twin7",
"ts2vec__s0", "ts2vec__twin42", "planted__g4". Raw block outputs are cached by scripts/02_embed.py;
planted blocks are computed here (cheap, deterministic).
"""
from __future__ import annotations

import time

import numpy as np

from . import probe_linear as PL
from .blocks import cache
from .blocks.planted import planted
from .blocks.reference import impute_nan
from .metrics import accuracy, macro_f1
from .prepare import BlockPrep, n_pcs, pca_reduce
from .units import Unit, budget_ok, draw_support

ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")  # chronos: A13
# PREREG-ADDENDUM-2 A1: new encoders, opt-in only (02_audit.py --new-encoders); not in ENCODERS, so the
# default block lists and the residual probe of existing runs are unchanged.
NEW_ENCODERS = ("chronos2", "timesfm", "toto")
TWIN_SEEDS = (0, 7, 42, 123, 2026)
TS2VEC_SEEDS = (0, 1, 2)
REFERENCE = ("hydra", "catch22", "quant", "mr_hydra")
PLANTED_GAMMA = (0, 0.5, 1, 2, 4, 8)   # AMENDMENT 1 + A11 (0.5, 1 added on pilot data)
BUDGETS = (1, 5, 10, 20, "all")
DRAWS = tuple(range(10))


def encoder_blocks(families=ENCODERS):
    return [f"{f}__{v}" for f in families for v in ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]]


def ts2vec_blocks():
    return [f"ts2vec__s{s}" for s in TS2VEC_SEEDS] + [f"ts2vec__twin{s}" for s in TWIN_SEEDS]


def planted_blocks():
    return [f"planted__g{g}" for g in PLANTED_GAMMA]


def all_rows(u: Unit) -> int:
    return len(u.yF) + len(u.yE)


def class_index(u: Unit, y: np.ndarray) -> np.ndarray:
    m = {c: i for i, c in enumerate(u.classes)}
    return np.array([m.get(v, -1) for v in y], np.int64)


ON_THE_FLY = ("quant", "multirocket", "R512")   # A3 datasets (DEVIATIONS X9): computed, not cached


def resample512(Xz: np.ndarray) -> np.ndarray:
    """The encoders' input rule (A1): linear interpolation to 512 samples (align_corners=False), per channel."""
    import torch
    import torch.nn.functional as F

    if Xz.shape[-1] == 512:
        return Xz
    out = np.empty(Xz.shape[:2] + (512,), np.float32)
    for i in range(0, len(Xz), 4096):
        out[i:i + 4096] = F.interpolate(torch.as_tensor(Xz[i:i + 4096], dtype=torch.float32), size=512,
                                        mode="linear", align_corners=False).numpy()
    return out


def _load(u: Unit, name: str) -> np.ndarray:
    """Cached raw block; on A3 datasets the blocks in ON_THE_FLY are computed from the unit's cached
    z-normalised series with the same functions and settings as scripts/02_embed.py (fit on u.cap)."""
    from .units import LAZY_DATASETS

    if cache.exists(u.key, name) or u.dataset not in LAZY_DATASETS or name not in ON_THE_FLY:
        return cache.load(u.key, name)
    from .blocks import reference
    from .blocks.minirocket import minirocket

    Xz = np.load(cache.EMB / u.key / "series.npy")
    if name == "R512":
        return minirocket(resample512(Xz), u.cap)
    return {"quant": reference.quant, "multirocket": reference.multirocket}[name](Xz, u.cap)


def raw_block(u: Unit, name: str) -> tuple[np.ndarray, dict]:
    """Raw block matrix for all rows (F then E) and metadata."""
    meta = {}
    if name.startswith("planted__"):
        g = float(name.split("__g")[1])
        y_all = class_index(u, np.concatenate([u.yF, u.yE]))
        return planted(y_all, len(u.classes), g), meta
    if name == "mr_hydra":
        Z = np.concatenate([_load(u, "multirocket"), _load(u, "hydra")], 1)
    else:
        Z = _load(u, name)
    Z, nbad = impute_nan(Z, u.cap)
    meta["n_nonfinite_imputed"] = nbad
    fam = name.split("__")[0]
    if u.track in ("B", "U", "M") and fam in ENCODERS + NEW_ENCODERS + ("moment_small",) and Z.shape[1] > 4096:
        Z = pca_reduce(Z, u.cap, 1024)
        meta["pca"] = Z.shape[1]
    return Z, meta


def prepared_block(u: Unit, name: str, pca: int | None = None):
    """Prepared (standardised on F cap rows, constant columns dropped, / sqrt(width)) block."""
    Z, meta = raw_block(u, name)
    if pca is not None:
        Z = pca_reduce(Z, u.cap, pca)
        meta["se3_pca"] = Z.shape[1]
    bp = BlockPrep.fit(Z[u.cap])
    meta["width"] = bp.width
    return bp.transform(Z), meta


class GramSet:
    """Grams of one prepared block between probe-eligible F rows (pool P) and P / probe E rows."""

    def __init__(self, Xp: np.ndarray, P: np.ndarray, Erows: np.ndarray, device=None):
        Xpool = Xp[P]
        self.K_PP = PL.gram(Xpool, Xpool, device)
        self.K_EP = PL.gram(Xp[Erows], Xpool, device)

    def sub(self, s):
        return self.K_PP[np.ix_(s, s)], self.K_EP[:, s]


class UnitProbe:
    """Holds R's Grams and the support draws for one unit; runs arms for other blocks."""

    def __init__(self, u: Unit, R_prepared: np.ndarray, device=None, budgets=BUDGETS, draws=DRAWS,
                 support_pool=False):
        self.u, self.device = u, device
        nF = len(u.yF)
        self.P = np.flatnonzero(u.probeF)                  # F rows with a probe label
        if support_pool:   # DEVIATIONS X9: Grams only over rows of some support draw (identical predictions;
            assert "all" not in budgets                   # only for runs without the "all" budget)
            self.P = np.unique(np.concatenate([draw_support(u.yF, u.classes, n, d) for n in budgets
                                               if budget_ok(self.yP_all(u), u.classes, n) for d in draws]))
        self.Erows = nF + np.flatnonzero(u.probeE)         # rows of the all-rows matrix
        self.yP, self.yE = u.yF[self.P], u.yE[u.probeE]
        self.R = GramSet(R_prepared, self.P, self.Erows, device)
        self.settings = []
        for n in budgets:
            if not budget_ok(self.yP, u.classes, n):
                continue
            for d in ([0] if n == "all" else draws):
                s_F = draw_support(u.yF, u.classes, n, d)          # indices into F
                s = np.searchsorted(self.P, s_F)                    # positions in pool
                assert np.array_equal(self.P[s], s_F)
                self.settings.append((n, d, s))
        self.skipped_budgets = [n for n in budgets if not budget_ok(self.yP, u.classes, n)]

    @staticmethod
    def yP_all(u):
        return u.yF[u.probeF]

    def score(self, pred):
        return accuracy(self.yE, pred), macro_f1(self.yE, pred, self.u.classes)

    def run(self, block_gram: GramSet | None, arms=("alone", "fused"), fixed_w=None, tag="linear",
            keep_pred=False, w_grid=None):
        """Rows for each (arm, n, draw). block_gram None -> R alone.

        w_grid: None -> the preregistered grid (PL.W_GRID); EXPLORATORY X6 passes PL.W_GRID_FINE."""
        wg = PL.W_GRID if w_grid is None else tuple(w_grid)
        rows, preds = [], {}
        for n, d, s in self.settings:
            yS = self.yP[s]
            R_SS, R_ES = self.R.sub(s)
            n1 = n == 1
            todo = [("R", None)] if block_gram is None else [(a, block_gram) for a in arms]
            for arm, G in todo:
                t0 = time.time()
                if arm == "R":
                    r = PL.fit_predict(R_SS, R_ES, yS, self.u.classes, n1=n1, device=self.device)
                elif arm == "alone":
                    X_SS, X_ES = G.sub(s)
                    r = PL.fit_predict(X_SS, X_ES, yS, self.u.classes, n1=n1, device=self.device)
                else:
                    X_SS, X_ES = G.sub(s)
                    r = PL.fit_predict(R_SS, R_ES, yS, self.u.classes, X_SS, X_ES, n1=n1,
                                       fixed_w=fixed_w, w_grid=wg, device=self.device)
                acc, f1 = self.score(r.pred)
                rows.append(dict(arm=arm, probe=tag, n=str(n), draw=d, w=r.w, alpha=r.alpha, loo=r.loo,
                                 acc=acc, macro_f1=f1, n_support=len(s), n_eval=len(self.yE),
                                 sec=time.time() - t0))
                if keep_pred:
                    preds[f"{arm}|{n}|{d}"] = r.pred.astype(np.int32)
        return rows, preds
