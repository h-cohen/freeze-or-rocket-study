"""Exploratory additions after G2 (DEVIATIONS X1; user instruction 2026-11-16). Not preregistered.
Every number produced here is EXPLORATORY; nothing enters the Holm family.

  E1  G_cond at n = 5 with MR-Hydra as the baseline in place of MiniRocket:
      acc(MRH + E_pre) - acc(MRH + E_twin), 5 encoders x 5 twins, same linear probe (learned w).
      Track A + Track B UCI HAR, MHEALTH, HARTH (WISDM skipped for memory).
  E2  B(E_pre) - B(Hydra) and B(E_pre) - B(QUANT) at n = 5 (MiniRocket baseline, Stage 1 files).
  E3  Support-set signals vs test-set B(E_pre) at n = 5: learned w and the leave-one-out gain of
      R + E_pre over R alone (support rows only); rule "add iff LOO gain > 0" vs always / never.

Usage:
  python scripts/05_exploratory.py e1 --units A --gpu 5 [--shard i/k]   # GPU, resumable
  python scripts/05_exploratory.py e3 --units A [--shard i/k]           # CPU, resumable
  python scripts/05_exploratory.py summarize                            # tables -> results/exploratory
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT, config_hash, git_commit, gpu_visible  # noqa: E402

OUT = ROOT / "results" / "exploratory"
LOG = ROOT / "results" / "logs" / "exploratory_failures.log"
TRACKB_E = ("uci_har", "mhealth", "harth")   # WISDM skipped (memory), user instruction
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]


def unit_keys(spec):
    from freeze_or_rocket.units import trackb_unit_keys
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    if spec == "B":
        return trackb_unit_keys(TRACKB_E)
    if spec == "all":
        return import_module("02_embed").unit_keys("A") + trackb_unit_keys(TRACKB_E)
    return import_module("02_embed").unit_keys(spec)


def log_fail(what, key, block, e):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%F %T')}\t{what}\t{key}\t{block}\t{e!r}\n")


# ------------------------------------------------------------------ E1 (GPU)
def e1_unit(key, args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, encoder_blocks, prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    d = OUT / "e1" / u.key
    d.mkdir(parents=True, exist_ok=True)
    blocks = encoder_blocks()
    if all((d / f"{b}.csv").exists() for b in ["MRH"] + blocks):
        return
    Bp, _ = prepared_block(u, "mr_hydra")
    up = UnitProbe(u, Bp, device="cuda", budgets=(5,))
    del Bp
    keepB = u.track == "B"

    def save(name, rows, preds):
        df = pd.DataFrame(rows)
        for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("block", name)][::-1]:
            df.insert(0, c, v)
        df["baseline"] = "mr_hydra"
        df["config_hash"], df["git_commit"] = config_hash(), git_commit()
        if preds:
            np.savez_compressed(d / f"{name}.preds.npz", **preds)
        df.to_csv(d / f"{name}.tmp.csv", index=False)
        os.replace(d / f"{name}.tmp.csv", d / f"{name}.csv")

    import os
    if not (d / "MRH.csv").exists():
        rows, preds = up.run(None, keep_pred=keepB)
        save("MRH", rows, {f"linear|{k}": v for k, v in preds.items()})
    for b in blocks:
        if (d / f"{b}.csv").exists():
            continue
        try:
            t0 = time.time()
            Xp, _ = prepared_block(u, b)
            G = GramSet(Xp, up.P, up.Erows, "cuda")
            rows, preds = up.run(G, arms=("fused",), keep_pred=keepB)
            save(b, rows, {f"linear|{k}": v for k, v in preds.items()})
            print(u.key, b, f"{time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            log_fail("e1", u.key, b, e)


# ------------------------------------------------------------------ E3 (CPU, support rows only)
def loo_accuracy(K_SS, y_S, classes, alpha):
    """Closed-form leave-one-out class accuracy on the support set at a fixed alpha.
    Uses the same smoother as probe_linear.loo_errors: LOO fitted = Y - resid / (1 - S_ii)."""
    from freeze_or_rocket import probe_linear as PL
    Y = PL._onehot(y_S, classes)
    Yc = Y - Y.mean(0, keepdims=True)
    Kc, _ = PL.center_grams(K_SS, K_SS)
    n = Kc.shape[0]
    lam, U = np.linalg.eigh(0.5 * (Kc + Kc.T))
    lam = np.clip(lam, 0.0, None)
    g = lam / (lam + alpha)
    resid = Yc - U @ (g[:, None] * (U.T @ Yc))
    one_minus = np.maximum((U * U) @ (alpha / (lam + alpha)) - 1.0 / n, 1e-15)
    fitted = Y - resid / one_minus[:, None]
    sq = float(((resid / one_minus[:, None]) ** 2).sum())
    return float((fitted.argmax(1) == Y.argmax(1)).mean()), sq


def e3_unit(key, args):
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit(*key)
    p = OUT / "e3" / f"{u.key}.csv"
    if p.exists():
        return
    base = ROOT / "results" / "audit" / u.key
    st = pd.read_csv(base / "R.csv")
    st = st[(st.probe == "linear") & (st.n.astype(str) == "5")].set_index("draw")
    if not len(st):
        return
    Rp, _ = prepared_block(u, "R")
    # support rows as in the audit (same draw_support), without building full Grams
    from freeze_or_rocket.units import draw_support
    rows = []
    RS = {}
    for dr in range(10):
        sF = draw_support(u.yF, u.classes, 5, dr)
        Rs = Rp[sF]
        RS[dr] = (sF, PL.gram(Rs, Rs))
        a = float(st.loc[dr, "alpha"])
        acc, sq = loo_accuracy(RS[dr][1], u.yF[sF], u.classes, a)
        rows.append(dict(block="R", draw=dr, w=1.0, alpha=a, loo_acc=acc, loo_sq=sq,
                         loo_sq_stored=float(st.loc[dr, "loo"])))
    del Rp
    for fam in ENC:
        b = f"{fam}__pre"
        fb = pd.read_csv(base / f"{b}.csv")
        fb = fb[(fb.probe == "linear") & (fb.arm == "fused") & (fb.n.astype(str) == "5")].set_index("draw")
        Xp, _ = prepared_block(u, b)
        for dr in range(10):
            sF, KR = RS[dr]
            Xs = Xp[sF]
            KX = PL.gram(Xs, Xs)
            w, a = float(fb.loc[dr, "w"]), float(fb.loc[dr, "alpha"])
            # fused kernel exactly as fit_predict: w Kc(R) + (1 - w) Kc(X); centring is linear
            K = w * KR + (1 - w) * KX
            acc, sq = loo_accuracy(K, u.yF[sF], u.classes, a)
            rows.append(dict(block=b, draw=dr, w=w, alpha=a, loo_acc=acc, loo_sq=sq,
                             loo_sq_stored=float(fb.loc[dr, "loo"])))
    df = pd.DataFrame(rows)
    df.insert(0, "track", u.track); df.insert(0, "fold", u.fold); df.insert(0, "dataset", u.dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def run(fn, what, args):
    if what == "e1":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(args.gpu)
    keys = unit_keys(args.units)
    i, k = map(int, args.shard.split("/"))
    for key in keys[i::k]:
        try:
            fn(key, args)
        except Exception as e:
            traceback.print_exc()
            log_fail(what, f"{key[0]}__f{key[1]}", "*", e)


import os  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["e1", "e3", "summarize"])
    ap.add_argument("--units", default="A")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.what == "e1":
        run(e1_unit, "e1", a)
    elif a.what == "e3":
        run(e3_unit, "e3", a)
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        from importlib import import_module
        import_module("06_exploratory_summary").main()


if __name__ == "__main__":
    main()
