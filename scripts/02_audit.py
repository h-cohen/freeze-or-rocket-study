"""T8: controls and audit run over units, blocks and budgets (resumable, logs failures).

Per unit and block, writes results/audit/<unit_key>/<block>.csv with columns
dataset, fold, track, block, family, variant, arm, probe, n, draw, w, alpha, loo, acc, macro_f1,
n_support, n_eval, sec, config_hash, git_commit. Track B also writes per-window predictions
results/audit/<unit_key>/<block>.preds.npz (keys "<probe>|<arm>|<n>|<draw>").
Probes:
  linear      section 6.4, learned w, n in {1, 5, 10, 20, all}, draws 0-9 ("all": draw 0)
  linear_w05  fixed w = 0.5 (sensitivity SE2; also the G1 fusion-loss check), n = 5, draws 0-9
  nonlinear   section 6.5 (TabPFN-3.5), n in {5, 10, 20}, draws 0-2
  resid       section 6.8: probe on the low-rank ROCKET residual of an encoder block (alone arm),
              large-fit subset and Track B only; CV R^2 -> results/embedding_r2.csv rows
Usage: python scripts/02_audit.py --units pilot --gpu 5 [--blocks ...] [--skip-nonlinear]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")  # 40 BLAS threads make eigh ~100x slower here

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT, config_hash, git_commit, gpu_visible  # noqa: E402

OUT = ROOT / "results" / "audit"
LOG = ROOT / "results" / "logs"


def block_list(u, fams=None, new_encoders=False):
    from freeze_or_rocket.pipeline import NEW_ENCODERS, REFERENCE, encoder_blocks, planted_blocks, ts2vec_blocks
    from freeze_or_rocket.units import is_large_fit

    if new_encoders:   # PREREG-ADDENDUM-2 A1: only the new encoder blocks (opt-in)
        blocks = encoder_blocks(NEW_ENCODERS)
        return [b for b in blocks if b.split("__")[0] in fams] if fams else blocks
    blocks = encoder_blocks() + list(REFERENCE) + planted_blocks()
    if is_large_fit(u.dataset):
        blocks += ts2vec_blocks()
    if fams:
        blocks = [b for b in blocks if b.split("__")[0] in fams]
    return blocks


def log_fail(key, block, e):
    LOG.mkdir(parents=True, exist_ok=True)
    with open(LOG / "audit_failures.log", "a") as f:
        f.write(f"{time.strftime('%F %T')}\t{key}\t{block}\t{e!r}\n")


def frame(rows, u, block, meta):
    df = pd.DataFrame(rows)
    fam, _, var = block.partition("__")
    df.insert(0, "variant", var or "-")
    df.insert(0, "family", fam)
    df.insert(0, "block", block)
    df.insert(0, "track", u.track)
    df.insert(0, "fold", u.fold)
    df.insert(0, "dataset", u.dataset)
    df["width"] = meta.get("width")
    df["config_hash"], df["git_commit"] = config_hash(), git_commit()
    return df


SUFFIX = ""   # "" for the default budgets; "~<b1-b2-..>" when --budgets restricts them (A15)


def out_csv(u, block):
    return OUT / u.key / f"{block}{SUFFIX}.csv"


def save(u, block, df, preds):
    d = OUT / u.key
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{block}{SUFFIX}.tmp.csv"
    df.to_csv(tmp, index=False)
    if preds:
        np.savez_compressed(d / f"{block}{SUFFIX}.preds.npz", **preds)
    os.replace(tmp, out_csv(u, block))


def nonlinear_rows(u, up, R256, X64, args):
    """TabPFN probe: arms R (once per unit, stored under block R), alone, fused."""
    from freeze_or_rocket import probe_nonlinear as PN
    from freeze_or_rocket.units import draw_support

    rows, preds = [], {}
    yP, yE = up.yP, up.yE
    nF = len(u.yF)
    Erows = up.Erows
    for n in (5, 10, 20):
        if n in up.skipped_budgets or n not in args.budgets:
            continue
        for d in (0, 1, 2):
            sF = draw_support(u.yF, u.classes, n, d)
            arms = [("R", R256)] if X64 is None else [("alone", X64), ("fused", np.hstack([R256, X64]))]
            for arm, M in arms:
                t0 = time.time()
                pred, extra = PN.fit_predict(M[sF], u.yF[sF], M[Erows], backend="tabpfn", device="cuda")
                acc, f1 = up.score(pred)
                rows.append(dict(arm=arm, probe="nonlinear", n=str(n), draw=d, w=np.nan, alpha=np.nan,
                                 loo=np.nan, acc=acc, macro_f1=f1, n_support=len(sF), n_eval=len(yE),
                                 sec=time.time() - t0))
                if u.track == "B":
                    preds[f"nonlinear|{arm}|{n}|{d}"] = np.asarray(pred).astype(np.int32)
    return rows, preds


def run_unit(key, args):
    from freeze_or_rocket.pipeline import ENCODERS, GramSet, UnitProbe, prepared_block, raw_block
    from freeze_or_rocket.prepare import pca_reduce
    from freeze_or_rocket.probe_nonlinear import reduce_std
    from freeze_or_rocket.residual import fit_residual, prepare_R
    from freeze_or_rocket.units import get_unit, is_large_fit

    u = get_unit(*key)
    dev = None if args.cpu_solver else "cuda"   # X9: --cpu-solver, same math on CPU (GPU OOM when shared)
    t_unit = time.time()
    Rp, Rmeta = prepared_block(u, "R")
    from freeze_or_rocket.pipeline import BUDGETS
    bud = tuple(b for b in BUDGETS if b in args.budgets)
    up = UnitProbe(u, Rp, device=dev, budgets=bud, support_pool=args.support_pool)
    nF = len(u.yF)
    keepB = u.track == "B"
    timing = {}
    # R alone
    if not out_csv(u, "R").exists():
        t0 = time.time()
        rows, preds = up.run(None, keep_pred=keepB)
        preds = {f"linear|{k}": v for k, v in preds.items()}
        if not args.skip_nonlinear:
            R256 = reduce_std(raw_block(u, "R")[0], u.cap, 256)
            nr, npred = nonlinear_rows(u, up, R256, None, args)
            rows += nr; preds.update(npred)
        save(u, "R", frame(rows, u, "R", Rmeta), preds)
        timing["R"] = time.time() - t0
    R256 = None
    Rraw = None
    Rprep = None
    for block in block_list(u, args.families, args.new_encoders):
        if out_csv(u, block).exists():
            continue
        try:
            t0 = time.time()
            Xp, meta = prepared_block(u, block)
            G = GramSet(Xp, up.P, up.Erows, dev)
            rows, preds = up.run(G, keep_pred=keepB)
            preds = {f"linear|{k}": v for k, v in preds.items()}
            up5 = [s for s in up.settings if s[0] == 5]
            if up5:
                saved = up.settings
                up.settings = up5
                r2, p2 = up.run(G, arms=("fused",), fixed_w=0.5, tag="linear_w05", keep_pred=keepB)
                up.settings = saved
                rows += r2
                preds.update({f"linear_w05|{k}": v for k, v in p2.items()})
            del G
            if not args.skip_nonlinear:
                if R256 is None:
                    Rraw = raw_block(u, "R")[0]
                    R256 = reduce_std(Rraw, u.cap, 256)
                X64 = reduce_std(raw_block(u, block)[0], u.cap, 64)
                nr, npred = nonlinear_rows(u, up, R256, X64, args)
                rows += nr; preds.update(npred)
            fam = block.split("__")[0]
            if (fam in ENCODERS or fam == "ts2vec") and is_large_fit(u.dataset):
                if Rraw is None:
                    Rraw = raw_block(u, "R")[0]
                gcap = u.gF[u.cap] if u.track == "B" else None
                if Rprep is None:
                    Rprep = prepare_R(Rraw, u.cap, gcap)
                Z = raw_block(u, block)[0]
                Zperp, info = fit_residual(Rraw, Z, u.cap, gcap, prep=Rprep)
                from freeze_or_rocket.prepare import BlockPrep
                Zp = BlockPrep.fit(Zperp[u.cap]).transform(Zperp)
                Gr = GramSet(Zp, up.P, up.Erows, dev)
                r3, p3 = up.run(Gr, arms=("alone",), tag="resid", keep_pred=keepB)
                rows += r3
                preds.update({f"resid|{k}": v for k, v in p3.items()})
                r2row = dict(dataset=u.dataset, fold=u.fold, track=u.track, block=block, **{
                    k: v for k, v in info.items() if k != "r2_grid"}, config_hash=config_hash())
                p = ROOT / "results" / "embedding_r2" / f"{u.key}__{block}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(r2row))
            save(u, block, frame(rows, u, block, meta), preds)
            timing[block] = time.time() - t0
            print(u.key, block, f"{timing[block]:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            log_fail(u.key, block, e)
    tp = ROOT / "results" / "timing" / f"{u.key}.json"
    tp.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(tp.read_text()) if tp.exists() else {}
    old.update(timing)
    old["_unit_total_last_run"] = time.time() - t_unit
    tp.write_text(json.dumps(old, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="pilot")
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--skip-nonlinear", action="store_true")
    ap.add_argument("--new-encoders", action="store_true",
                    help="PREREG-ADDENDUM-2 A1: run only the new encoder blocks (chronos2, timesfm, toto)")
    ap.add_argument("--shard", default="0/1", help="i/k: run every k-th unit starting at i")
    ap.add_argument("--budgets", nargs="*", default=None,
                    help="restrict label budgets (e.g. 1 5 10 20); output files get a suffix (A15)")
    ap.add_argument("--cpu-solver", action="store_true", help="DEVIATIONS X9: Grams and solver on CPU")
    ap.add_argument("--support-pool", action="store_true",
                    help="DEVIATIONS X9: Grams only over support rows (needs --budgets without 'all')")
    a = ap.parse_args()
    global SUFFIX
    if a.budgets:
        a.budgets = [b if b == "all" else int(b) for b in a.budgets]
        SUFFIX = "~" + "-".join(map(str, a.budgets))
    else:
        a.budgets = [1, 5, 10, 20, "all"]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    keys = import_module("02_embed").unit_keys(a.units)
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key, a)
        except Exception as e:
            traceback.print_exc()
            log_fail(f"{key[0]}__f{key[1]}", "*", e)


if __name__ == "__main__":
    main()
