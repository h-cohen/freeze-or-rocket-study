"""B1 (EXPLORATORY, DEVIATIONS X14): nonlinear probes that keep R at full strength. n = 5, draws 0-9.

All fitting uses only the support set (drawn from the unit's fit set); every block-level preprocessing is fitted
on the unit's cap rows (fit set), as Stage 1. R always enters as the full prepared MiniRocket block.

B1a "kernel": K = w K_R + (1 - w) K_X, K_R = linear Gram of prepared R, K_X = RBF Gram of the prepared block,
     exp(-d^2 / (2 s^2)), s = m x {0.5, 1, 2}, m = median pairwise Euclidean distance among (up to 1,000, rng 0)
     cap rows of the prepared block. (w, alpha, s) by closed-form LOO (probe_linear.loo_errors) on the B3 fine
     grid W_GRID_FINE x ALPHA_GRID x 3; ties: larger w, larger alpha, larger s. Arms R (linear, = Stage 1 R),
     alone (RBF only: alpha, s by LOO), fused.
B1b "stacked": features = LOO class scores (C columns) of the ridge probe on full R (alpha by LOO, Stage 1 rule;
     E rows get the fitted scores) + the block's first 64 PCs (probe_nonlinear.reduce_std, fitted on cap rows);
     TabPFN-3.5 (tabpfn 10.0.0, random_state 0) on the support set. Arms R (C score columns only) and fused.
     The alone arm (64 PCs alone) is Stage 1's nonlinear "alone" arm and is not rerun.
B1c "mlp": one-hidden-layer MLP on the block's 64 PCs (same reduce_std). Fixed in advance: 256 ReLU units,
     softmax cross-entropy, full-batch Adam lr 1e-2, 300 steps, decoupled weight decay 1e-2 (AdamW), torch seed 0
     init. Combined with the R ridge probe on class scores: s = w S_R + (1 - w) P_MLP, w on W_GRID_FINE chosen
     by LOO squared error to the one-hot labels (ridge LOO scores closed-form; MLP LOO by refitting with each
     support row held out, all LOO fits batched); ties: larger w. Arms R (ridge, = Stage 1 R), alone (MLP), fused.
Output: results/b1/<unit>/<block>.<probe>.csv (Stage 1 schema; probe column = kernel|stacked|mlp).
Usage: python scripts/b/b1_probes.py --units A --probes kernel,mlp [--blocks ...] [--shard i/k] [--gpu 7]
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")

import argparse
import os
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import probe_linear as PL  # noqa: E402

OUT = ROOT / "results" / "b1"
S_MULT = (0.5, 1.0, 2.0)
MLP = dict(hidden=256, lr=1e-2, steps=300, wd=1e-2, seed=0)


def default_blocks():
    from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, encoder_blocks
    return encoder_blocks(ENCODERS) + encoder_blocks(NEW_ENCODERS) + ["hydra", "planted__g0", "planted__g1"]


# ------------------------------------------------------------------------------------------ helpers
def onehot(y, classes):
    return (np.asarray(y)[:, None] == np.asarray(classes)[None, :]).astype(np.float64)


def ridge_scores(K_SS, K_ES, yS, classes):
    """Ridge probe (Stage 1 single-block rule): alpha by LOO, ties larger alpha. Returns LOO scores on S,
    fitted scores on E (both uncentred, i.e. in one-hot units), alpha."""
    Y = onehot(yS, classes); ym = Y.mean(0, keepdims=True); Yc = Y - ym
    Kc, KcE = PL.center_grams(K_SS, K_ES)
    eig = PL._eigh(Kc, None)
    al = list(PL.ALPHA_GRID)
    loo = PL.loo_errors(Kc, Yc, al, None, eig=eig)
    _, j = PL._select(loo[None, :], [1.0], al)
    a = al[j]
    lam, U = eig; lam = np.clip(lam, 0, None)
    g = lam / (lam + a)
    resid = Yc - U @ (g[:, None] * (U.T @ Yc))
    one_minus = np.maximum((U * U) @ (a / (lam + a)) - 1.0 / len(Y), 1e-15)
    loo_sc = Y - resid / one_minus[:, None]
    coef = U @ ((U.T @ Yc) / (lam + a)[:, None])
    return loo_sc, KcE @ coef + ym, a


def sqd(K, dA, dB):
    return np.maximum(dA[:, None] + dB[None, :] - 2 * K, 0.0)


def median_dist(Xp, cap):
    rows = np.flatnonzero(cap) if cap.dtype == bool else np.asarray(cap)
    rng = np.random.default_rng(0)
    if len(rows) > 1000:
        rows = np.sort(rng.choice(rows, 1000, replace=False))
    A = Xp[rows].astype(np.float64)
    G = A @ A.T; d = np.diag(G)
    D = np.sqrt(sqd(G, d, d))
    iu = np.triu_indices(len(rows), 1)
    return float(np.median(D[iu]))


def kernel_fit(R_SS, R_ES, D_SS, D_ES, yS, classes, s_list, two=True):
    """Return (pred, w, alpha, s, loo) minimising LOO over (s, w, alpha); ties larger w, alpha, s."""
    best = None
    for s in s_list:
        K_SS, K_ES = np.exp(-D_SS / (2 * s * s)), np.exp(-D_ES / (2 * s * s))
        if two:
            r = PL.fit_predict(R_SS, R_ES, yS, classes, K_SS, K_ES, w_grid=PL.W_GRID_FINE)
        else:
            r = PL.fit_predict(K_SS, K_ES, yS, classes)
        key = (-r.loo, r.w, r.alpha, s)
        if best is None or r.loo < best[0].loo - PL.TIE_RTOL * abs(best[0].loo) or (
                abs(r.loo - best[0].loo) <= PL.TIE_RTOL * abs(best[0].loo) and key[1:] > best[1][1:]):
            best = (r, key)
    r, key = best
    return r.pred, r.w, r.alpha, key[3], r.loo


def mlp_loo(XS, yS, XE, classes, device="cpu"):
    """Batched MLP over D draws (same support size n): XS (D, n, d), yS (D, n), XE (nE, d).
    Per draw, model 0 is fitted on all support rows and model j+1 without support row j; all D (n + 1) models
    are independent (separate parameters, summed losses, elementwise Adam), so batching does not change them.
    Returns LOO probabilities (D, n, C) and E probabilities (D, nE, C) from each draw's model 0."""
    import torch
    torch.set_num_threads(2)
    D, n, d = XS.shape; C = len(classes)
    M = n + 1
    dv = torch.device(device)
    yi = torch.as_tensor(np.searchsorted(classes, yS)).repeat_interleave(M, 0).to(dv)   # (D*M, n)
    X = torch.as_tensor(XS, dtype=torch.float32).repeat_interleave(M, 0).to(dv)        # (D*M, n, d)
    mask = torch.ones(M, n); mask[torch.arange(1, M), torch.arange(n)] = 0
    mask = mask.repeat(D, 1).to(dv)
    g = torch.Generator().manual_seed(MLP["seed"])
    h = MLP["hidden"]
    K = D * M
    W1 = (torch.randn(d, h, generator=g) / np.sqrt(d)).expand(K, d, h).clone().to(dv).requires_grad_()
    b1 = torch.zeros(K, 1, h, device=dv, requires_grad=True)
    W2 = (torch.randn(h, C, generator=g) / np.sqrt(h)).expand(K, h, C).clone().to(dv).requires_grad_()
    b2 = torch.zeros(K, 1, C, device=dv, requires_grad=True)
    opt = torch.optim.AdamW([W1, b1, W2, b2], lr=MLP["lr"], weight_decay=MLP["wd"])
    for _ in range(MLP["steps"]):
        opt.zero_grad()
        logits = torch.relu(X @ W1 + b1) @ W2 + b2               # (K, n, C)
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, C), yi.reshape(-1), reduction="none").view(K, n)
        loss = ((ce * mask).sum(1) / mask.sum(1)).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        P = torch.softmax(torch.relu(X @ W1 + b1) @ W2 + b2, -1).view(D, M, n, C)
        loo = P[:, torch.arange(1, M), torch.arange(n)].cpu().numpy().astype(np.float64)  # (D, n, C)
        i0 = torch.arange(D) * M
        PE = []
        for j in range(0, len(XE), 4096):
            XEt = torch.as_tensor(XE[j:j + 4096], dtype=torch.float32, device=dv)
            PE.append(torch.softmax(torch.relu(XEt[None] @ W1[i0] + b1[i0]) @ W2[i0] + b2[i0], -1).cpu().numpy())
        PE = np.concatenate(PE, 1).astype(np.float64)
    return loo, PE


def combine_w(SR_loo, P_loo, Y):
    best = None
    for w in PL.W_GRID_FINE:
        e = float(((w * SR_loo + (1 - w) * P_loo - Y) ** 2).sum())
        if best is None or e < best[1] - PL.TIE_RTOL * abs(best[1]) or (
                abs(e - best[1]) <= PL.TIE_RTOL * abs(best[1]) and w > best[0]):
            best = (w, e)
    return best


# ------------------------------------------------------------------------------------------ runner
def run_unit(key, probes, blocks, gpu):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block, raw_block
    from freeze_or_rocket.probe_nonlinear import reduce_std, tabpfn_fit_predict
    from freeze_or_rocket.units import get_unit
    A = import_module("02_audit")
    u = get_unit(*key)
    d = OUT / u.key
    todo = [(b, p) for b in ["R"] + blocks for p in probes if not (d / f"{b}.{p}.csv").exists()]
    if not todo:
        return
    d.mkdir(parents=True, exist_ok=True)
    Rp, Rmeta = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(5,), support_pool=True)
    del Rp
    classes = np.asarray(u.classes)
    nF = len(u.yF)
    Prow, Erow = up.P, up.Erows
    keepB = u.track == "B"
    # ridge on R, per draw (shared by stacked and mlp)
    rcache = {}
    for n, dr, s in up.settings:
        rcache[dr] = ridge_scores(*up.R.sub(s), up.yP[s], classes)

    def save(b, p, rows, preds, meta):
        df = A.frame(rows, u, b, meta)
        df["experiment"] = "B1 exploratory (X14)"
        if preds and keepB:
            np.savez_compressed(d / f"{b}.{p}.preds.npz", **preds)
        df.to_csv(d / f"{b}.{p}.tmp.csv", index=False)
        os.replace(d / f"{b}.{p}.tmp.csv", d / f"{b}.{p}.csv")

    def row(arm, p, n, dr, pred, s, w=np.nan, alpha=np.nan, loo=np.nan, extra=None, t0=None):
        acc, f1 = up.score(pred)
        r = dict(arm=arm, probe=p, n=str(n), draw=dr, w=w, alpha=alpha, loo=loo, acc=acc, macro_f1=f1,
                 n_support=len(s), n_eval=len(up.yE), sec=time.time() - t0)
        if extra:
            r.update(extra)
        return r

    R64 = None
    for b, p in todo:
        if (d / f"{b}.{p}.csv").exists():  # another process (block split) finished it
            continue
        try:
            t1 = time.time()
            rows, preds, meta = [], {}, dict(Rmeta) if b == "R" else {}
            if b == "R":
                for n, dr, s in up.settings:
                    t0 = time.time()
                    yS = up.yP[s]
                    if p in ("kernel", "mlp"):
                        pred = PL.fit_predict(*up.R.sub(s), yS, classes).pred
                    else:
                        loo_sc, E_sc, _ = rcache[dr]
                        pred = tabpfn_fit_predict(loo_sc, yS, E_sc, "cuda")
                    rows.append(row("R", p, n, dr, pred, s, t0=t0)); preds[f"{p}|R|{n}|{dr}"] = pred.astype(np.int32)
                save(b, p, rows, preds, meta); continue
            if p == "kernel":
                Xp, meta = prepared_block(u, b)
                G = GramSet(Xp, Prow, Erow, None)
                dP = np.einsum("ij,ij->i", Xp[Prow].astype(np.float64), Xp[Prow].astype(np.float64))
                dE = np.einsum("ij,ij->i", Xp[Erow].astype(np.float64), Xp[Erow].astype(np.float64))
                m = median_dist(Xp, u.cap)
                meta["median_dist"] = m
                del Xp
                DPP, DEP = sqd(G.K_PP, dP, dP), sqd(G.K_EP, dE, dP)
                sl = [m * c for c in S_MULT] if m > 0 else [1.0]
                for n, dr, s in up.settings:
                    yS = up.yP[s]
                    D_SS, D_ES = DPP[np.ix_(s, s)], DEP[:, s]
                    t0 = time.time()
                    pr, w, al, sg, lo = kernel_fit(None, None, D_SS, D_ES, yS, classes, sl, two=False)
                    rows.append(row("alone", p, n, dr, pr, s, w, al, lo, dict(bandwidth=sg / m if m else np.nan), t0))
                    preds[f"{p}|alone|{n}|{dr}"] = pr.astype(np.int32)
                    t0 = time.time()
                    R_SS, R_ES = up.R.sub(s)
                    pr, w, al, sg, lo = kernel_fit(R_SS, R_ES, D_SS, D_ES, yS, classes, sl)
                    rows.append(row("fused", p, n, dr, pr, s, w, al, lo, dict(bandwidth=sg / m if m else np.nan), t0))
                    preds[f"{p}|fused|{n}|{dr}"] = pr.astype(np.int32)
            else:
                Z, meta = raw_block(u, b)
                X64 = reduce_std(Z, u.cap, 64)
                del Z
                for n, dr, s in (up.settings if p == "stacked" else []):
                    yS = up.yP[s]
                    sF = Prow[s]
                    loo_sc, E_sc, a_r = rcache[dr]
                    t0 = time.time()
                    if p == "stacked":
                        pr = tabpfn_fit_predict(np.hstack([loo_sc, X64[sF]]), yS,
                                                np.hstack([E_sc, X64[Erow]]), "cuda")
                        rows.append(row("fused", p, n, dr, pr, s, t0=t0))
                        preds[f"{p}|fused|{n}|{dr}"] = pr.astype(np.int32)
                if p == "mlp":
                    st = up.settings
                    t0 = time.time()
                    XS = np.stack([X64[Prow[s]] for _, _, s in st]); YS = np.stack([up.yP[s] for _, _, s in st])
                    Pl, PE = mlp_loo(XS, YS, X64[Erow], classes, "cuda" if gpu is not None else "cpu")
                    sec = (time.time() - t0) / len(st)
                    for i, (n, dr, s) in enumerate(st):
                        yS = up.yP[s]
                        loo_sc, E_sc, a_r = rcache[dr]
                        pa = classes[PE[i].argmax(1)]
                        rows.append(row("alone", p, n, dr, pa, s, t0=time.time() - sec))
                        preds[f"{p}|alone|{n}|{dr}"] = pa.astype(np.int32)
                        w, e = combine_w(loo_sc, Pl[i], onehot(yS, classes))
                        pf = classes[(w * E_sc + (1 - w) * PE[i]).argmax(1)]
                        rows.append(row("fused", p, n, dr, pf, s, w, a_r, e, t0=time.time() - sec))
                        preds[f"{p}|fused|{n}|{dr}"] = pf.astype(np.int32)
            save(b, p, rows, preds, meta)
            print(u.key, b, p, f"{time.time() - t1:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            (ROOT / "results" / "logs" / "b").mkdir(parents=True, exist_ok=True)
            with open(ROOT / "results" / "logs" / "b" / "b1_failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{u.key}\t{b}\t{p}\t{e!r}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default="A")
    ap.add_argument("--probes", default="kernel,mlp")
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    if a.gpu is not None:
        from freeze_or_rocket.common import gpu_visible
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    keys = import_module("02_embed").unit_keys(a.units)
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        try:
            run_unit(key, a.probes.split(","), a.blocks or default_blocks(), a.gpu)
        except Exception as e:
            traceback.print_exc()
            with open(ROOT / "results" / "logs" / "b" / "b1_failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{key}\t*\t*\t{e!r}\n")


if __name__ == "__main__":
    main()
