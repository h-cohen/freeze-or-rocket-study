"""EXPLORATORY (NE/E2). Why does adding a class-uninformative random block hurt a kernel-ridge probe at n=5/class?
Numpy-only simulation. Mimics the repo probe: each block standardised and divided by sqrt(width) (unit-scale linear Gram),
fused kernel K = w K_R + (1-w) K_X, ridge alpha by closed-form LOO over logspace(-3,3,10) (alpha only, w fixed).
R block ("MiniRocket"): d_R=1000 features, class signal planted in 5% of features. X block: no class signal, width p,
two kinds: 'iid' (white noise) and 'lowrank' (8 nuisance factors carrying 80% of the variance + 20% white noise; embeddings
are low-rank-dominated). 10 classes, 5 train/class, 20 test/class, 200 replicates. Output results/new/twin/e2_sim.csv"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
C, NTR, NTE, DR, REP = 10, 5, 20, 1000, 200
ALPHAS = np.logspace(-3, 3, 10); WS = [1.0, 0.9, 0.75, 0.5, 0.25]; WIDTHS = [256, 1024]
SIG = 1.05  # signal sd in the 5% planted features (noise sd 1); R alone ~0.57 accurate

def prep(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    s = np.sqrt(Xtr.shape[1])
    return (Xtr - mu) / sd / s, (Xte - mu) / sd / s

def fit_acc(Ktr, Kte, y):
    n = len(y); H = np.eye(n) - 1 / n
    Y = np.eye(C)[y]; Yc = Y - Y.mean(0)
    Kc = H @ Ktr @ H
    Kt = Kte - Kte.mean(1, keepdims=True) - Ktr.mean(0, keepdims=True) + Ktr.mean()
    ev, U = np.linalg.eigh(Kc); ev = np.clip(ev, 0, None); UY = U.T @ Yc
    best = (1e18, None)
    for a in ALPHAS:
        d = 1 / (ev + a)
        Hd = (U * (ev * d)) @ U.T
        res = (Yc - Hd @ Yc) / (1 - np.diag(Hd))[:, None]
        l = (res ** 2).sum()
        if l < best[0]: best = (l, a)
    a = best[1]
    coef = U @ (UY / (ev + a)[:, None])
    pred = Kt @ coef
    return pred

def block_x(kind, p, y, rng):
    n = len(y)
    if kind == "iid": return rng.standard_normal((n, p))
    F = rng.standard_normal((n, 8)) @ rng.standard_normal((8, p)) / np.sqrt(8)
    return np.sqrt(0.8) * F + np.sqrt(0.2) * rng.standard_normal((n, p))

rows = []
rng = np.random.default_rng(0)
for rep in range(REP):
    sig_idx = rng.choice(DR, DR // 20, replace=False)
    M = np.zeros((C, DR)); M[:, sig_idx] = SIG * rng.standard_normal((C, len(sig_idx)))
    ytr = np.repeat(np.arange(C), NTR); yte = np.repeat(np.arange(C), NTE)
    y = np.concatenate([ytr, yte])
    XR = M[y] + rng.standard_normal((len(y), DR))
    Rtr, Rte = prep(XR[:len(ytr)], XR[len(ytr):])
    KRtr, KRte = Rtr @ Rtr.T, Rte @ Rtr.T
    for kind in ("iid", "lowrank"):
        for p in WIDTHS:
            XX = block_x(kind, p, y, rng)
            Xtr, Xte = prep(XX[:len(ytr)], XX[len(ytr):])
            KXtr, KXte = Xtr @ Xtr.T, Xte @ Xtr.T
            for w in WS:
                pr = fit_acc(w * KRtr + (1 - w) * KXtr, w * KRte + (1 - w) * KXte, ytr)
                rows.append(dict(rep=rep, kind=kind, width=p, w=w, acc=float((pr.argmax(1) == yte).mean())))
d = pd.DataFrame(rows)
a1 = d[d.w == 1.0].groupby(["kind", "width", "rep"]).acc.mean().rename("acc_R")  # w=1: X irrelevant
d = d.merge(a1.reset_index(), on=["kind", "width", "rep"])
d["delta_pts"] = (d.acc - d.acc_R) * 100
out = d.groupby(["kind", "width", "w"]).agg(acc=("acc", "mean"), acc_R=("acc_R", "mean"), delta_pts=("delta_pts", "mean"),
        se=("delta_pts", lambda x: x.std(ddof=1) / np.sqrt(len(x)))).reset_index()
out["n_rep"] = REP
out.to_csv(ROOT / "results/new/twin/e2_sim.csv", index=False)
print(out.round(3).to_string())
