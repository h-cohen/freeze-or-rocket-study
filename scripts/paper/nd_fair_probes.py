"""ND (EXPLORATORY, see reports/new/XD_deviation.md): fair multi-probe comparison of the five encoders.

For each of the 96 UCR audit-set datasets, 10 support draws, n = 5 labels/class, the five encoders at the
P2 chosen readout (pre and twin 0), and each probe P:
  acc_P(R), acc_P(R + E)          -> B_P = acc_P(R + E) - acc_P(R)
Probes (same support sets, same test rows for every arm and probe):
  lin_frozen   linear kernel ridge, block weight = P3 frozen weight, ridge by closed-form LOO (repo probe)
  lin_grid     linear kernel ridge, weight learned over PL.W_GRID by LOO (repo probe, learned-w)
  rbf_grid     RBF kernel ridge per block (sigma = median pairwise distance of F-cap rows), fused
               K = w K_R + (1-w) K_E, w over PL.W_GRID and ridge by closed-form LOO (same code as linear)
  tabpfn_k{64,256}, mlp_k256, knn_k256, logreg_k256
               matched dimensionality reduction: features are the prepared blocks (standardised on F cap,
               / sqrt(width)); fused features = [sqrt(w) R, sqrt(1-w) E] (w = P3 frozen weight of the
               encoder; w = 1 for R alone), PCA fitted on the F cap rows (unlabelled), first k scores.
               R alone and R+E go through exactly the same PCA/standardisation pipeline.
Twin 0 uses the same weight as its pre variant (deviation, see XD_deviation.md).

Embeddings: committed chosen-readout blocks are reused from data/emb (moment L11, mantis_plus L1); the
missing ones (mantis L1, mantis_v2 L1, chronos L23) are embedded with scripts/paper/phase2_h.py's workers
into a scratch dir (the committed data/emb is never written). Held-out sets H, H2, W are refused.

Usage
  CUDA_VISIBLE_DEVICES=<idx> .venv/bin/python scripts/paper/nd_fair_probes.py --run [--shard i/k] [--draws 10]
  ... --dataset Beef --measure       one dataset, prints per-stage cost
  ... --aggregate                    tables + reports/new/nd.md
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import phase0_common as C  # noqa: E402

C.set_thread_env(C.threads_from_argv())

import argparse  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import phase2_h as H  # noqa: E402  (frozen names, embed workers; nothing is scored here)

OUT = ROOT / "results" / "new" / "fair_probes"
UNITS = OUT / "units"
SCRATCH = Path(os.environ.get("ND_SCRATCH", "/tmp/nd_fair_emb"))
ENC = list(C.ENCODERS)
VARIANTS = ("pre", "twin0")
W_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
PCA_PROBES = (("tabpfn", 64), ("tabpfn", 256), ("mlp", 256), ("knn", 256), ("logreg", 256))
KERNEL_PROBES = ("lin_frozen", "lin_grid", "rbf_grid")
SEED = 20261202


def guard(names):
    bad = sorted(set(names) & H.heldout_names())
    if bad:
        raise SystemExit(f"refusing held-out dataset(s) {bad}")


# ---------------------------------------------------------------------------------------- blocks
def chosen_block_path(fam, var, ds):
    """Committed chosen-readout block if present, else the scratch embedding."""
    layer, _ = H.READOUT[fam]
    return layer, ROOT / "data" / "emb" / f"{ds}__f0" / f"{fam}__{layer}{var}.npy"


def load_chosen(u, fam, var, args):
    """Raw chosen-readout (mean pooled) block, rows F then E. Returns (Z, source)."""
    layer, p = chosen_block_path(fam, var, u.dataset)
    n = len(u.yF) + len(u.yE)
    if fam in ("moment",) and p.exists():                 # masked mean at block 11 (B5 cache == P2 cell)
        Z = np.load(p)
        src = "data/emb"
    elif fam == "mantis_plus" and p.exists():             # [CLS, mean] combined; second half = mean
        Z = np.load(p)
        assert Z.shape[1] % 2 == 0 and u.XF.shape[1] == 1
        Z = Z[:, Z.shape[1] // 2:]
        src = "data/emb"
    else:
        q = SCRATCH / f"{u.dataset}__f0" / f"{fam}__{layer}{var}.npy"
        if not q.exists():
            H.set_emb_dir(SCRATCH)
            d = SCRATCH / f"{u.dataset}__f0"
            d.mkdir(parents=True, exist_ok=True)
            s = d / "series.npy"
            if not s.exists():
                os.symlink(ROOT / "data" / "emb" / f"{u.dataset}__f0" / "series.npy", s)
            H.embed_family(u, fam, var, argparse.Namespace(batch=0, confirm_heldout=False), args.gpu_uuid)
        Z = np.load(q)
        src = "scratch"
    assert Z.shape[0] == n, (fam, var, Z.shape, n)
    return np.asarray(Z, np.float32), src


def impute(Z, cap):
    from freeze_or_rocket.blocks.reference import impute_nan
    return impute_nan(Z, cap)[0]


# ---------------------------------------------------------------------------------------- kernels
class BlockGram:
    """Linear Grams (float64) of one prepared block on the support pool P and test rows E, plus squared
    norms and the RBF bandwidth (median pairwise distance of up to 1000 F-cap rows)."""

    def __init__(self, Xp, P, Erows, cap, device="cuda"):
        import torch
        from freeze_or_rocket import probe_linear as PL
        XP, XE = Xp[P], Xp[Erows]
        self.K_PP = PL.gram(XP, XP, device)
        self.K_EP = PL.gram(XE, XP, device)
        self.nP = (XP.astype(np.float64) ** 2).sum(1)
        self.nE = (XE.astype(np.float64) ** 2).sum(1)
        rows = cap if len(cap) <= 1000 else np.random.default_rng(0).choice(cap, 1000, replace=False)
        t = torch.as_tensor(Xp[rows], device=device, dtype=torch.float64)
        d = torch.cdist(t, t)
        iu = torch.triu_indices(len(rows), len(rows), 1)
        self.sigma = float(d[iu[0], iu[1]].median().cpu())
        if not self.sigma > 0:
            self.sigma = 1.0

    def lin(self, s):
        return self.K_PP[np.ix_(s, s)], self.K_EP[:, s]

    def rbf(self, s):
        g = 2.0 * self.sigma ** 2
        Kss = np.exp(-np.maximum(self.nP[s][:, None] + self.nP[s][None, :] - 2 * self.K_PP[np.ix_(s, s)], 0) / g)
        Kes = np.exp(-np.maximum(self.nE[:, None] + self.nP[s][None, :] - 2 * self.K_EP[:, s], 0) / g)
        return Kss, Kes


# ---------------------------------------------------------------------------------------- PCA probes
def pca_scores(F, cap, kmax=256, device="cuda"):
    """First kmax PCA scores of F (all rows) fitted on F[cap] (unlabelled); float32."""
    import torch
    X = torch.as_tensor(F, device=device, dtype=torch.float32)
    mu = X[cap].mean(0, keepdim=True)
    X = X - mu
    q = min(kmax + 16, len(cap) - 1, X.shape[1])
    torch.manual_seed(0)
    _, _, V = torch.pca_lowrank(X[cap], q=q, center=False, niter=4)
    S = (X @ V[:, :min(kmax, q)]).cpu().numpy()
    return S


def stdcols(S, cap):
    m, s = S[cap].mean(0), S[cap].std(0)
    keep = s >= 1e-8
    return ((S - m) / np.where(keep, s, 1.0))[:, keep].astype(np.float32)


def mlp_predict(XS, yS, XE, ncls, seed, device="cuda"):
    """Fixed small MLP (k -> 256 ReLU -> classes), Adam 1e-3, wd 1e-3, 200 full-batch steps, no early stop."""
    import torch
    torch.manual_seed(seed)
    xs = torch.as_tensor(XS, device=device)
    xe = torch.as_tensor(XE, device=device)
    y = torch.as_tensor(yS, device=device)
    net = torch.nn.Sequential(torch.nn.Linear(xs.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, ncls)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(200):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(xs), y).backward()
        opt.step()
    with torch.no_grad():
        return net(xe).argmax(1).cpu().numpy()


def pca_probe(name, XS, yS, XE, ncls, seed):
    if name == "tabpfn":
        from freeze_or_rocket import probe_nonlinear as PN
        return PN.tabpfn_fit_predict(XS, yS, XE, "cuda")
    if name == "mlp":
        return mlp_predict(XS, yS, XE, ncls, seed)
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=1).fit(XS, yS).predict(XE)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, max_iter=2000).fit(XS, yS).predict(XE)
    raise ValueError(name)


# ---------------------------------------------------------------------------------------- one dataset
def run_dataset(ds, args):
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.units import draw_support, get_unit
    guard([ds])
    T = {}
    t0 = time.time()
    u = get_unit(ds, 0)
    fw = C.frozen_weights(H.P3_CSV)
    out = UNITS / f"{ds}.csv"
    nF = len(u.yF)
    P_all = np.flatnonzero(u.probeF)
    Erows = nF + np.flatnonzero(u.probeE)
    yE = u.yE[u.probeE]
    draws = list(range(args.draws))
    sup = [draw_support(u.yF, u.classes, 5, d) for d in draws]          # indices into F (= rows)
    Pool = np.unique(np.concatenate(sup))
    spos = [np.searchsorted(Pool, s) for s in sup]
    yP = u.yF[Pool]
    ncls = len(u.classes)
    ci = {c: i for i, c in enumerate(u.classes)}
    yS_idx = [np.array([ci[v] for v in u.yF[s]]) for s in sup]            # 0..K-1 for torch/sklearn
    classes = u.classes
    rows = []

    def add(probe, k, enc, var, d, w, pred, **kw):
        rows.append(dict(dataset=ds, probe=probe, k=k, encoder=enc, variant=var, draw=d, w=w,
                         acc=accuracy(yE, pred), n_eval=len(yE), **kw))

    from freeze_or_rocket.prepare import BlockPrep
    R = impute(np.load(ROOT / "data" / "emb" / f"{ds}__f0" / "R.npy"), u.cap)
    bpR = BlockPrep.fit_guarded(R[u.cap])[0]
    Rp = bpR.transform(R)
    del R
    T["load"] = time.time() - t0
    t0 = time.time()
    # embed every missing block BEFORE the parent touches the GPU (worker would OOM on a 10 GB card)
    RAWZ = {(e, v): load_chosen(u, e, v, args) for e in ENC for v in VARIANTS}
    T["embed_all"] = time.time() - t0
    t0 = time.time()
    GR = BlockGram(Rp, Pool, Erows, u.cap)
    T["gramR"] = time.time() - t0

    # blocks to process: R alone first (as pseudo-encoder "R"), then each (encoder, variant)
    jobs = [("R", "R")] + [(e, v) for e in ENC for v in VARIANTS]
    PCA_R = {}
    for enc, var in jobs:
        t0 = time.time()
        if enc == "R":
            w, Ep, GE, src = 1.0, None, None, "data/emb"
            F = Rp
        else:
            Z, src = RAWZ.pop((enc, var))
            Z = impute(Z, u.cap)
            bpE, _ = BlockPrep.fit_guarded(Z[u.cap])
            Ep = bpE.transform(Z)
            del Z
            w = fw[(enc, "pre")]
            F = np.hstack([np.sqrt(w) * Rp, np.sqrt(1 - w) * Ep]).astype(np.float32)
            GE = BlockGram(Ep, Pool, Erows, u.cap)
        T[f"embed_{enc}_{var}"] = time.time() - t0
        # ---- kernel probes
        t0 = time.time()
        for d in draws:
            s, yS = spos[d], yP[spos[d]]
            R_SS, R_ES = GR.lin(s)
            if enc == "R":
                r = PL.fit_predict(R_SS, R_ES, yS, classes, device="cuda")
                add("lin_frozen", 0, enc, var, d, 1.0, r.pred)
                add("lin_grid", 0, enc, var, d, 1.0, r.pred)
                Rr_SS, Rr_ES = GR.rbf(s)
                r = PL.fit_predict(Rr_SS, Rr_ES, yS, classes, device="cuda")
                add("rbf_grid", 0, enc, var, d, 1.0, r.pred)
                continue
            E_SS, E_ES = GE.lin(s)
            r = PL.fit_predict(R_SS, R_ES, yS, classes, E_SS, E_ES, fixed_w=w, device="cuda")
            add("lin_frozen", 0, enc, var, d, r.w, r.pred)
            r = PL.fit_predict(R_SS, R_ES, yS, classes, E_SS, E_ES, w_grid=W_GRID, device="cuda")
            add("lin_grid", 0, enc, var, d, r.w, r.pred)
            Rr_SS, Rr_ES = GR.rbf(s)
            Er_SS, Er_ES = GE.rbf(s)
            r = PL.fit_predict(Rr_SS, Rr_ES, yS, classes, Er_SS, Er_ES, w_grid=W_GRID, device="cuda")
            add("rbf_grid", 0, enc, var, d, r.w, r.pred)
        T[f"kernel_{enc}_{var}"] = time.time() - t0
        if GE is not None:
            del GE
        # ---- matched-DR probes
        t0 = time.time()
        if enc == "R":
            S = pca_scores(F, u.cap)
        else:
            S = pca_scores(F, u.cap)
        for kind, k in PCA_PROBES:
            Sk = stdcols(S[:, :k], u.cap) if kind != "knn" else S[:, :k]
            XS_all, XE_all = Sk[Pool], Sk[Erows]
            for d in draws:
                s = spos[d]
                pred = pca_probe(kind, XS_all[s], yS_idx[d], XE_all, ncls, SEED + d)
                add(f"{kind}_k{k}", k, enc, var, d, w, classes[np.asarray(pred, int)])
        T[f"pca_{enc}_{var}"] = time.time() - t0
        if enc == "R":
            pass
        del F
        df = pd.DataFrame(rows)
        UNITS.mkdir(parents=True, exist_ok=True)
        df.to_csv(out.with_suffix(".tmp"), index=False)
        os.replace(out.with_suffix(".tmp"), out)
    return T, u


# R-alone rows are stored once with encoder "R"; twin0 duplicates are not generated.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dataset")
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", default="8")
    args = ap.parse_args()
    if args.aggregate:
        import nd_aggregate
        return nd_aggregate.main()
    idx = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert idx in ("1", "2"), "set CUDA_VISIBLE_DEVICES=1 or 2 (only these GPUs are ours)"
    args.gpu_uuid = {"1": "GPU-d54a30ae-7b4d-cc41-7d72-7ebdaf0f4798",
                     "2": "GPU-a867db5d-e391-4ccc-825a-8443e68b59a3"}[idx]
    names = C.audit_datasets()
    guard(names)
    if args.dataset:
        names = [args.dataset]
    i, k = map(int, args.shard.split("/"))
    if not args.dataset and not args.measure:   # fresh process per dataset: frees the GPU before the embed workers
        import subprocess
        for ds in names[i::k]:
            dn = UNITS / f"{ds}.done"
            if dn.exists() and f"draws={args.draws}" in dn.read_text():
                continue
            subprocess.run([sys.executable, __file__, "--run", "--dataset", ds, "--draws", str(args.draws)],
                           env=dict(os.environ))
        return
    for ds in names[i::k]:
        dn = UNITS / f"{ds}.done"
        if dn.exists() and f"draws={args.draws}" in dn.read_text() and not args.measure:
            continue
        t0 = time.time()
        try:
            T, u = run_dataset(ds, args)
            (UNITS / f"{ds}.done").write_text(f"{time.time() - t0:.1f}s draws={args.draws}\n")
            tot = time.time() - t0
            print(f"DONE {ds} total={tot:.1f}s F={len(u.yF)} E={len(u.yE)} classes={len(u.classes)}", flush=True)
            if args.measure:
                for key, v in T.items():
                    print(f"  {key}: {v:.1f}s")
        except Exception:
            traceback.print_exc()
            with open(OUT / "failures.log", "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{ds}\n")
        shutil.rmtree(SCRATCH / f"{ds}__f0", ignore_errors=True)


if __name__ == "__main__":
    main()
