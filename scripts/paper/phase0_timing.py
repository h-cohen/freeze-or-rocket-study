"""Phase 0 timing harness (DEVIATIONS X24): measure ONE real UCR unit per item, extrapolate.

No score is produced for any Phase 0 quantity: every number printed here is a wall/CPU/GPU
second count and an extrapolation. Nothing is written under results/ (scratch only, default
/tmp/freeze_or_rocket/phase0_timing).

Items
  p3        load/aggregate one dataset's K2 fixed-w refit -> LOO weight rule (arithmetic only)
  p4        MiniRocket / MultiRocket / MR-Hydra alone, aeon RidgeClassifierCV, n = 5, 10 draws
  p1        one planted-block cell: z = sqrt(rho) P r + sqrt(1-rho) (gamma M[y] + eps),
            2 probes (fixed w from P3, learned LOO w), 10 draws
  p5        late fusion (a) and stacking (b) on one encoder, one dataset, 10 draws
  p2-embed  4 depths x 2 poolings for one encoder (Chronos-T5-large), pre + twin0, GPU
  p2-score  prepare + Gram + probe for each of the 8 readout cells of the saved embeddings

Usage:
  .venv/bin/python scripts/paper/phase0_timing.py p3
  .venv/bin/python scripts/paper/phase0_timing.py p4 --dataset LargeKitchenAppliances
  .venv/bin/python scripts/paper/phase0_timing.py p1 --dataset LargeKitchenAppliances
  .venv/bin/python scripts/paper/phase0_timing.py p5 --dataset LargeKitchenAppliances --encoder mantis
  .venv-chronos/bin/python scripts/paper/phase0_timing.py p2-embed --gpu-uuid <uuid>
  .venv/bin/python scripts/paper/phase0_timing.py p2-score
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
TWINS = (0, 7, 42, 123, 2026)
N_DATASETS = 96
# P1 grid count assumed for the extrapolation (gamma grid not yet frozen; estimate scales linearly)
P1_GAMMAS = 6
P1_RHOS = 4
P1_SEEDS = 5
P1_REPLICATES = 10
P1_DRAWS = 10
# P2: pre + 5 twins
P2_VARIANTS = 6
P2_CELLS = 8


def total_rows() -> int:
    """[derived here] sum of n_train + n_test over the 96 audit-set UCR datasets."""
    df = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False)
    a = df[df.audit_set.astype(str) == "True"]
    assert len(a) == N_DATASETS, len(a)
    return int((a.n_train + a.n_test).sum())


def median_dataset() -> str:
    df = pd.read_csv(ROOT / "data" / "eligible.csv", keep_default_na=False)
    a = df[df.audit_set.astype(str) == "True"].copy()
    a["rows"] = a.n_train + a.n_test
    med = float(a.rows.median())
    return str(a.iloc[(a.rows - med).abs().argsort()[:1]].name.iloc[0])


def stopwatch():
    return time.perf_counter(), time.process_time()


def elapsed(t0):
    wall = time.perf_counter() - t0[0]
    cpu = time.process_time() - t0[1]
    return wall, cpu


def report(item, unit, measured, extra, estimate):
    out = dict(item=item, unit=unit, measured_s=round(measured, 3),
               measured_cpu_s=round(extra.get("cpu_s", 0.0), 3), estimate=estimate,
               **{k: v for k, v in extra.items() if k != "cpu_s"})
    print("TIMING " + json.dumps(out, default=float))
    return out


# ----------------------------------------------------------------------------------- P3
def p3(args):
    """One dataset's K2 frame: parse + per-family fixed-w means (the L4(a) rule's inputs)."""
    from freeze_or_rocket.probe_linear import W_GRID

    path = ROOT / "results" / "k2" / f"{args.dataset}__f0.csv"
    assert path.exists(), path
    t0 = stopwatch()
    df = pd.read_csv(path)
    wall, cpu = elapsed(t0)
    cols = {"dataset", "arm", "probe", "n", "draw", "acc", "block", "fixed_w"}
    assert cols.issubset(df.columns)
    acc = df.acc.to_numpy(float)
    t0 = stopwatch()
    n_means = 0
    for fam in ENCODERS:
        for w in W_GRID:
            pre = acc[(df.block == f"{fam}__pre") & (df.arm == "fused")
                      & np.isclose(pd.to_numeric(df.fixed_w, errors="coerce"), w)]
            n_means += 1
            for t in TWINS:
                tw = acc[(df.block == f"{fam}__twin{t}") & (df.arm == "fused")
                         & np.isclose(pd.to_numeric(df.fixed_w, errors="coerce"), w)]
                n_means += 1
            assert len(pre) == 10, (fam, w, len(pre))
    wall2, cpu2 = elapsed(t0)
    per_ds_wall, per_ds_cpu = wall + wall2, cpu + cpu2
    est = dict(datasets=N_DATASETS, wall_s=per_ds_wall * N_DATASETS,
               cpu_s=per_ds_cpu * N_DATASETS,
               cpu_h=per_ds_cpu * N_DATASETS / 3600.0)
    return report("P3", f"{args.dataset}__f0", per_ds_wall,
                  dict(cpu_s=per_ds_cpu, parse_wall_s=wall, means_wall_s=wall2,
                       selections=n_means), est)


# ----------------------------------------------------------------------------------- P4
def p4(args):
    from sklearn.linear_model import RidgeClassifierCV

    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.blocks.reference import impute_nan
    from freeze_or_rocket.pipeline import prepared_block
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.units import draw_support, get_unit

    u = get_unit(args.dataset, 0)
    blocks = {}
    t_prep = {}
    for name in ("R", "multirocket", "mr_hydra"):
        t0 = stopwatch()
        if name == "mr_hydra" and not cache.exists(u.key, name):
            Z = np.concatenate([cache.load(u.key, "multirocket"), cache.load(u.key, "hydra")], 1)
            Z, _ = impute_nan(Z, u.cap)
            bp = BlockPrep.fit(Z[u.cap])
            blocks[name] = bp.transform(Z)
        else:
            blocks[name], _ = prepared_block(u, name)
        t_prep[name] = elapsed(t0)
    nF = len(u.yF)
    fit_s, fit_c, pred_s, pred_c = 0.0, 0.0, 0.0, 0.0
    for name, X in blocks.items():
        assert X.shape[0] == nF + len(u.yE)
        for d in range(10):
            s = draw_support(u.yF, u.classes, 5, d)
            t0 = stopwatch()
            clf = RidgeClassifierCV()
            clf.fit(X[s], u.yF[s])
            wall, cpu = elapsed(t0)
            fit_s, fit_c = fit_s + wall, fit_c + cpu
            t0 = stopwatch()
            pred = clf.predict(X[nF:])
            wall, cpu = elapsed(t0)
            pred_s, pred_c = pred_s + wall, pred_c + cpu
            assert pred.shape == u.yE.shape
    wall = sum(w for w, _ in t_prep.values()) + fit_s + pred_s
    cpu = sum(c for _, c in t_prep.values()) + fit_c + pred_c
    assert any(np.isfinite(X).all() for X in blocks.values())
    est = dict(datasets=N_DATASETS, classifiers=3, draws=10, wall_s=wall * N_DATASETS,
               cpu_s=cpu * N_DATASETS, cpu_h=cpu * N_DATASETS / 3600.0,
               width={k: int(v.shape[1]) for k, v in blocks.items()})
    return report("P4", f"{args.dataset}__f0", wall, dict(cpu_s=cpu, prep_s=sum(w for w, _ in t_prep.values()),
                                                          fit_s=fit_s, predict_s=pred_s,
                                                          n_eval=len(u.yE)), est)


# ----------------------------------------------------------------------------------- P1
def _projected_r(u, seed: int):
    """P r for all rows: fixed 128 x 9996 projection, columns scaled to unit variance on the fit cap."""
    from freeze_or_rocket.pipeline import prepared_block

    Xp, _ = prepared_block(u, "R")
    rng = np.random.default_rng(seed)
    P = rng.normal(0.0, 1.0 / np.sqrt(Xp.shape[1]), (128, Xp.shape[1]))
    Z = Xp.astype(np.float64) @ P.T                        # (n, 128)
    sd = Z[u.cap].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Z / sd).astype(np.float32)


def _planted_cell(U, y_all, n_classes, rho, gamma, seed):
    """sqrt(rho) U + sqrt(1-rho) (gamma M[y] + eps), the spec's partly redundant block."""
    from freeze_or_rocket.blocks.planted import planted

    return (np.sqrt(rho) * U + np.sqrt(1.0 - rho) * planted(y_all, n_classes, gamma, seed=seed)).astype(
        np.float32)


def p1(args):
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.units import get_unit

    u = get_unit(args.dataset, 0)
    y_all = np.concatenate([u.yF, u.yE])
    nF = len(u.yF)
    t0 = stopwatch()
    U = _projected_r(u, args.seed)
    pr_wall, pr_cpu = elapsed(t0)
    assert U.shape == (len(y_all), 128)
    t0 = stopwatch()
    Z = _planted_cell(U, y_all, len(u.classes), args.rho, args.gamma, args.seed)
    bp = BlockPrep.fit(Z[u.cap])
    Xp = bp.transform(Z)
    cell_wall, cell_cpu = elapsed(t0)
    assert Xp.shape[1] <= 128 and np.isfinite(Xp).any()
    up = UnitProbe(u, Xp, device=None, budgets=(5,), draws=tuple(range(P1_DRAWS)))
    G = GramSet(Xp, up.P, up.Erows, None)
    t0 = stopwatch()
    rows_fixed, _ = up.run(G, arms=("fused",), fixed_w=args.fixed_w)
    fixed_wall, fixed_cpu = elapsed(t0)
    t0 = stopwatch()
    rows_learn, _ = up.run(G, arms=("fused",))
    learn_wall, learn_cpu = elapsed(t0)
    assert len(rows_fixed) == len(rows_learn) == P1_DRAWS
    assert all(np.isfinite([r["acc"] for r in rows_fixed + rows_learn]))
    assert len({r["w"] for r in rows_learn}) >= 1
    walls = dict(project=pr_wall, build=cell_wall, fixed=fixed_wall, learned=learn_wall)
    cpus = dict(project=pr_cpu, build=cell_cpu, fixed=fixed_cpu, learned=learn_cpu)
    cells = N_DATASETS * P1_RHOS * P1_GAMMAS * P1_SEEDS * P1_REPLICATES
    cell_cost_wall = cell_wall + fixed_wall + learn_wall
    cell_cost_cpu = cell_cpu + fixed_cpu + learn_cpu
    project_units = N_DATASETS * P1_SEEDS * P1_REPLICATES
    wall = cell_cost_wall * cells + pr_wall * project_units
    cpu = cell_cost_cpu * cells + pr_cpu * project_units
    est = dict(cells=cells, project_units=project_units, wall_s=wall, cpu_s=cpu, cpu_h=cpu / 3600.0,
               gammas_assumed=P1_GAMMAS, rhos=P1_RHOS, seeds=P1_SEEDS, replicates=P1_REPLICATES,
               draws=P1_DRAWS, probes=2, cell_cpu_s=cell_cost_cpu, project_cpu_s=pr_cpu)
    return report("P1", f"{args.dataset}__f0 rho={args.rho} gamma={args.gamma} seed={args.seed}",
                  cell_cost_wall + pr_wall, dict(cpu_s=cell_cost_cpu + pr_cpu, **walls), est)


# ----------------------------------------------------------------------------------- P5
def _scores(K1_SS, K1_ES, y_S, classes, K2_SS=None, K2_ES=None, w=None):
    """Decision scores for E rows and LOO scores for the support rows (kernel ridge, LOO alpha)."""
    from freeze_or_rocket import probe_linear as PL

    classes = np.asarray(classes)
    Y = PL._onehot(y_S, classes)
    ymean = Y.mean(0, keepdims=True)
    Yc = Y - ymean
    K1c_SS, K1c_ES = PL.center_grams(K1_SS, K1_ES)
    KS, KE = K1c_SS, K1c_ES
    if K2_SS is not None:
        K2c_SS, K2c_ES = PL.center_grams(K2_SS, K2_ES)
        KS, KE = w * K1c_SS + (1 - w) * K2c_SS, w * K1c_ES + (1 - w) * K2c_ES
    lam, U = np.linalg.eigh(0.5 * (KS + KS.T))
    lam = np.clip(lam, 0.0, None)
    loo = PL.loo_errors(KS, Yc, PL.ALPHA_GRID, eig=(lam, U))
    alpha = float(PL.ALPHA_GRID[int(np.argmin(loo))])
    coef = U @ ((U.T @ Yc) / (lam + alpha)[:, None])
    S_E = KE @ coef + ymean
    S_S = KS @ coef + ymean
    n = len(y_S)
    g = lam / (lam + alpha)
    resid = Yc - U @ (g[:, None] * (U.T @ Yc))
    one_minus = np.maximum((U * U) @ (alpha / (lam + alpha)) - 1.0 / n, 1e-15)
    S_S_loo = Y - resid / one_minus[:, None]
    return S_E, S_S_loo, alpha


def _softmax(S):
    Z = S - S.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def p5(args):
    from sklearn.linear_model import Ridge

    from freeze_or_rocket import metrics as M
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import draw_support, get_unit

    u = get_unit(args.dataset, 0)
    nF = len(u.yF)
    t0 = stopwatch()
    Rp, _ = prepared_block(u, "R")
    Xp, _ = prepared_block(u, f"{args.encoder}__pre")
    up = UnitProbe(u, Rp, device=None, budgets=(5,), draws=tuple(range(10)))
    GR = up.R
    GX = GramSet(Xp, up.P, up.Erows, None)
    prep_wall, prep_cpu = elapsed(t0)
    mix_wall = mix_cpu = 0.0
    for n, d, s in up.settings:
        yS = up.yP[s]
        R_SS, R_ES = GR.sub(s)
        X_SS, X_ES = GX.sub(s)
        # probe decision scores (R alone; fused at the frozen weight)
        SR_E, SR_S, aR = _scores(R_SS, R_ES, yS, u.classes)
        SF_E, SF_S, aF = _scores(R_SS, R_ES, yS, u.classes, X_SS, X_ES, w=args.fixed_w)
        t0 = stopwatch()
        # (a) probability averaging: mix softmaxed scores, weight by LOO accuracy on the support set
        PR_S, PF_S = _softmax(SR_S), _softmax(SF_S)
        PR_E, PF_E = _softmax(SR_E), _softmax(SF_E)
        best = None
        for lam in np.linspace(0.0, 1.0, 11):
            ps = lam * PR_S + (1 - lam) * PF_S
            acc = M.accuracy(yS, u.classes[ps.argmax(1)])
            if best is None or acc > best[0]:
                best = (acc, lam)
        lam = best[1]
        acc_a = M.accuracy(up.yE, u.classes[(lam * PR_E + (1 - lam) * PF_E).argmax(1)])
        # (b) stacking: ridge on the two probes' out-of-fold decision scores, LOO inside the support set
        F_S = np.concatenate([SR_S, SF_S], 1)
        F_E = np.concatenate([SR_E, SF_E], 1)
        preds = []
        for i in range(len(yS)):
            m = np.ones(len(yS), bool)
            m[i] = False
            r = Ridge(alpha=1.0).fit(F_S[m], yS[m])
            preds.append(r.predict(F_S[i:i + 1])[0])
        r = Ridge(alpha=1.0).fit(F_S, yS)
        acc_b = M.accuracy(up.yE, r.predict(F_E).round())
        mix_wall_now, mix_cpu_now = elapsed(t0)
        mix_wall += mix_wall_now
        mix_cpu += mix_cpu_now
        assert 0.0 <= acc_a <= 1.0 and 0.0 <= acc_b <= 1.0
    wall = prep_wall + mix_wall
    cpu = prep_cpu + mix_cpu
    units = N_DATASETS * len(ENCODERS) * (1 + len(TWINS))
    est = dict(units=units, wall_s=wall * units, cpu_s=cpu * units, cpu_h=cpu * units / 3600.0,
               encoders=len(ENCODERS), variants=1 + len(TWINS), methods=2,
               prep_wall_s=prep_wall, mix_wall_s=mix_wall)
    return report("P5", f"{args.dataset}__f0 {args.encoder}__pre", wall,
                  dict(cpu_s=cpu, prep_cpu_s=prep_cpu, mix_cpu_s=mix_cpu), est)


# ----------------------------------------------------------------------------------- P2
DEPTH_FRACS = (0.25, 0.5, 0.75, 1.0)


def _chronos_depths(n_layers: int) -> list[int]:
    """Transformer block index (0-based) closest to 25/50/75/100% of depth."""
    return [max(0, min(n_layers - 1, int(round(f * n_layers)) - 1)) for f in DEPTH_FRACS]


def p2_embed(args):
    UUIDS = {"GPU-21b34dcc-0659-c023-ebc5-79493108b99a", "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
             "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4"}
    if args.gpu_uuid not in UUIDS:
        raise ValueError(f"unapproved GPU UUID: {args.gpu_uuid}")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{args.gpu_uuid}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        import importlib.util

        import torch
        import torch.nn.functional as F

        from freeze_or_rocket._secrets import HF_TOKEN

        spec = importlib.util.spec_from_file_location(
            "chronos_worker", ROOT / "src" / "freeze_or_rocket" / "blocks" / "chronos_worker.py")
        W = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(W)
        CK, REV = "amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a"

        t0 = stopwatch()
        pre = W.build(CK, "pre", "cuda", HF_TOKEN, REV)
        load_pre_wall = elapsed(t0)[0]
        t0 = stopwatch()
        tw = W.build(CK, "twin0", "cuda", HF_TOKEN, REV)
        load_twin_wall = elapsed(t0)[0]
        n_layers = len(pre.model.model.encoder.block)
        depths = _chronos_depths(n_layers)
        Xz = np.load(ROOT / "data" / "emb" / f"{args.dataset}__f0" / "series.npy")
        assert Xz.ndim == 3 and np.isfinite(Xz).any()
        out = {}
        for tag, p in (("pre", pre), ("twin0", tw)):
            hook = {}
            handles = [p.model.model.encoder.block[k].register_forward_hook(
                (lambda kk: lambda _m, _i, o: hook.__setitem__(kk, o[0]))(k)) for k in depths]
            cells = {f"L{k}_{pool}": [] for k in depths for pool in ("mean", "last")}
            torch.cuda.synchronize()
            t0 = stopwatch()
            with torch.no_grad():
                for c in range(Xz.shape[1]):
                    for i in range(0, len(Xz), args.batch):
                        x = torch.as_tensor(np.ascontiguousarray(Xz[i:i + args.batch, c]),
                                            dtype=torch.float32)
                        if x.shape[-1] > 512:
                            x = F.interpolate(x[:, None], size=512, mode="linear",
                                              align_corners=False)[:, 0]
                        T = x.shape[-1]
                        p.embed(x)
                        for k in depths:
                            h = hook[k]
                            assert h.shape[1] >= T
                            cells[f"L{k}_mean"].append(h[:, :T].float().mean(1).cpu().numpy())
                            cells[f"L{k}_last"].append(h[:, T - 1].float().cpu().numpy())
                        hook.clear()
            torch.cuda.synchronize()
            wall = elapsed(t0)[0]
            for name, parts in cells.items():
                Z = np.concatenate(parts, 0)
                assert Z.shape[0] == len(Xz), (name, Z.shape)
                np.save(args.scratch / f"{args.dataset}__{tag}__{name}.npy", Z.astype(np.float32))
            out[tag] = wall
            for h in handles:
                h.remove()
            print(f"P2 embed {tag} rows={len(Xz)} wall={wall:.3f}s cells={len(cells)}", flush=True)
        wall_total = load_pre_wall + load_twin_wall + sum(out.values())
        rows = len(Xz)
        pass_wall = sum(out.values()) / 2.0
        per_row = pass_wall / rows
        est = dict(rows_unit=rows, total_rows=total_rows(), variants=P2_VARIANTS, cells=P2_CELLS,
                   depths=depths, n_layers=n_layers, load_pre_s=load_pre_wall, load_twin_s=load_twin_wall,
                   gpu_s_per_variant_unit=pass_wall,
                   gpu_s=(per_row * total_rows() * P2_VARIANTS) + 6 * 0.5 * (load_pre_wall + load_twin_wall))
        return report("P2-embed", f"{args.dataset}__f0 chronos pre+twin0", wall_total,
                      dict(cpu_s=0.0, **{f"wall_{k}": v for k, v in out.items()}), est)
    finally:
        lock.unlink(missing_ok=True)


def p2_score(args):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.prepare import BlockPrep
    from freeze_or_rocket.units import get_unit

    u = get_unit(args.dataset, 0)
    Rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(5,), draws=tuple(range(10)))
    names = sorted(p.name for p in args.scratch.glob(f"{args.dataset}__pre__*.npy"))
    assert len(names) == P2_CELLS, names
    wall = cpu = 0.0
    t0 = stopwatch()
    for name in names:
        Z = np.load(args.scratch / name)
        assert Z.shape[0] == len(u.yF) + len(u.yE)
        bp = BlockPrep.fit(Z[u.cap])
        Xp = bp.transform(Z)
        G = GramSet(Xp, up.P, up.Erows, None)
        rows, _ = up.run(G, arms=("fused",), fixed_w=args.fixed_w)
        assert len(rows) == 10 and np.isfinite([r["acc"] for r in rows]).all()
    wall, cpu = elapsed(t0)
    units = P2_CELLS * P2_VARIANTS * N_DATASETS
    est = dict(cells=units, wall_s=wall * units, cpu_s=cpu * units, cpu_h=cpu * units / 3600.0,
               per_cell_s=wall / P2_CELLS)
    return report("P2-score", f"{args.dataset}__f0 8 cells", wall, dict(cpu_s=cpu), est)


# ----------------------------------------------------------------------------------- dry runs
def dry_run(args):
    rng = np.random.default_rng(args.seed)
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.units import Unit

    yF = np.array([0, 0, 0, 1, 1, 1])
    yE = np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "A", np.zeros((6, 1, 8), np.float32), yF,
             np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    r = rng.normal(size=(10, 4)).astype(np.float32)
    up = UnitProbe(u, r, device=None, budgets=(2,), draws=(0, 1))
    G = GramSet(rng.normal(size=(10, 3)).astype(np.float32), up.P, up.Erows, None)
    base, _ = up.run(None)
    fused, _ = up.run(G, arms=("fused",))
    assert len(base) == len(fused) == 2
    z = rng.normal(size=(10, 128)).astype(np.float32)
    from freeze_or_rocket.prepare import BlockPrep
    bp = BlockPrep.fit(z[:6])
    Xp = bp.transform(z)
    assert Xp.shape == (10, 128)
    u2 = Unit("dry", 0, "A", np.zeros((6, 1, 8), np.float32), yF,
              np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    up2 = UnitProbe(u2, rng.normal(size=(10, 4)).astype(np.float32), device=None, budgets=(2,),
                    draws=(0, 1))
    G2 = GramSet(Xp, up2.P, up2.Erows, None)
    fixed, _ = up2.run(G2, arms=("fused",), fixed_w=0.75)
    assert len(fixed) == 2 and np.isfinite([q["acc"] for q in fixed]).all()
    s_e, s_s, a = _scores(np.eye(len(yF)), np.eye(len(yF)), yF, np.array([0, 1]),
                          np.eye(len(yF)), np.eye(len(yF)), w=0.5)
    assert s_e.shape == (len(yF), 2) and np.isfinite(s_e).all() and np.isfinite(s_s).all()
    assert a in PL.ALPHA_GRID
    assert _chronos_depths(24) == [5, 11, 17, 23]
    print(f"phase0 timing dry-run PASS seed={args.seed} depths={_chronos_depths(24)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("item", choices=("p3", "p4", "p1", "p5", "p2-embed", "p2-score"),
                    nargs="?", default="p1")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--encoder", default="mantis")
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--fixed-w", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--gpu-uuid", choices=sorted({
        "GPU-21b34dcc-0659-c023-ebc5-79493108b99a", "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
        "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4"}))
    ap.add_argument("--scratch", type=Path, default=Path("/tmp/freeze_or_rocket/phase0_timing"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dataset is None:
        args.dataset = median_dataset() if args.item != "p2-embed" else "LargeKitchenAppliances"
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        dry_run(args)
        return
    {"p3": p3, "p4": p4, "p1": p1, "p5": p5, "p2-embed": p2_embed, "p2-score": p2_score}[args.item](args)


if __name__ == "__main__":
    main()
