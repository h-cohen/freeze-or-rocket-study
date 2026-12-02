"""P5 (spec phase0_2026-11-25c, DEVIATIONS X24 + the 2026-11-25c PI-ruling addendum): late fusion
and stacking on UCR.

The two single-block probes (steering: "the MiniRocket probe and the encoder probe") are
  R  MiniRocket alone (block R),
  E  the encoder alone (block <family>__<variant>), i.e. E without R; no P3 block weight is involved.
One unit = one (dataset, encoder, variant), variant = the default output ("pre") or a twin
(twin0, twin7, twin42, twin123, twin2026). Both methods are fitted on the n = 5 support draw of each
of the 10 draws, and scored on all probe E rows of the dataset.

(a) Probability averaging: softmax of the ridge decision scores of R and of E. The mixing weight
    lambda over an 11-point grid is chosen per held-out dataset from the other 95 datasets only
    (leave-one-dataset-out; PI ruling 2026-11-25c), ties to the smaller lambda, and the reported B
    uses each dataset's own held-out choice. The pooled rule over all 96 (empty hold-out complement,
    the P3 convention) is reported for audit only, never used for a reported B.
(b) Stacking: RidgeClassifier(alpha = 1), one-vs-rest on the class labels — not a regression on the
    integer labels — on the out-of-fold decision scores of R and E, trained on the probes'
    closed-form leave-one-out (out-of-fold) support scores and applied to the E scores of the
    full-support fits. Leave-one-out inside the support set. X24 measured a refit loop; the
    closed-form LOO of `audit.probe_linear` gives the same out-of-fold scores at O(1) cost, so the
    measured cost is an upper bound and the cap is not affected.

Phase 0 numerical guard (X24 addendum ruling 4): every prepared block goes through
`phase0_common.guarded_block`, and the dropped count is stored per row.

Reported: B = mean over draws of acc(fusion) - acc(R), in accuracy points, against MiniRocket alone,
for the pre output and for the twin mean (G_cond = B_pre - B_twin), with the repo statistics.

Cap (X24): P5 3.5 CPU-h; checked before each unit.

Repro: the probe's R-alone rows vs results/audit/<unit>/R.csv, and the encoder-alone decision scores
vs results/audit/<unit>/<encoder>__pre.csv (arm "alone", same draws; that path is committed with the
unguarded prepare, so the comparison is made there and the guarded width is printed).

Usage
  .venv/bin/python scripts/paper/p5_late_fusion.py --dry-run
  .venv/bin/python scripts/paper/p5_late_fusion.py --repro-check
  .venv/bin/python scripts/paper/p5_late_fusion.py --run        # then --select for the summaries
  .venv/bin/python scripts/paper/p5_late_fusion.py --select
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import phase0_common as C  # noqa: E402  (stdlib only at import time)

C.set_thread_env(C.threads_from_argv())  # must precede numpy

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

ITEM = "p5"
LAMBDAS = tuple(np.round(np.linspace(0.0, 1.0, 11), 2))
STACK_ALPHA = 1.0
VARIANTS = ("pre",) + tuple(f"twin{t}" for t in C.TWINS)


# ------------------------------------------------------------------- ridge decision scores (X24 harness)
def scores(K_SS, K_ES, y_S, classes):
    """Decision scores for E rows and LOO scores for support rows of one block (kernel ridge, LOO
    alpha)."""
    from freeze_or_rocket import probe_linear as PL

    classes = np.asarray(classes)
    Y = PL._onehot(y_S, classes)
    ymean = Y.mean(0, keepdims=True)
    Yc = Y - ymean
    KS, KE = PL.center_grams(K_SS, K_ES)
    lam, U = np.linalg.eigh(0.5 * (KS + KS.T))
    lam = np.clip(lam, 0.0, None)
    loo = PL.loo_errors(KS, Yc, PL.ALPHA_GRID, eig=(lam, U))
    ai = PL._select(loo[None, :], [1.0], PL.ALPHA_GRID)[1]   # same tie-break as the alone arm
    alpha = float(PL.ALPHA_GRID[ai])
    coef = U @ ((U.T @ Yc) / (lam + alpha)[:, None])
    S_E = KE @ coef + ymean
    S_S = KS @ coef + ymean
    n = len(y_S)
    g = lam / (lam + alpha)
    resid = Yc - U @ (g[:, None] * (U.T @ Yc))
    one_minus = np.maximum((U * U) @ (alpha / (lam + alpha)) - 1.0 / n, 1e-15)
    S_S_loo = Y - resid / one_minus[:, None]
    assert S_E.shape[1] == len(classes) and C.np_isfinite(S_E) and C.np_isfinite(S_S_loo)
    return S_E, S_S_loo, alpha


def softmax(S):
    Z = S - S.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def stack_scores(SR_E, SR_S_loo, SE_E, SE_S_loo, y_S, y_E):
    """RidgeClassifier (one-vs-rest on the class labels) on the two probes' out-of-fold support scores,
    applied to the E scores; returns (accuracy on E, mean |coef|).

    The out-of-fold scores are the closed-form leave-one-out decision scores of the kernel ridge
    (`probe_linear.loo_errors` algebra, returned by ``scores``), not refitted leave-one-out models:
    same quantity, O(1) cost instead of one refit per support row.
    """
    from sklearn.linear_model import RidgeClassifier

    from freeze_or_rocket.metrics import accuracy

    F_S = np.concatenate([SR_S_loo, SE_S_loo], 1)
    F_E = np.concatenate([SR_E, SE_E], 1)
    assert F_S.shape[0] == len(y_S) and F_E.shape[0] == len(y_E)
    r = RidgeClassifier(alpha=STACK_ALPHA).fit(F_S, y_S)
    pred = r.predict(F_E)
    assert pred.shape == y_E.shape
    return accuracy(y_E, pred), float(np.mean(np.abs(r.coef_)))


def run_unit(u, Xp, up, lambdas=LAMBDAS):
    """One (dataset, encoder, variant) unit: pairing accuracy at each lambda and the stack."""
    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.pipeline import GramSet

    G = GramSet(Xp, up.P, up.Erows, None)
    GR = up.R
    rows = []
    with C.Elapsed() as tall:
        for n, d, s in up.settings:
            yS = up.yP[s]
            R_SS, R_ES = GR.sub(s)
            X_SS, X_ES = G.sub(s)
            SR_E, SR_S, aR = scores(R_SS, R_ES, yS, u.classes)
            SE_E, SE_S, aE = scores(X_SS, X_ES, yS, u.classes)
            PR_S, PE_S = softmax(SR_S), softmax(SE_S)
            PR_E, PE_E = softmax(SR_E), softmax(SE_E)
            acc_R = accuracy(up.yE, u.classes[SR_E.argmax(1)])
            acc_E = accuracy(up.yE, u.classes[SE_E.argmax(1)])
            row = dict(dataset=u.dataset, draw=int(d), n=str(n), acc_R=acc_R, acc_enc=acc_E,
                       alpha_R=aR, alpha_enc=aE)
            for lam in lambdas:
                P = lam * PR_E + (1.0 - lam) * PE_E
                a = accuracy(up.yE, u.classes[P.argmax(1)])
                assert 0.0 <= a <= 1.0
                row[f"acc_fuse_{lam:.2f}"] = a
            acc_b, coef = stack_scores(SR_E, SR_S, SE_E, SE_S, yS, up.yE)
            row["acc_stack"] = acc_b
            row["stack_coef_absmean"] = coef
            rows.append(row)
    assert len(rows) == len(up.settings)
    return rows, tall.cpu


def run(args):
    from freeze_or_rocket.pipeline import UnitProbe
    from freeze_or_rocket.units import get_unit

    datasets = args.datasets or C.audit_datasets()
    assert len(set(datasets)) == len(datasets)
    if args.limit:
        datasets = datasets[: args.limit]
    units_csv = args.out_dir / "p5_units.csv"
    budget = C.Budget(args.cap_hours, label=ITEM)
    seen = []
    stopped = None
    for ds in datasets:
        if ds in C.done_keys(units_csv, "dataset"):
            continue
        est = max(args.first_unit_prior_s, float(np.median(seen)) if seen else 0.0)
        try:
            budget.check(est_cpu=est)
        except C.CapReached as e:
            stopped = str(e)
            print(f"STOP {e}", flush=True)
            break
        u = get_unit(ds, 0)
        with C.Elapsed() as t:
            Rp, dropped_R, _ = C.guarded_block(u, "R")
            up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
            rows = []
            n_units = 0
            for enc in args.encoders:
                for var in VARIANTS:
                    Xp, dropped_X, _ = C.guarded_block(u, f"{enc}__{var}")
                    assert Xp.shape[0] == len(u.yF) + len(u.yE), Xp.shape
                    ur, cpu = run_unit(u, Xp, up)
                    for r in ur:
                        r.update(encoder=enc, variant=var, guard_dropped_R=int(dropped_R),
                                 guard_dropped_enc=int(dropped_X), sec=float(cpu / max(len(ur), 1)))
                    rows += ur
                    n_units += 1
        C.append_rows(units_csv, rows)
        budget.add(wall=t.wall, cpu=t.cpu)
        seen.append(t.cpu)
        C.unit_line(ITEM, f"{ds}__f0", t.wall, t.cpu, units=n_units, rows=len(rows),
                    guard_dropped_R=dropped_R,
                    datasets_done=len(C.done_keys(units_csv, "dataset")))
    print("BUDGET " + json.dumps(budget.summary()), flush=True)
    if stopped:
        print(f"STOPPED short of the full list: {stopped}", flush=True)
    if not args.no_select and len(C.done_keys(units_csv, "dataset")) >= args.expect_datasets:
        select(args)


# ---------------------------------------------------------------------------------- selection / summary
def _lam_col(lam: float, lambdas=LAMBDAS) -> str:
    col = f"acc_fuse_{lam:.2f}"
    assert col in [f"acc_fuse_{x:.2f}" for x in lambdas], col
    return col


def loo_choice(A: np.ndarray) -> tuple[int, np.ndarray, float]:
    """Pooled choice (rule over all rows) and per-held-out choices over the lambda grid.

    Ties go to the smaller lambda (P3 convention). A[i, j] = mean accuracy of dataset i at lambda j.
    """
    m = A.mean(0)
    j = int(np.flatnonzero(np.isclose(m, m.max()))[0])
    n = A.shape[0]
    tot = A.sum(0)
    ch = np.empty(n, np.int64)
    for i in range(n):
        r = (tot - A[i]) / (n - 1)
        ch[i] = int(np.flatnonzero(np.isclose(r, r.max()))[0])
    counts = np.bincount(ch, minlength=A.shape[1])
    mode = int(np.flatnonzero(counts == counts.max())[0])
    return j, ch, float(counts[mode] / n)


def select(args):
    import pandas as pd

    from freeze_or_rocket import metrics as M

    df = pd.read_csv(args.out_dir / "p5_units.csv")
    datasets = sorted(df.dataset.unique())
    assert len(datasets) == args.expect_datasets, f"{len(datasets)} datasets, expected " \
                                                 f"{args.expect_datasets}"
    lam_cols = [_lam_col(lam) for lam in args.lambdas]
    choices, summary, per_ds_rows = [], [], []
    for enc in args.encoders:
        for var in VARIANTS:
            sub = df[(df.encoder == enc) & (df.variant == var)]
            assert len(sub) == len(datasets) * args.draws, (enc, var, len(sub))
            A = np.empty((len(datasets), len(lam_cols)))
            R = np.empty(len(datasets))
            S = np.empty(len(datasets))
            for i, ds in enumerate(datasets):
                x = sub[sub.dataset == ds]
                assert len(x) == args.draws, (ds, len(x))
                A[i] = x[lam_cols].to_numpy(float).mean(0)
                R[i] = x.acc_R.to_numpy(float).mean()
                S[i] = x.acc_stack.to_numpy(float).mean()
            assert C.np_isfinite(A) and ((0 <= A) & (A <= 1)).all()
            j, ch, share = loo_choice(A)
            lam = float(args.lambdas[j])                    # pooled rule: audit / addendum only
            lam_loo = np.asarray(args.lambdas, float)[ch]   # each dataset's own held-out choice
            acc_loo = A[np.arange(len(datasets)), ch]
            choices.append(dict(encoder=enc, variant=var, lam_frozen=lam,
                                mean_acc_frozen=float(A[:, j].mean()),
                                mean_acc_loo_choice=float(acc_loo.mean()),
                                mean_lam_loo=float(lam_loo.mean()),
                                mean_acc_at_lam_0=float(A[:, lam_cols.index(_lam_col(0.0))].mean()),
                                mode_lambda=float(args.lambdas[int(np.bincount(
                                    ch, minlength=len(lam_cols)).argmax())]),
                                mode_share=share, n_datasets=len(datasets),
                                source="results/phase0/p5/p5_units.csv"))
            for i, ds in enumerate(datasets):
                per_ds_rows.append(dict(encoder=enc, variant=var, dataset=ds,
                                        lam_frozen=lam, lam_loo=float(lam_loo[i]),
                                        B_fuse_points=100.0 * (acc_loo[i] - R[i]),
                                        B_fuse_pooled_lambda_points=100.0 * (A[i, j] - R[i]),
                                        B_stack_points=100.0 * (S[i] - R[i])))
    per = pd.DataFrame(per_ds_rows)
    # twin mean per (encoder, dataset), then pre vs twin and G_cond
    agg = []
    for enc in args.encoders:
        pre = per[(per.encoder == enc) & (per.variant == "pre")].set_index("dataset")
        assert len(pre) == len(datasets), (enc, len(pre))
        tw = per[(per.encoder == enc) & (per.variant != "pre")]
        assert len(tw) == len(datasets) * len(C.TWINS), (enc, len(tw))
        twm = tw.groupby("dataset")[["B_fuse_points", "B_fuse_pooled_lambda_points",
                                     "B_stack_points"]].mean()
        twm = twm.reindex(pre.index)
        assert C.np_isfinite(twm.to_numpy())
        for quantity, col in (("B_fuse", "B_fuse_points"),
                              ("B_fuse_pooled_lambda_audit", "B_fuse_pooled_lambda_points"),
                              ("B_stack", "B_stack_points")):
            for kind, vec in (("pre", pre[col].to_numpy(float)),
                              ("twin_mean", twm[col].to_numpy(float)),
                              ("G_cond", pre[col].to_numpy(float) - twm[col].to_numpy(float))):
                ci = M.mean_ci(vec, n_boot=args.bootstrap_n, seed=args.percentile_seed)
                bca = M.bca_ci(vec, args.bootstrap_n, seed=args.bca_seed)
                agg.append(dict(encoder=enc, method=quantity, kind=kind, n_datasets=len(vec),
                                mean_points=float(vec.mean()), lo95_points=ci["lo95"],
                                hi95_points=ci["hi95"], bca_lo95_points=bca[0],
                                bca_hi95_points=bca[1],
                                p_signflip=M.signflip_test(vec, n_flips=args.signflip_n,
                                                           seed=args.signflip_seed),
                                source="results/phase0/p5/p5_units.csv [derived here]"))
    a = pd.DataFrame(agg)
    a["p_holm"] = np.nan
    for method in a.method.unique():
        m = (a.method == method) & (a.kind != "G_cond")
        a.loc[m, "p_holm"] = M.holm(a.loc[m, "p_signflip"].to_numpy(float))
    C.write_csv(args.out_dir / "p5_choices.csv", choices)
    C.write_csv(args.out_dir / "p5_per_dataset.csv", per_ds_rows)
    C.write_csv(args.out_dir / "p5_summary.csv", a.to_dict("records"))
    print(pd.DataFrame(choices).round(4).to_string(index=False))
    print(a.round(3).to_string(index=False))


# ---------------------------------------------------------------------------------- repro / dry run
def repro_check(args):
    import pandas as pd

    from freeze_or_rocket.metrics import accuracy
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    ds = args.repro_dataset or C.audit_datasets()[0]
    enc = args.repro_encoder
    u = get_unit(ds, 0)
    with C.Elapsed() as t:
        Rp, _ = prepared_block(u, "R")          # unguarded, as the committed rows were produced
        up = UnitProbe(u, Rp, device=None, budgets=(args.n,), draws=tuple(range(args.draws)))
        base, _ = up.run(None)
        Xp, _ = prepared_block(u, f"{enc}__pre")
        G = GramSet(Xp, up.P, up.Erows, None)
        accs, alphas = [], []
        for n, d, s in up.settings:
            X_SS, X_ES = G.sub(s)
            S_E, _, a = scores(X_SS, X_ES, up.yP[s], u.classes)
            accs.append(accuracy(up.yE, u.classes[S_E.argmax(1)]))
            alphas.append(a)
    assert len(base) == len(accs) == args.draws
    # 1) R alone vs the committed audit rows
    src = pd.read_csv(ROOT / "results" / "audit" / f"{ds}__f0" / "R.csv")
    src = src[(src.probe == "linear") & (src.arm == "R") & (src.n.astype(str) == str(args.n))]
    src = src.sort_values("draw")
    assert len(src) == args.draws
    diff = float(np.max(np.abs(np.array([r["acc"] for r in base]) - src.acc.to_numpy(float))))
    print(f"P5 repro {ds} R-alone vs results/audit: max |diff|={diff:.12g}")
    assert diff <= args.repro_tolerance, diff
    # 2) encoder-alone decision scores vs the committed audit "alone" rows (same draws)
    src2 = pd.read_csv(ROOT / "results" / "audit" / f"{ds}__f0" / f"{enc}__pre.csv")
    src2 = src2[(src2.probe == "linear") & (src2.arm == "alone")
                & (src2.n.astype(str) == str(args.n))].sort_values("draw")
    assert len(src2) == args.draws, (ds, enc, len(src2))
    d2 = float(np.max(np.abs(np.asarray(accs) - src2.acc.to_numpy(float))))
    print(f"P5 repro {ds} {enc}__pre encoder-alone vs results/audit: max |diff|={d2:.12g} "
          f"(alpha={sorted(set(alphas))}, {t.wall:.2f}s)")
    assert d2 <= args.repro_tolerance, d2
    # 3) the guarded preparation the run uses, reported next to the committed (unguarded) one
    _, dropped_R, _ = C.guarded_block(u, "R")
    _, dropped_X, metaX = C.guarded_block(u, f"{enc}__pre")
    print(f"P5 repro guard: R dropped={dropped_R}; {enc}__pre dropped={dropped_X} "
          f"width={metaX['width']}")


def dry_run(args):
    """Synthetic unit through the fusion/stacking path, then planted-answer selection."""
    import pandas as pd

    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.units import Unit

    rng = np.random.default_rng(args.seed)
    yF = np.repeat(np.arange(2), 3).astype(np.int64)
    yE = np.array([0, 1, 0, 1, 0, 1], np.int64)
    u = Unit(args.dry_dataset, 0, "A", np.zeros((len(yF), 1, 8), np.float32), yF,
             np.zeros((len(yE), 1, 8), np.float32), yE, None, None, np.arange(len(yF)),
             np.arange(2))

    Rfake = rng.normal(size=(len(yF) + len(yE), 8)).astype(np.float32)
    Xfake = Rfake + rng.normal(0.3, size=Rfake.shape).astype(np.float32)
    from freeze_or_rocket.pipeline import UnitProbe

    up = UnitProbe(u, Rfake, device=None, budgets=(2,), draws=(0, 1))
    rows, cpu = run_unit(u, Xfake, up)
    assert len(rows) == 2
    for r in rows:
        assert 0.0 <= r["acc_stack"] <= 1.0 and 0.0 <= r["acc_R"] <= 1.0
        assert 0.0 <= r["acc_enc"] <= 1.0
        vals = [r[f"acc_fuse_{lam:.2f}"] for lam in LAMBDAS]
        assert all(0.0 <= v <= 1.0 and np.isfinite(v) for v in vals), vals
        assert r["alpha_R"] in PL.ALPHA_GRID and r["alpha_enc"] in PL.ALPHA_GRID
    # planted selection: lambda = 0.3 is the best on every dataset
    best = 0.3
    frames = []
    for i in range(8):
        for d in range(2):
            row = dict(dataset=f"d{i}", draw=d, acc_R=0.5, acc_stack=0.5 + 0.01 * (i % 2))
            for lam in LAMBDAS:
                row[f"acc_fuse_{lam:.2f}"] = 0.7 - 0.5 * abs(lam - best) + 0.001 * d
            frames.append(row)
    f = pd.DataFrame(frames)
    lam_cols = [_lam_col(lam) for lam in LAMBDAS]
    A = np.array([f[f.dataset == ds][lam_cols].to_numpy(float).mean(0)
                  for ds in sorted(set(f.dataset))])
    j, ch, share = loo_choice(A)
    assert abs(float(LAMBDAS[j]) - best) < 1e-12, (LAMBDAS[j], best)
    assert share == 1.0 and ch.shape == (8,) and np.all(np.asarray(LAMBDAS)[ch] == best)

    # full select path on a synthetic units table (3 datasets, 2 draws, planted lambda = 0.3)
    import copy

    rows = []
    for enc in args.encoders:
        for var in VARIANTS:
            for i in range(3):
                for d in range(2):
                    r = dict(dataset=f"d{i}", encoder=enc, variant=var, draw=d, n="5",
                             acc_R=0.5, acc_enc=0.55, acc_stack=0.55 + 0.01 * i,
                             alpha_R=1.0, alpha_enc=1.0, stack_coef_absmean=0.1,
                             guard_dropped_R=0, guard_dropped_enc=0, sec=0.0)
                    for lam in LAMBDAS:
                        r[f"acc_fuse_{lam:.2f}"] = 0.7 - 0.5 * abs(lam - best) + 0.001 * d
                    rows.append(r)
    tmp = args.dry_dir / "p5_select"
    tmp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tmp / "p5_units.csv", index=False)
    sa = copy.copy(args)
    sa.out_dir = tmp
    sa.expect_datasets = 3
    sa.draws = 2
    sa.bootstrap_n, sa.signflip_n = 500, 1000
    select(sa)
    ch2 = pd.read_csv(tmp / "p5_choices.csv")
    assert (ch2.lam_frozen == best).all(), ch2[["encoder", "variant", "lam_frozen"]]
    pd2 = pd.read_csv(tmp / "p5_per_dataset.csv")
    assert np.allclose(pd2.lam_loo, best), pd2[["dataset", "lam_loo"]]
    # the reported B uses each dataset's own held-out lambda, the audit column the pooled one
    assert np.allclose(pd2.B_fuse_points, pd2.B_fuse_pooled_lambda_points)
    # planted B: acc = 0.7 + 0.001 * mean(draws) at the best lambda, acc_R = 0.5
    assert np.allclose(pd2.B_fuse_points, 100.0 * (0.7 + 0.0005 - 0.5)), pd2.B_fuse_points
    sm = pd.read_csv(tmp / "p5_summary.csv")
    assert len(sm) == len(args.encoders) * 3 * 3, len(sm)
    assert np.isfinite(sm.mean_points).all() and np.isfinite(sm.bca_lo95_points).all()
    print(f"P5 dry-run PASS seed={args.seed} planted_lambda={LAMBDAS[j]} share={share} "
          f"unit_cpu_s={cpu:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=C.RESULTS / "p5")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--encoders", nargs="+", default=list(C.ENCODERS))
    ap.add_argument("--lambdas", type=float, nargs="+", default=list(LAMBDAS))
    ap.add_argument("--draws", type=int, default=C.N_DRAWS)
    ap.add_argument("--n", type=int, default=C.NBUDGET)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cap-hours", type=float, default=3.5, help="X24 P5 CPU cap")
    ap.add_argument("--first-unit-prior-s", type=float, default=1.538,
                    help="X24 measured P5 unit (EOGVerticalSignal, mantis__pre: 1.538 s)")
    ap.add_argument("--bootstrap-n", type=int, default=10000)
    ap.add_argument("--percentile-seed", type=int, default=0)
    ap.add_argument("--bca-seed", type=int, default=20261111)
    ap.add_argument("--signflip-n", type=int, default=100000)
    ap.add_argument("--signflip-seed", type=int, default=0)
    ap.add_argument("--repro-dataset", default=None)
    ap.add_argument("--repro-encoder", default="mantis")
    ap.add_argument("--repro-tolerance", type=float, default=1e-9)
    ap.add_argument("--dry-dataset", default="dry")
    ap.add_argument("--dry-dir", type=Path, default=Path("/tmp/freeze_or_rocket/phase0_dry"))
    ap.add_argument("--expect-datasets", type=int, default=96)
    ap.add_argument("--no-select", action="store_true")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--select", action="store_true")
    args = ap.parse_args()
    if not (args.dry_run or args.repro_check):
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if not (args.dry_run or args.repro_check or args.run or args.select):
        ap.error("select --dry-run, --repro-check, --run, or --select")
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        run(args)
    elif args.select:
        select(args)


if __name__ == "__main__":
    main()
