"""P5 stacking diagnostic (DEVIATIONS X26 item 3): one dataset, no stored score touched.

Question: is the -2.7 to -4.3 point stacking loss in `p5_late_fusion.py` a coding error (out-of-fold
scores, label encoding, class order, LOO inside the support) or a genuine property of stacking at n = 5
labels per class?

What it checks on one dataset and one encoder variant:
  1. the committed stack accuracy (same code path as `p5_late_fusion.run_unit`);
  2. the closed-form leave-one-out decision scores against an explicit leave-one-out refit (accuracy
     per draw, both blocks);
  3. the base accuracies on the support (out-of-fold) and on the test rows;
  4. a leaky comparison: the same ridge trained on in-sample support scores.

Writes nothing under `results/`. Everything is read from the committed blocks.

Usage
  .venv/bin/python scripts/paper/p5_stack_diag.py --dataset HandOutlines --encoder mantis
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import phase0_common as C  # noqa: E402  (stdlib only at import time)

C.set_thread_env(C.threads_from_argv())  # must precede numpy

sys.path.insert(0, str(ROOT / "src"))  # noqa: E402

import argparse  # noqa: E402

import numpy as np  # noqa: E402

import freeze_or_rocket.probe_linear as PL  # noqa: E402
import p5_late_fusion as P5  # noqa: E402
from freeze_or_rocket.metrics import accuracy  # noqa: E402
from freeze_or_rocket.pipeline import GramSet, UnitProbe  # noqa: E402
from freeze_or_rocket.units import get_unit  # noqa: E402
from sklearn.linear_model import RidgeClassifier  # noqa: E402


def refit_loo_accuracy(Xp, pool, s, ys, classes, alpha):
    """Explicit leave-one-out refit on the support set (recentred every time), same alpha."""
    Xpool = Xp[pool]
    pred, truth = [], []
    for i in range(len(s)):
        keep = np.delete(np.arange(len(s)), i)
        Xk = Xpool[s[keep]]
        Y = PL._onehot(ys[keep], np.asarray(classes))
        ym = Y.mean(0, keepdims=True)
        KS, KE = PL.center_grams(PL.gram(Xk, Xk), PL.gram(Xpool[s[i]][None, :], Xk))
        lam, U = np.linalg.eigh(0.5 * (KS + KS.T))
        lam = np.clip(lam, 0.0, None)
        coef = U @ ((U.T @ (Y - ym)) / (lam + float(alpha))[:, None])
        pred.append(classes[int(np.argmax((KE @ coef + ym)[0]))])
        truth.append(ys[i])
    return accuracy(np.array(truth), np.array(pred))


def in_sample(K_SS, K_ES, y_S, classes, alpha):
    Y = PL._onehot(y_S, np.asarray(classes))
    ym = Y.mean(0, keepdims=True)
    KS, KE = PL.center_grams(K_SS, K_ES)
    lam, U = np.linalg.eigh(0.5 * (KS + KS.T))
    lam = np.clip(lam, 0.0, None)
    coef = U @ ((U.T @ (Y - ym)) / (lam + float(alpha))[:, None])
    return KE @ coef + ym


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="HandOutlines")
    ap.add_argument("--encoder", default="mantis")
    ap.add_argument("--variant", default="pre")
    args = ap.parse_args()

    u = get_unit(args.dataset, 0)
    Rp, dropped_R, _ = C.guarded_block(u, "R")
    up = UnitProbe(u, Rp, device=None, budgets=(C.NBUDGET,), draws=tuple(range(C.N_DRAWS)))
    Xp, dropped_X, _ = C.guarded_block(u, f"{args.encoder}__{args.variant}")
    G = GramSet(Xp, up.P, up.Erows, None)

    acc = dict(R=[], E=[], stack=[], insample=[], supR_cf=[], supR_refit=[],
               supE_cf=[], supE_refit=[])
    for n, d, s in up.settings:
        yS = up.yP[s]
        R_SS, R_ES = up.R.sub(s)
        X_SS, X_ES = G.sub(s)
        SR_E, SR_S, aR = P5.scores(R_SS, R_ES, yS, u.classes)
        SE_E, SE_S, aE = P5.scores(X_SS, X_ES, yS, u.classes)
        acc["R"].append(accuracy(up.yE, u.classes[SR_E.argmax(1)]))
        acc["E"].append(accuracy(up.yE, u.classes[SE_E.argmax(1)]))
        acc["stack"].append(P5.stack_scores(SR_E, SR_S, SE_E, SE_S, yS, up.yE)[0])
        acc["supR_cf"].append(accuracy(yS, u.classes[SR_S.argmax(1)]))
        acc["supR_refit"].append(refit_loo_accuracy(Rp, up.P, s, yS, u.classes, aR))
        acc["supE_cf"].append(accuracy(yS, u.classes[SE_S.argmax(1)]))
        acc["supE_refit"].append(refit_loo_accuracy(Xp, up.P, s, yS, u.classes, aE))
        SR_S_ins = in_sample(R_SS, R_SS, yS, u.classes, aR)
        SE_S_ins = in_sample(X_SS, X_SS, yS, u.classes, aE)
        F_E = np.concatenate([SR_E, SE_E], 1)
        acc["insample"].append(accuracy(up.yE, RidgeClassifier(alpha=1)
                                        .fit(np.concatenate([SR_S_ins, SE_S_ins], 1), yS)
                                        .predict(F_E)))

    print(f"{args.dataset} {args.encoder}__{args.variant}: {len(acc['R'])} draws, "
          f"guard R={dropped_R} enc={dropped_X}")
    print(f"test accuracy      R {100*np.mean(acc['R']):.3f}  E {100*np.mean(acc['E']):.3f}")
    print(f"stack accuracy     {100*np.mean(acc['stack']):.3f}   (committed path)")
    print(f"stack, in-sample   {100*np.mean(acc['insample']):.3f}   (leaky comparison)")
    print("support LOO acc  cf/refit: R "
          + " ".join(f"{c:.2f}/{r:.2f}" for c, r in zip(acc["supR_cf"], acc["supR_refit"]))
          + " | E "
          + " ".join(f"{c:.2f}/{r:.2f}" for c, r in zip(acc["supE_cf"], acc["supE_refit"])))
    print(f"support LOO mean  R {100*np.mean(acc['supR_cf']):.1f} "
          f"(refit {100*np.mean(acc['supR_refit']):.1f})  "
          f"E {100*np.mean(acc['supE_cf']):.1f} (refit {100*np.mean(acc['supE_refit']):.1f})")
    assert np.allclose(acc["supR_cf"], acc["supR_refit"])
    assert np.allclose(acc["supE_cf"], acc["supE_refit"])


if __name__ == "__main__":
    main()
