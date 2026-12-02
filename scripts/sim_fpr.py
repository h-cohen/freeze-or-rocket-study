"""Item 5 check (user comment, 2026-11-13): false-positive rate of the primary test under a true
G_cond of zero. 96 datasets, 4 encoders (the primary family), sign-flip test (two-sided) + Holm,
alpha = 0.05. Per-dataset G_cond drawn with mean exactly 0 from: normal, Student t(3), and a skewed
centred lognormal (sign-flip assumes symmetry; the skewed case shows the cost of violating it).
Encoders are correlated through a shared per-dataset component (rho = 0.5). 2,000 simulations,
5,000 flips per test (same estimator as the 100,000-flip production test, cheaper)."""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import ROOT  # noqa: E402


def draw(kind, rng, size):
    if kind == "normal":
        return rng.normal(size=size)
    if kind == "t3":
        return rng.standard_t(3, size=size)
    z = rng.lognormal(0, 1, size=size)
    return z - np.exp(0.5)  # population mean 0, right-skewed


def main(n_sim=2000, n_ds=96, n_enc=4, flips=5000, rho=0.5):
    out = {}
    for kind in ("normal", "t3", "skewed"):
        rng = np.random.default_rng(1)
        any_rej, per_test = 0, 0
        for _ in range(n_sim):
            shared = draw(kind, rng, (n_ds, 1))
            own = draw(kind, rng, (n_ds, n_enc))
            G = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own        # (datasets, encoders), mean 0
            p = np.array([M.signflip_test(G[:, j], flips, seed=int(rng.integers(1 << 31))) for j in range(n_enc)])
            per_test += int((p < 0.05).sum())
            any_rej += int((M.holm(p) < 0.05).any())
        out[kind] = dict(per_test_rejection_rate_uncorrected=per_test / (n_sim * n_enc),
                         familywise_rate_holm=any_rej / n_sim, n_sim=n_sim)
        print(kind, out[kind], flush=True)
    (ROOT / "results" / "sim_fpr.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
