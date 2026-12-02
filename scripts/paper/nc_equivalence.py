"""NC (EXPLORATORY, not confirmatory; deviation note reports/new/XB_deviation.md): bounded-gain / equivalence
analysis on the 96 UCR development datasets, n = 5. Existing per-dataset B only; nothing is fitted or embedded.

Per encoder and setting, H0: mean B >= Delta (Delta in DELTAS points) vs H1: mean B < Delta.
  p      one-sided sign-flip on (Delta - d), 100,000 flips (same flips/convention as scripts/17_uea_stats.one_sided_p).
  Holm   across the five encoders, per Delta and setting (Hydra is a positive-control reference, outside the family).
  upper  upper end of the two-sided BCa interval at the Holm level 1 - 0.05/(5 - rank + 1) (rank by ascending p;
         10,000 resamples, seed 20261111; the phase2_h.py / addendum 3 section 5 convention). "Shown below Delta"
         if Holm p < 0.05 and that upper end < Delta.
  smallest Delta: smallest grid value (step 0.01 points, 0.01..3.00) at which the encoder is shown below Delta
         under both the Holm sign-flip rule and the Holm-level BCa rule (columns reported separately).
Settings: protocol_default / protocol_chosen (P2 cells at the P3 frozen weight, results/phase0/p2/p2_cells_*.csv,
pre variant) and learned_w (secondary probe, results/stats/per_dataset_trackA_n5.csv). Hydra: results/n/units at
the P3 frozen weight 0.5 (protocol_default only). Held-out H/H2/W are never read.
Output: results/new/equivalence/nc_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402

OUT = ROOT / "results" / "new" / "equivalence"
ENC = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
DELTAS = (0.5, 0.75, 1.0)
GRID = np.round(np.arange(0.01, 3.0001, 0.01), 2)
NF, NBOOT, SEED, ALPHA = 100000, 10000, 20261111, 0.05


_FLIPS = {}
_CACHE = {}


def _flip_stats(d):
    """(mean of flips, mean of flips * d) per permutation; flips are the fixed seed-0 stream (len(d) columns)."""
    n = len(d)
    if n not in _FLIPS:
        rng = np.random.default_rng(0)
        _FLIPS[n] = np.vstack([rng.choice([-1.0, 1.0], size=(10000, n)) for _ in range(NF // 10000)])
    s = _FLIPS[n]
    return s.mean(1), (s @ np.asarray(d, np.float64)) / n


def p_below(d, delta):
    """One-sided sign-flip p for H0: mean(d) >= delta, on x = delta - d (H1: mean(x) > 0); same flips for all calls.
    mean(s*x) = delta*mean(s) - mean(s*d), so the flip statistics are computed once per series."""
    key = np.asarray(d, np.float64).tobytes()
    if key not in _CACHE:
        _CACHE[key] = _flip_stats(d)
    a, b = _CACHE[key]
    obs = delta - float(np.mean(d))
    return (int(((delta * a - b) >= obs - 1e-12).sum()) + 1) / (NF + 1)


def holm_levels(p):
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p), int)
    rank[order] = np.arange(1, len(p) + 1)
    return rank


def load_settings():
    chosen = pd.read_csv(ROOT / "results/phase0/p2/p2_choice.csv").set_index("family").chosen_cell
    S = {"protocol_default": {}, "protocol_chosen": {}, "learned_w": {}}
    ta = pd.read_csv(ROOT / "results/stats/per_dataset_trackA_n5.csv")
    ds = None
    for fam in ENC:
        c = pd.read_csv(ROOT / f"results/phase0/p2/p2_cells_{fam}.csv")
        c = c[(c.variant == "pre") & (c.seed == -1)].pivot(index="dataset", columns="cell", values="B_points")
        ds = list(c.index) if ds is None else ds
        assert list(c.index) == ds and len(ds) == 96
        S["protocol_default"][fam] = c["default"].values
        S["protocol_chosen"][fam] = c[chosen[fam]].values
        t = ta[ta.encoder == fam].set_index("dataset").B_pre
        S["learned_w"][fam] = t.reindex(ds).values
        assert np.isfinite(S["learned_w"][fam]).all(), fam
    # Hydra positive control at the frozen weight
    w = float(pd.read_csv(ROOT / "results/phase0/p3/p3_frozen_weights.csv").set_index("family").loc["hydra", "w_frozen"])
    hb = []
    for d in ds:
        u = pd.read_csv(ROOT / "results/n/units" / f"{d}__f0.csv")
        u = u[(u.probe == "linear") & (u.n.astype(str) == "5")]
        r = u[u.arm == "R"].acc.mean()
        f = u[(u.arm == "fused") & (u.block == "hydra") & np.isclose(pd.to_numeric(u.fixed_w), w)].acc.mean()
        hb.append(100.0 * (f - r))
    return S, np.array(hb), w, ds


def analyse(setting, B, hyd=None):
    m = len(ENC)
    # BCa upper end per encoder per Holm level (independent of Delta)
    ub = {(f, k): M.bca_ci(B[f], NBOOT, SEED, 1 - ALPHA / (m - k + 1))[1] for f in ENC for k in range(1, m + 1)}
    mean = {f: float(np.mean(B[f])) for f in ENC}
    rows, scan = [], []
    smallest = {f: dict(sf=np.nan, bca=np.nan, both=np.nan) for f in ENC}
    for D in GRID:
        p = np.array([p_below(B[f], D) for f in ENC])
        ph = M.holm(p)
        rk = holm_levels(p)
        for i, f in enumerate(ENC):
            u = ub[(f, int(rk[i]))]
            sf, bc = ph[i] < ALPHA, u < D
            if sf and np.isnan(smallest[f]["sf"]): smallest[f]["sf"] = D
            if bc and np.isnan(smallest[f]["bca"]): smallest[f]["bca"] = D
            if sf and bc and np.isnan(smallest[f]["both"]): smallest[f]["both"] = D
            if np.isclose(D, DELTAS).any():
                rows.append(dict(setting=setting, encoder=f, delta_points=float(D), mean_B=mean[f], p_one_sided=p[i],
                                 p_holm=ph[i], holm_rank=int(rk[i]), holm_level=1 - ALPHA / (m - int(rk[i]) + 1),
                                 bca_upper_holm=u, shown_below_signflip=bool(sf), shown_below_bca=bool(bc),
                                 shown_below_both=bool(sf and bc), label="EXPLORATORY NC [derived here]"))
    if hyd is not None:
        lo, hi = M.bca_ci(hyd, NBOOT, SEED, 0.95)
        for D in DELTAS:
            rows.append(dict(setting=setting, encoder="hydra (positive control)", delta_points=D, mean_B=float(hyd.mean()),
                             p_one_sided=p_below(hyd, D), p_holm=np.nan, holm_rank=np.nan, holm_level=0.95,
                             bca_upper_holm=hi, shown_below_signflip=False, shown_below_bca=bool(hi < D),
                             shown_below_both=False,
                             label="EXPLORATORY NC [derived here]; reference only, unadjusted, 95% BCa"))
    sm = [dict(setting=setting, encoder=f, mean_B=mean[f], smallest_delta_signflip_holm=smallest[f]["sf"],
               smallest_delta_bca_holm=smallest[f]["bca"], smallest_delta_both=smallest[f]["both"],
               grid="0.01..3.00 step 0.01 (NaN = not shown below 3.00)", label="EXPLORATORY NC [derived here]")
          for f in ENC]
    return rows, sm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S, hyd, w, ds = load_settings()
    allr, alls = [], []
    for st in S:
        r, s = analyse(st, S[st], hyd if st == "protocol_default" else None)
        allr += r; alls += s
    pd.DataFrame(S["protocol_default"] | {}, index=ds).assign(hydra=hyd).rename_axis("dataset").to_csv(OUT / "nc_per_dataset_B_default.csv")
    pd.DataFrame(S["protocol_chosen"], index=ds).rename_axis("dataset").to_csv(OUT / "nc_per_dataset_B_chosen.csv")
    lo, hi = M.bca_ci(hyd, NBOOT, SEED, 0.95)
    pd.DataFrame([dict(reference="hydra (positive control), w=%.2f, protocol_default" % w, mean_B=float(hyd.mean()),
                       bca_lo95=lo, bca_hi95=hi, p_two_sided_signflip=M.signflip_test(hyd, NF, 0),
                       label="EXPLORATORY NC [derived here]")]).to_csv(OUT / "nc_hydra_reference.csv", index=False)
    R = pd.DataFrame(allr); R.to_csv(OUT / "nc_tests.csv", index=False)
    SM = pd.DataFrame(alls); SM.to_csv(OUT / "nc_smallest_delta.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"hydra w={w}, mean B={hyd.mean():.4f}")
    print(R.round(4).drop(columns="label").to_string()); print(SM.round(3).drop(columns=["label", "grid"]).to_string())


if __name__ == "__main__":
    main()
