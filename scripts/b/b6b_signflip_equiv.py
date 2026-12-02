"""B6b (EXPLORATORY, DEVIATIONS X11+): two-sided sign-flip test of mean B(E_pre) = 0 on the 96 UCR datasets
(Track A, n = 5, linear probe, learned w), Holm over the five primary encoders, and an equivalence test
(TOST) at +/-1 point. Uses existing results only (results/audit). No new score is computed.

TOST: H0- mean <= -1 vs mean > -1 (one-sided sign-flip on d + 1), H0+ mean >= +1 vs mean < +1 (on 1 - d);
p_equiv = max of the two, Holm over the five encoders. Equivalent at 5% <=> the 90% interval in (-1, 1).
Output: results/b6/b6b_signflip_equiv.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.units import all_unit_keys  # noqa: E402

S = import_module("03_stats")
U = import_module("17_uea_stats")
OUT = ROOT / "results" / "b6"


def main():
    names = [k[0] for k in all_unit_keys("A")]
    df = S.load_all("*__f0")
    df = df[(df.track == "A") & df.dataset.isin(names)]
    pdf = S.per_dataset(df)
    rows = []
    for fam in S.ENC:
        q = S.quantities(pdf, "5", fam)
        d = q.B_pre.values
        c = M.mean_ci(d)
        b = M.bca_ci(d, 10000, seed=20261111)
        b90 = M.bca_ci(d, 10000, seed=20261111, level=0.90)
        rows.append(dict(encoder=fam, n_datasets=len(d), B_pre=d.mean(), lo95=c["lo95"], hi95=c["hi95"],
                         lo90=c["lo90"], hi90=c["hi90"], bca_lo95=b[0], bca_hi95=b[1], bca_lo90=b90[0],
                         bca_hi90=b90[1], p_two_sided=M.signflip_test(d, 100000, seed=0),
                         p_tost_lower=U.one_sided_p(d + 1.0), p_tost_upper=U.one_sided_p(1.0 - d)))
    out = pd.DataFrame(rows)
    out["p_two_sided_holm"] = M.holm(out.p_two_sided.values)
    out["p_equiv"] = out[["p_tost_lower", "p_tost_upper"]].max(1)
    out["p_equiv_holm"] = M.holm(out.p_equiv.values)
    out["verdict_signflip"] = np.where(out.p_two_sided_holm < .05, np.where(out.B_pre > 0, "B>0", "B<0"), "not rejected")
    out["verdict_bca"] = np.where(out.bca_lo95 > 0, "B>0", np.where(out.bca_hi95 < 0, "B<0", "not rejected"))
    out["equiv_signflip"] = out.p_equiv_holm < .05
    out["equiv_bca90"] = (out.bca_lo90 > -1) & (out.bca_hi90 < 1)
    out["label"] = "EXPLORATORY B6b"
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "b6b_signflip_equiv.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
