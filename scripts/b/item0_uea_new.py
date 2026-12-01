"""Item 0 (EXPLORATORY / descriptive, DEVIATIONS X11): Chronos-2, TimesFM-2.5, Toto (pretrained + 5 twins) on the
20 UEA datasets under the Track U protocol (results/audit/<UEA>__f0, linear probe, learned w; accuracy x 100;
dataset = unit). Holm over the 3 new encoders. Every budget present; n = 5 is the reference setting.
Also: B(E_pre) and B(E_twin) at w = 0.5, H2/H3-style contrasts (descriptive), EigenWorms alone.
Output: results/uea_new/{section6_n5.csv, verdicts_all_budgets.csv, contrasts_n5.csv, per_dataset_n5.csv,
eigenworms_n5.csv}
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b"))
import bstats as BS  # noqa: E402

M, U, S = BS.M, BS.U, BS.S
NEW = ["chronos2", "timesfm", "toto"]
OUT = ROOT / "results" / "uea_new"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, names = U.load()
    lin, w05 = U.pdf_for(df, "linear"), U.pdf_for(df, "linear_w05")
    budgets = [b for b in ["1", "5", "10", "20", "all"] if (lin.n == b).any()]
    _, pc = S.validity(lin, [b for b in budgets if b != "20"])
    allb = []
    for b in budgets:
        t = BS.report(lin, b, NEW, pc.get(b, pc.get("5")))
        t["n"] = b
        allb.append(t)
    allb = pd.concat(allb, ignore_index=True); allb["label"] = "EXPLORATORY item 0"
    allb.to_csv(OUT / "verdicts_all_budgets.csv", index=False)
    t5 = allb[allb.n == "5"]
    t5.to_csv(OUT / "section6_n5.csv", index=False)
    Bh = S.block_B(lin, "5", "hydra").B
    rows = []
    for fam in NEW:
        q = S.quantities(lin, "5", fam)
        q05 = S.quantities(w05, "5", fam)
        for name, d in (("B(Hydra) - B(E_pre)", (Bh[q.index] - q.B_pre).dropna()),
                        ("acc(R+E_pre) - acc(E_pre)", q.fused_pre - q.alone_pre),
                        ("G_cond(w=0.5) - G_cond(learned)", (q05.G_cond - q.G_cond).dropna()),
                        ("B(E_twin) at w=0.5", q05.B_rand),
                        ("B(E_pre) at w=0.5", q05.B_pre)):
            rows.append(U.ci(d, encoder=fam, contrast=name, p_two_sided=M.signflip_test(d.values, 100000, seed=0)))
    c = pd.DataFrame(rows)
    c["p_holm_3"] = c.groupby("contrast").p_two_sided.transform(lambda p: M.holm(p.values))
    c["label"] = "EXPLORATORY item 0"
    c.to_csv(OUT / "contrasts_n5.csv", index=False)
    pd.concat([S.quantities(lin, "5", f).assign(encoder=f) for f in NEW]).to_csv(OUT / "per_dataset_n5.csv")
    ew = [dict(encoder=f, **S.quantities(lin, "5", f).loc["EigenWorms"].to_dict()) for f in NEW
          if "EigenWorms" in S.quantities(lin, "5", f).index]
    pd.DataFrame(ew).to_csv(OUT / "eigenworms_n5.csv", index=False)
    print(BS.fmt(t5, ["acc_E_pre", "B_pre", "B_twin", "G_cond"]).to_string(index=False))
    print(allb[["encoder", "n", "acc_R", "acc_E_pre", "G_cond", "p_G_cond", "p_G_cond_holm", "verdict_prereg",
                "verdict_A17_2"]].round(3).to_string(index=False))
    print(c[["encoder", "contrast", "mean", "lo95", "hi95", "bca_lo95", "bca_hi95", "p_two_sided", "p_holm_3"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
