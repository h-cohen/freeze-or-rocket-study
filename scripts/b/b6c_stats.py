"""B6c (EXPLORATORY, DEVIATIONS X16): T12 (in-house in-house encoder from ../decomp) + 5 twins, outside the primary
family (raw p, no Holm). UCR units that have a T12 checkpoint (Track A, accuracy, dataset = unit) and the wearables
with a checkpoint for every fold (Track B, pooled macro-F1, subject bootstrap).  -> results/b6/b6c_trackA.csv,
b6c_trackB.csv"""
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/b"))
import bstats as BS  # noqa: E402
from freeze_or_rocket.units import trackb_unit_keys  # noqa: E402

S = BS.S
R6 = ROOT / "results" / "b6c"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
df = BS.load_dir(R6)
a = df[df.track == "A"]
pdf = S.per_dataset(a)
pc = BS.block_B(pdf, "5", "planted__g1")
t = BS.report(pdf, "5", ["t12"], bool(pc["p"] < .05 and pc["B"] > 0))
t["family"] = "outside primary family (uncorrected)"; t["hydra_B"] = BS.block_B(pdf, "5", "hydra")["B"]
t["planted1_B"] = pc["B"]; t["label"] = "EXPLORATORY B6c"
t.to_csv(ROOT / "results" / "b6" / "b6c_trackA.csv", index=False)
print(BS.fmt(t, ["acc_E_pre", "B_pre", "B_twin", "G_cond"]).to_string(index=False))
print(t[["n_datasets", "acc_R", "p_G_cond", "verdict_prereg", "verdict_A17_2", "hydra_B", "planted1_B"]].round(3).to_string(index=False))
A2 = import_module("20_a2_stats")
rows = []
for ds in ("uci_har", "mhealth", "harth", "wisdm"):
    keys = trackb_unit_keys((ds,))
    if not all((R6 / f"{d}__f{f}" / "t12__twin2026.csv").exists() for d, f in keys):
        print(ds, "skipped: T12 checkpoint not available for every fold"); continue
    sc = A2.Scorer(ds)
    rows.append(BS.tb_row(ds, "t12", BS.tb_quantities(sc, R6, "t12")))
if rows:
    tb = pd.DataFrame(rows)
    tb["p_holm_G_cond"] = tb.p_G_cond  # outside the family: uncorrected
    tb = BS.tb_verdicts(tb).assign(p_holm_G_cond=lambda x: x.p_G_cond, label="EXPLORATORY B6c (uncorrected)")
    tb.to_csv(ROOT / "results" / "b6" / "b6c_trackB.csv", index=False)
    print(tb[["dataset", "acc_R", "acc_E_pre", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_twin", "G_cond", "G_cond_lo95",
              "G_cond_hi95", "G_cond_bca_lo95", "G_cond_bca_hi95", "p_G_cond", "verdict_prereg", "verdict_A17_2"]]
          .round(2).to_string(index=False))
