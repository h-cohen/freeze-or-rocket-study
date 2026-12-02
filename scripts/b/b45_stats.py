"""B4 / B5 / B6c (EXPLORATORY) summaries. Score: accuracy x 100 (Track A), dataset = unit, n = 5, linear probe.

b4:  for each primary encoder, three twin controls side by side: default (twin<s>, results/audit), perm<s> (B4a)
     and rescale<s> (B4b) (results/b4). acc(E) of each control, B(E) and G_cond = acc(R+E_pre) - acc(R+E_ctrl).
     Holm over the 5 encoders within each control.  -> results/b4/b4_table.csv
b5:  layer-k blocks (results/b5), pre vs same-layer twins, UCR (Track A) and Track B (pooled macro-F1, 2,000
     subject resamples, scorer of 20_a2_stats).  -> results/b5/b5_trackA.csv, b5_trackB.csv
b6c: T12 (results/b6c), outside the family (uncorrected).  -> results/b6/b6c_table.csv
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts/b"))
import bstats as BS  # noqa: E402
from freeze_or_rocket.pipeline import TWIN_SEEDS  # noqa: E402
from freeze_or_rocket.units import all_unit_keys  # noqa: E402

S = BS.S
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
LAYER = {"mantis": 2, "mantis_plus": 1, "mantis_v2": 2, "moment": 11, "chronos": 11}
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def ucr(df):
    names = [k[0] for k in all_unit_keys("A")]
    return df[(df.track == "A") & df.dataset.isin(names)]


def pc_trackA(lin):
    _, pc = S.validity(lin, ["5"])
    return bool(pc["5"])


def b4():
    base = ucr(S.load_all("*__f0"))
    base = base[(base.probe == "linear") & (base.n == "5")]
    new = ucr(BS.load_dir(ROOT / "results" / "b4"))
    new = new[new.block != "R"]
    lin = S.per_dataset(pd.concat([base, new], ignore_index=True))
    pc = pc_trackA(lin)
    out = []
    for lab, tw in (("default", [f"twin{s}" for s in TWIN_SEEDS]), ("perm (B4a)", [f"perm{s}" for s in TWIN_SEEDS]),
                    ("rescale (B4b)", [f"rescale{s}" for s in TWIN_SEEDS])):
        out.append(BS.report(lin, "5", ENC, pc, twins=tw, label=lab))
    t = pd.concat(out, ignore_index=True)
    t["label"] = "EXPLORATORY B4"; t["positive_control_detected"] = pc
    t.to_csv(ROOT / "results" / "b4" / "b4_table.csv", index=False)
    print(BS.fmt(t, ["acc_E_twin", "B_twin", "G_cond"]).to_string(index=False))
    print(t[["encoder", "twins", "acc_E_pre", "B_pre", "p_G_cond", "p_G_cond_holm", "verdict_prereg", "verdict_A17_2"]]
          .round(4).to_string(index=False))


def rename_layer(df):
    """<fam>__L<k>pre -> <fam>__pre, <fam>__L<k>twin<s> -> <fam>__twin<s> (only the fixed layer)."""
    keep = df.block == "R"
    for f, k in LAYER.items():
        m = df.family.eq(f) & df.variant.str.startswith(f"L{k}")
        df.loc[m, "variant"] = df.loc[m, "variant"].str.replace(f"L{k}", "", regex=False)
        df.loc[m, "block"] = f + "__" + df.loc[m, "variant"]
        keep |= m
    return df[keep]


def b5():
    d = rename_layer(BS.load_dir(ROOT / "results" / "b5"))
    a = ucr(d)
    lin = S.per_dataset(a)
    base = ucr(S.load_all("*__f0")); base = base[(base.probe == "linear") & (base.n == "5") & ~base.block.str.contains("__")]
    base = pd.concat([base, base.iloc[:0]])
    pc = pc_trackA(S.per_dataset(pd.concat([base, ucr(S.load_all("*__f0")).query("probe == 'linear' and n == '5' and block.str.startswith('planted')", engine="python")])))
    t = BS.report(lin, "5", ENC, pc, label="layer")
    t["layer"] = t.encoder.map(LAYER); t["label"] = "EXPLORATORY B5"
    t.to_csv(ROOT / "results" / "b5" / "b5_trackA.csv", index=False)
    print(BS.fmt(t, ["acc_E_pre", "B_pre", "B_twin", "G_cond"]).to_string(index=False))
    print(t[["encoder", "layer", "p_G_cond", "p_G_cond_holm", "verdict_prereg", "verdict_A17_2"]].to_string(index=False))
    b = d[d.track == "B"]
    if len(b):  # rename_layer only affects CSV rows; Track B scores come from the preds files
        A2 = import_module("20_a2_stats")
        print(trackB_table(b, A2))


def trackB_table(b, A2):
    """Track B (four original wearables): pooled macro-F1, subject bootstrap 2,000 (seed 0), percentile and BCa;
    Holm over 5 encoders x 4 datasets; both verdict columns.  -> results/b5/b5_trackB.csv"""
    rows = []
    for ds in ("uci_har", "mhealth", "harth", "wisdm"):
        sc = A2.Scorer(ds)
        for fam in ENC:
            k = LAYER[fam]
            q = BS.tb_quantities(sc, ROOT / "results" / "b5", fam, pre=f"L{k}pre",
                                 twins=[f"L{k}twin{s}" for s in TWIN_SEEDS])
            rows.append(BS.tb_row(ds, fam, q, layer=k))
    t = BS.tb_verdicts(pd.DataFrame(rows))
    t["label"] = "EXPLORATORY B5"
    t.to_csv(ROOT / "results" / "b5" / "b5_trackB.csv", index=False)
    return t[["dataset", "encoder", "acc_R", "acc_E_pre", "B_pre", "B_pre_lo95", "B_pre_hi95", "B_twin",
              "G_cond", "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95", "G_cond_bca_hi95", "p_holm_G_cond",
              "verdict_prereg", "verdict_A17_2"]].round(2).to_string(index=False)


if __name__ == "__main__":
    {"b4": b4, "b5": b5}[sys.argv[1]]()
