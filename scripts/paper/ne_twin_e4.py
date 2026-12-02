"""EXPLORATORY (NE/E4). Twin degradation on UEA (20 datasets, Track U) and MONSTER (22 datasets, Track M) development
runs: B(E_pre), B(E_twin), G_cond at learned w and at fixed w=0.5, n=5, linear probe, 95% percentile/BCa bootstrap.
Reads results/freeze_or_rocket only (held-out collections H, H2, W are not touched; asserted by dataset names).
Output results/new/twin/e4_uea_monster_twin.csv, e4_check_committed.csv"""
import sys, re
from importlib import import_module
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
S = import_module("03_stats"); U = import_module("17_uea_stats"); A4 = import_module("24_a4_stats")
ph = (ROOT / "scripts/paper/phase2_h.py").read_text()
held = set(re.findall(r'"([^"]+)"', ph[ph.index("HELDOUT_H ="):ph.index("READOUT =")]))
ENC = S.ENC; rows = []
for coll, loader, tag in [("UEA", U.load, "U"), ("MONSTER", A4.load, "M")]:
    df, names = loader()
    assert not (set(names) & held) and not (set(df.dataset) & held)
    lin, w05 = U.pdf_for(df, "linear"), U.pdf_for(df, "linear_w05")
    done = A4.complete(lin, ENC) if coll == "MONSTER" else sorted(names)
    for wl, p in [("learned", lin), ("0.5", w05)]:
        for fam in ENC:
            q = S.quantities(p[p.dataset.isin(done)], "5", fam)
            for k, lab in [("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)"), ("G_cond", "G_cond")]:
                rows.append(U.ci(q[k], collection=coll, w=wl, encoder=fam, quantity=lab, frac_datasets_twin_below0=float((q.B_rand < 0).mean())))
res = pd.DataFrame(rows); res.to_csv(ROOT / "results/new/twin/e4_uea_monster_twin.csv", index=False)
# check vs committed
u = pd.read_csv(ROOT / "results/uea/section6_n5.csv").set_index("encoder")
a = pd.read_csv(ROOT / "results/a4/per_encoder.csv"); a = a[(a.n == 5)].set_index("encoder")
ck = []
for coll, c in [("UEA", u), ("MONSTER", a)]:
    for fam in ENC:
        for lab, col in [("B(E_pre)", "B_pre"), ("B(E_twin)", "B_twin"), ("G_cond", "G_cond")]:
            m = res[(res.collection == coll) & (res.w == "learned") & (res.encoder == fam) & (res.quantity == lab)]["mean"].iloc[0]
            ck.append(dict(collection=coll, encoder=fam, quantity=lab, recomputed=m, committed=c.loc[fam, col], diff=m - c.loc[fam, col]))
ck = pd.DataFrame(ck); ck.to_csv(ROOT / "results/new/twin/e4_check_committed.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(2).drop(columns=["lo90", "hi90"]).to_string()); print("max |diff|", ck["diff"].abs().max())
