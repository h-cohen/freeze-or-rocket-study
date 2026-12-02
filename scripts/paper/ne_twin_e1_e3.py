"""EXPLORATORY (NE, deviation note reports/new/XE_deviation.md). No new inference; reads committed per-dataset files.

E1: w=0.5 sensitivity (SE2) per-dataset B(E_pre), B(E_twin), G_cond with 95% bootstrap CIs (percentile + BCa),
    96 UCR dev datasets, n=5, linear probe, from results/freeze_or_rocket (probe linear_w05 fused + linear R).
E3: fixed-w refits in results/k2 (already contain every twin block of MOMENT/Chronos at every W_GRID weight,
    incl. w=0.90, 5 seeds). B(E_pre), B(E_twin), G_cond vs w, 96 UCR dev datasets.
Outputs results/new/twin/e1_w05_intervals.csv, e3_w090_twins.csv, e3_curve_by_w.csv, e3_per_dataset_w090.csv,
        e3_check_k2_vs_se2.csv
"""
import sys
from importlib import import_module
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M
OUT = ROOT / "results" / "new" / "twin"; OUT.mkdir(parents=True, exist_ok=True)
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TW = [0, 7, 42, 123, 2026]
HELD = set()  # held-out names asserted absent below
ph = (ROOT / "scripts/paper/phase2_h.py").read_text()

def ci(x, **kw):
    x = np.asarray(x, float)
    r = M.mean_ci(x, n_boot=10000, seed=0)
    lo, hi = M.bca_ci(x, n_boot=10000, seed=20261111)
    return dict(**kw, mean=r["mean"], lo95=r["lo95"], hi95=r["hi95"], bca_lo95=lo, bca_hi95=hi, n_datasets=len(x))

def check_not_held(names):
    import re
    held = set(re.findall(r'"([^"]+)"', ph[ph.index("HELDOUT_H ="):ph.index("READOUT =")]))
    bad = set(names) & held
    assert not bad, bad

# ---------------- E1
S3 = import_module("03_stats")
st = S3.load_all()
A = st[(st.track == "A") & (st.n == "5")]
base = A[A.probe == "linear"]
w05 = A[A.probe == "linear_w05"].copy(); w05["probe"] = "linear"
se2 = pd.concat([base[base.arm.isin(["R", "alone"])], w05], ignore_index=True)
pdf = S3.per_dataset(se2, "linear")
rows, per = [], []
for fam in ENC:
    q = S3.quantities(pdf, "5", fam)
    check_not_held(q.index)
    assert len(q) == 96, len(q)
    for k, lab in [("B_pre", "B(E_pre)"), ("B_rand", "B(E_twin)"), ("G_cond", "G_cond")]:
        rows.append(ci(q[k], encoder=fam, quantity=lab, w=0.5))
    per.append(q[["B_pre", "B_rand", "G_cond"]].assign(encoder=fam))
e1 = pd.DataFrame(rows)
e1.to_csv(OUT / "e1_w05_intervals.csv", index=False)
sens = pd.read_csv(ROOT / "results/sensitivity.csv"); sens = sens[sens.se == "SE2 fixed w = 0.5"].set_index("encoder")
chk = []
for fam in ENC:
    for k, c in [("B(E_pre)", "B_pre"), ("B(E_twin)", "B_rand"), ("G_cond", "G_cond")]:
        m = e1[(e1.encoder == fam) & (e1.quantity == k)].iloc[0]
        chk.append(dict(encoder=fam, quantity=k, recomputed=m["mean"], sensitivity_csv=sens.loc[fam, c], diff=m["mean"] - sens.loc[fam, c]))
    chk.append(dict(encoder=fam, quantity="G_cond_lo95", recomputed=e1[(e1.encoder == fam) & (e1.quantity == "G_cond")].lo95.iloc[0],
                    sensitivity_csv=sens.loc[fam, "G_cond_lo95"], diff=np.nan))
pd.DataFrame(chk).assign(diff=lambda d: d.recomputed - d.sensitivity_csv).to_csv(OUT / "e1_check_vs_sensitivity.csv", index=False)
pd.concat(per).to_csv(OUT / "e1_per_dataset_w05.csv")

# ---------------- E3 from K2
frames = []
for f in sorted((ROOT / "results/k2").glob("*__f0.csv")):
    d = pd.read_csv(f); d = d[(d.probe == "linear") & (d.n.astype(str) == "5")]
    frames.append(d)
K = pd.concat(frames, ignore_index=True)
assert K.dataset.nunique() == 96
check_not_held(K.dataset.unique())
R = K[K.arm == "R"].groupby("dataset").acc.mean() * 100
F = K[K.arm == "fused"].groupby(["block", "fixed_w", "dataset"]).acc.mean().mul(100)
def Bblock(b, w): return F.loc[(b, w)] - R
curve, w090, perds = [], [], []
for fam in ["moment", "chronos", "mantis", "mantis_plus", "mantis_v2"]:
    for w in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        Bp = Bblock(f"{fam}__pre", w)
        Bt_seeds = pd.concat([Bblock(f"{fam}__twin{t}", w) for t in TW], axis=1); Bt_seeds.columns = TW
        Bt = Bt_seeds.mean(1); G = Bp - Bt
        curve.append(dict(encoder=fam, w=w, B_pre=Bp.mean(), B_twin=Bt.mean(), G_cond=G.mean(),
                          B_twin_seed_min=Bt_seeds.mean().min(), B_twin_seed_max=Bt_seeds.mean().max()))
        if w == 0.9:
            for k, x in [("B(E_pre)", Bp), ("B(E_twin)", Bt), ("G_cond", G)]:
                w090.append(ci(x, encoder=fam, quantity=k, w=0.9))
            for t in TW:
                w090.append(ci(Bt_seeds[t], encoder=fam, quantity=f"B(twin seed {t})", w=0.9))
            perds.append(pd.DataFrame(dict(B_pre=Bp, B_twin=Bt, G_cond=G, encoder=fam)))
pd.DataFrame(curve).to_csv(OUT / "e3_curve_by_w.csv", index=False)
pd.DataFrame(w090).to_csv(OUT / "e3_w090_twins.csv", index=False)
pd.concat(perds).to_csv(OUT / "e3_per_dataset_w090.csv")
# consistency: K2 at w=0.5 vs SE2 (alpha by LOO in both)
c = pd.DataFrame(curve); c = c[c.w == 0.5].set_index("encoder")
pd.DataFrame(dict(k2_B_twin_w05=c.B_twin, se2_B_twin=sens.B_rand, k2_G_cond_w05=c.G_cond, se2_G_cond=sens.G_cond)).to_csv(OUT / "e3_check_k2_vs_se2.csv")
pd.set_option("display.width", 250)
print(e1.round(3).to_string()); print(pd.DataFrame(curve).round(3).to_string())
print(pd.read_csv(OUT / "e3_check_k2_vs_se2.csv").round(3)); print(pd.read_csv(OUT/"e1_check_vs_sensitivity.csv").round(4).to_string())
