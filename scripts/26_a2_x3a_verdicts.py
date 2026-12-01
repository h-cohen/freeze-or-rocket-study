# Steering 2026-11-19 item 1: X3a verdict columns + mean w (not in x3a_perchannel_minirocket.csv),
# using the 20_a2_stats.py functions unchanged, with X3A as the fused root.
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a2", ROOT / "scripts/20_a2_stats.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)
M = A.M
summ_pc = {"capture24": True, "hhar": True, "pamap2": True}
ctrl = pd.read_csv(ROOT / "results/a2/controls.csv")
pc = {r.dataset: bool(r.detected) for r in ctrl[ctrl.quantity == "B(hydra)"].itertuples()}
AUD0 = A.AUD
def mw(ds, block):
    A.AUD = A.X3A
    try: return A.mean_w(ds, block)
    finally: A.AUD = AUD0
rows = []
for ds in A.NEW_DATASETS:
    sc = A.Scorer(ds)
    for fam in A.ALL_ENC:
        try:
            q = A.encoder_quantities(sc, fam, base_root=A.X3A, fused_root=A.X3A, base_block="R_perchannel")
        except KeyError:
            continue
        r = A.report_rows(ds, fam, q, group="primary" if fam in A.ENCODERS else "new",
                          mean_w_pre=mw(ds, f"{fam}__pre"), mean_w_twin=np.mean([mw(ds, f"{fam}__{t}") for t in A.TWINS]))
        bs = q["G_cond"].bs
        r["p_boot_G_cond"] = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        rows.append(r)
rep = pd.DataFrame(rows)
for grp in ("primary", "new"):
    m = rep.group == grp
    rep.loc[m, "p_holm_G_cond"] = M.holm(rep.loc[m, "p_boot_G_cond"].values)
rep["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                   r.p_holm_G_cond, pc[r.dataset]) for r in rep.itertuples()]
a = rep.p_holm_G_cond < 0.05
b = (rep.G_cond_bca_lo95 > 0) | (rep.G_cond_bca_hi95 < 0)
rep["verdict_A17_2"] = [v if (x == y or v not in ("adds beyond MiniRocket", "does not add")) else "inconclusive (test-sensitive)"
                        for v, x, y in zip(rep.verdict_prereg, a, b)]
out = Path(sys.argv[1]); rep.to_csv(out, index=False); print(len(rep), "rows ->", out)
