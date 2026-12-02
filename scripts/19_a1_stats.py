"""PREREG-ADDENDUM-2 A1 (recent encoders) on the primary data: the 96 UCR audit-set datasets.

Reads results/audit/<UCR dataset>__f0/*.csv (Track A); writes results/a1/*.csv and results/a1/summary.json.
Score: accuracy x 100. Unit of inference: dataset (96). Primary: n = 5, linear probe, learned w.
  N1  S.primary verdicts (preregistered sign-flip + A17.2 column), Holm over the 3 new encoders only.
  N2  mean B(Hydra) - B(E_pre) > 0, one-sided sign-flip (100,000 flips), Holm over 3.
  N3  mean acc(R + E_pre) - acc(E_pre) > 0, one-sided, Holm over 3.
  N4  mean G_cond(w = 0.5) - G_cond(learned w) > 0, one-sided, Holm over 3.
  B(E_twin) at w = 0.5: descriptive (no test).
  A5 reporting list per encoder at every budget (n = 5 primary; 1, 10, 20, all descriptive), controls
  (B of Hydra, QUANT, MR-Hydra, planted curve, positive control) recomputed from the existing UCR results,
  chance level per dataset, embedding time per encoder, twin acceptance (scripts/19_a1_twin_acceptance.py).
Intervals: percentile bootstrap (10,000 resamples, seed 0) and BCa (10,000, seed 20261111), as 17_uea_stats.
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from freeze_or_rocket import metrics as M  # noqa: E402
from freeze_or_rocket.common import config_hash, git_commit  # noqa: E402
from freeze_or_rocket.pipeline import NEW_ENCODERS  # noqa: E402
from freeze_or_rocket.units import all_unit_keys, get_unit  # noqa: E402

S = import_module("03_stats")
U = import_module("17_uea_stats")
NEW = list(NEW_ENCODERS)
S.ENC = NEW            # S.primary applies Holm over S.ENC: here the 3 new encoders only (A1 family)
OUT = ROOT / "results" / "a1"
one_sided_p, ci = U.one_sided_p, U.ci
BUDGETS = ["1", "5", "10", "20", "all"]


def load():
    names = [k[0] for k in all_unit_keys("A")]
    df = S.load_all("*__f0")
    df = df[(df.track == "A") & df.dataset.isin(names)].copy()
    return df, names


def report_row(lin, n, fam, prim):
    q = S.quantities(lin, n, fam)
    r = dict(encoder=fam, n=n, n_datasets=len(q), acc_R=q.R.mean(), acc_E_pre=q.alone_pre.mean(),
             acc_E_twin=q.alone_rand.mean(), acc_R_E_pre=q.fused_pre.mean(), acc_R_E_twin=q.fused_rand.mean(),
             mean_w_pre=q.w_pre.mean(), mean_w_twin=q.w_rand.mean())
    for k, lab in (("G_alone", "G_alone"), ("G_cond", "G_cond"), ("B_pre", "B_pre"), ("B_rand", "B_twin")):
        c = ci(q[k])
        r.update({lab: c["mean"], f"{lab}_lo95": c["lo95"], f"{lab}_hi95": c["hi95"],
                  f"{lab}_bca_lo95": c["bca_lo95"], f"{lab}_bca_hi95": c["bca_hi95"]})
    v = prim.set_index("encoder").loc[fam]
    r.update(p_signflip=v.p_signflip, p_holm=v.p_holm, verdict_prereg=v.verdict_prereg, verdict_A17_2=v.verdict,
             skew_G_cond=v.skew_G_cond)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, names = load()
    lin, w05 = U.pdf_for(df, "linear"), U.pdf_for(df, "linear_w05")
    n = "5"
    summ = dict(manifest=dict(config_hash=config_hash(), git_commit=git_commit()), n_datasets=len(names),
                family="Holm over the 3 new encoders " + ", ".join(NEW))

    # controls (existing UCR results): positive control, B of reference blocks, planted curve
    budgets = [b for b in BUDGETS if (lin.n == b).any()]
    val, pc = S.validity(lin, budgets)
    val.to_csv(OUT / "controls_validity.csv", index=False)
    summ["positive_control_detected"] = {k: bool(v) for k, v in pc.items()}

    # N1 (verdicts at every budget; n = 5 is the preregistered test, other budgets descriptive)
    prim = pd.concat([S.primary(lin, b, NEW, pc[b]) for b in budgets], ignore_index=True)
    prim["primary_setting"] = prim.n == n
    prim.to_csv(OUT / "n1_verdicts.csv", index=False)
    p5 = prim[prim.n == n]
    summ["N1_holds"] = bool((p5.verdict_prereg != "adds beyond MiniRocket").all())
    summ["N1_holds_A17_2_column"] = bool((p5.verdict != "adds beyond MiniRocket").all())
    summ["N1"] = p5[["encoder", "G_cond", "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95", "G_cond_bca_hi95",
                     "p_signflip", "p_holm", "verdict_prereg", "verdict"]].to_dict("records")

    # A5 reporting list per encoder, every budget
    rep = pd.DataFrame([report_row(lin, b, fam, prim[prim.n == b]) for b in budgets for fam in NEW])
    rep.to_csv(OUT / "a5_report.csv", index=False)

    # N2, N3, N4 (one-sided, Holm over 3)
    Bh = S.block_B(lin, n, "hydra").B
    tests = {"n2": [], "n3": [], "n4": []}
    for fam in NEW:
        q = S.quantities(lin, n, fam)
        d2 = (Bh[q.index] - q.B_pre).dropna()
        tests["n2"].append(ci(d2, encoder=fam, p=one_sided_p(d2)))
        d3 = q.fused_pre - q.alone_pre
        tests["n3"].append(ci(d3, encoder=fam, p=one_sided_p(d3)))
        d4 = (S.quantities(w05, n, fam).G_cond - q.G_cond).dropna()
        tests["n4"].append(ci(d4, encoder=fam, p=one_sided_p(d4)))
    for name, rows in tests.items():
        t = pd.DataFrame(rows)
        t["p_holm"] = M.holm(t.p.values)
        t["reject"] = t.p_holm < 0.05
        t.to_csv(OUT / f"{name}.csv", index=False)
        summ[name.upper()] = t[["encoder", "mean", "lo95", "hi95", "bca_lo95", "bca_hi95", "p", "p_holm",
                                "reject"]].to_dict("records")

    # B(E_twin) and B(E_pre) at w = 0.5, descriptive
    bw = []
    for fam in NEW:
        q = S.quantities(w05, n, fam)
        bw.append(ci(q.B_rand, encoder=fam, quantity="B(E_twin) at w=0.5"))
        bw.append(ci(q.B_pre, encoder=fam, quantity="B(E_pre) at w=0.5"))
        bw.append(ci(q.G_cond, encoder=fam, quantity="G_cond at w=0.5"))
    bw = pd.DataFrame(bw)
    bw.to_csv(OUT / "w05_descriptive.csv", index=False)
    summ["w05_descriptive"] = bw[["encoder", "quantity", "mean", "lo95", "hi95", "bca_lo95",
                                  "bca_hi95"]].to_dict("records")

    # per-dataset quantities, chance level, classes dropped (UCR: none; budget skipped if a class < n)
    pd.concat([S.quantities(lin, b, f).assign(encoder=f, n=b) for b in budgets for f in NEW]).to_csv(
        OUT / "per_dataset.csv")
    ch = []
    for d in names:
        u = get_unit(d, 0)
        ch.append(dict(dataset=d, n_classes=len(u.classes), chance=100 / len(u.classes),
                       n_classes_dropped_min_count=0, n_fit=len(u.yF), n_eval=int((u.yE >= 0).sum())))
    pd.DataFrame(ch).to_csv(OUT / "chance_per_dataset.csv", index=False)

    # embedding time per encoder (results/logs/a1_embed_times.csv, written by 19_a1_embed.py)
    tp = ROOT / "results" / "logs" / "a1_embed_times.csv"
    if tp.exists():
        t = pd.read_csv(tp)
        t = t[t.unit.isin([f"{d}__f0" for d in names])].drop_duplicates(["unit", "block"], keep="last")
        t["family"], t["variant"] = t.block.str.split("__").str[0], t.block.str.split("__").str[1]
        tt = t.groupby(["family", "variant"]).agg(seconds=("seconds", "sum"), units=("unit", "size"),
                                                   channel_series=("n_series", "sum")).reset_index()
        tt.to_csv(OUT / "embedding_time.csv", index=False)
        summ["embedding_seconds"] = tt.groupby("family").seconds.sum().round(1).to_dict()

    acc = {}
    for fam in NEW:
        p = OUT / f"twin_acceptance_{fam}.json"
        if p.exists():
            acc[fam] = json.loads(p.read_text())["passed"]
    summ["twin_acceptance_passed"] = acc

    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(rep[rep.n == n].round(3).T.to_string())
    print(val[val.n == n].to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "manifest"}, indent=1,
                     default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
