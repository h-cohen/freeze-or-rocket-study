"""PREREG-ADDENDUM-2 A4 (MONSTER): hypothesis M1 and the A5 reporting list (DEVIATIONS X10).

Reads results/audit/<MONSTER ds>__f0/*~5-20.csv and results/a4/r512_probe/; writes results/a4/.
Score: accuracy x 100; the dataset is the unit. M1: no primary encoder receives "adds beyond MiniRocket"
at n = 5 (linear probe, learned w), UCR verdict rules incl. A17.2, Holm over the five primary encoders;
descriptive if fewer than 10 datasets complete. New encoders (Chronos-2, TimesFM-2.5, Toto): descriptive,
same columns, Holm over the three shown for reference only. n = 20: descriptive.
Sign-flip 100,000 flips (seed 0); percentile bootstrap 10,000 (seed 0); BCa 10,000 (seed 20261111).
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
from freeze_or_rocket.data_monster import LONG  # noqa: E402
from freeze_or_rocket.pipeline import NEW_ENCODERS  # noqa: E402
from freeze_or_rocket.units import monster_set  # noqa: E402

S = import_module("03_stats")
U = import_module("17_uea_stats")
ENC, NEW = S.ENC, list(NEW_ENCODERS)
OUT = ROOT / "results" / "a4"
ci = U.ci


def load():
    names = monster_set()
    df = pd.concat([S.load_all(f"{d}__f0") for d in names
                    if list((ROOT / "results" / "audit" / f"{d}__f0").glob("*.csv"))], ignore_index=True)
    df = df[df.dataset.isin(names)].copy()
    assert (df.track == "M").all()
    df["score"] = df.acc * 100
    return df, names


def complete(lin, fams, n="5"):
    """Datasets with R and every pre + twin block of every family in fams (alone and fused)."""
    d = lin[lin.n == n]
    out = []
    for ds, g in d.groupby("dataset"):
        need = {f"{f}__{v}" for f in fams for v in ["pre"] + S.TWINS}
        have = set(g[g.arm == "fused"].block) & set(g[g.arm == "alone"].block)
        if (g.arm == "R").any() and need <= have:
            out.append(ds)
    return sorted(out)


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
    r.update(p_signflip=v.p_signflip, p_holm=v.p_holm, verdict_prereg=v.verdict_prereg, verdict_A17_2=v.verdict)
    return r


def primary_set(lin, n, fams, pc, holm_over):
    p = S.primary(lin, n, fams, pc)
    p["p_holm"] = M.holm(p.p_signflip.values)
    p["family"] = holm_over
    # verdicts recomputed with this family's Holm p (S.primary uses Holm only for ENC)
    p["verdict_prereg"] = [M.verdict((r.G_alone_lo95, r.G_alone_hi95), r.G_cond, (r.G_cond_lo90, r.G_cond_hi90),
                                     r.p_holm, pc) for r in p.itertuples()]
    p["signflip_rejects"] = p.p_holm < 0.05
    p["tests_agree"] = p.signflip_rejects == p.bca_rejects
    p["verdict"] = [v if (ok or v not in ("adds beyond MiniRocket", "does not add")) else "inconclusive (test-sensitive)"
                    for v, ok in zip(p.verdict_prereg, p.tests_agree)]
    return p


def chance_and_classes(names):
    rows = []
    for ds in names:
        p = ROOT / "data" / "monster" / ds / "info.json"
        if not p.exists():
            rows.append(dict(dataset=ds, prepared=False)); continue
        it = json.loads(p.read_text())
        yE = np.load(ROOT / "data" / "monster" / ds / "y_eval.npy")
        yE = yE[np.isin(yE, it["probe_labels"])]
        K = len(it["probe_labels"])
        rows.append(dict(dataset=ds, prepared=True, n=it["n"], channels=it["channels"], length=it["length"],
                         n_fit=it["n_fit"], n_eval=it["n_eval"], n_eval_probed=len(yE), classes_dataset=it["classes_dataset"],
                         classes_probed=K, classes_dropped=len(it["dropped"]),
                         dropped=";".join(f"{d['label']}({d['reason']})" for d in it["dropped"]),
                         chance_uniform=100 / K, chance_majority=100 * np.bincount(yE).max() / len(yE),
                         shares_series_with=it["shares_series_with"]))
    return pd.DataFrame(rows)


def embedding_time(names):
    rows = []
    fams = ENC + NEW
    for ds in names:
        d = ROOT / "data" / "emb" / f"{ds}__f0"
        for fam in fams:
            for v in ["pre"] + S.TWINS:
                p = d / f"{fam}__{v}.json"
                if p.exists():
                    m = json.loads(p.read_text())
                    rows.append(dict(dataset=ds, family=fam, variant=v,
                                     seconds=m.get("seconds", m.get("batch_seconds"))))
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(OUT / "embedding_time_per_block.csv", index=False)
        return t.groupby("family").seconds.sum().reset_index().rename(columns={"seconds": "seconds_total"})
    return t


def r512(names):
    base = ROOT / "results" / "a4" / "r512_probe"
    rows = []
    for ds in LONG:
        d = base / f"{ds}__f0"
        if not (d / "R512.csv").exists():
            continue
        R = pd.read_csv(d / "R512.csv").acc.mean() * 100
        for fam in ENC + NEW:
            f = {v: d / f"{fam}__{v}.csv" for v in ["pre"] + S.TWINS}
            if not all(p.exists() for p in f.values()):
                continue
            fu = {v: pd.read_csv(p).acc.mean() * 100 for v, p in f.items()}
            tw = np.mean([fu[t] for t in S.TWINS])
            rows.append(dict(dataset=ds, encoder=fam, acc_R512=R, acc_R512_E_pre=fu["pre"],
                             B512_pre=fu["pre"] - R, B512_twin=tw - R, G_cond_512=fu["pre"] - tw))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, names = load()
    lin, w05 = U.pdf_for(df, "linear"), U.pdf_for(df, "linear_w05")
    done_p = complete(lin, ENC)
    done_n = complete(lin, NEW)
    summ = dict(manifest=dict(config_hash=config_hash(), git_commit=git_commit()),
                datasets_listed=len(names), datasets_complete_primary=done_p, datasets_complete_new=done_n,
                not_complete_primary=sorted(set(names) - set(done_p)))
    linP = lin[lin.dataset.isin(done_p)]
    budgets = [b for b in ["5", "20"] if (linP.n == b).any()]
    val, pc = S.validity(linP, budgets)
    val.to_csv(OUT / "validity.csv", index=False)
    pd.concat([S.planted_ratio(linP, b) for b in budgets]).to_csv(OUT / "planted_ratio.csv", index=False)
    summ["positive_control_detected"] = {k: bool(v) for k, v in pc.items()}
    summ["M1_confirmatory"] = len(done_p) >= 10

    tabs = []
    for n in budgets:
        p = primary_set(linP, n, ENC, pc[n], "primary (Holm over 5)")
        p["primary_setting"] = n == "5"
        tabs.append(p)
        linN = lin[lin.dataset.isin(done_n)]
        if len(done_n) and (linN.n == n).any():
            pn = primary_set(linN, n, NEW, pc[n], "new encoders, descriptive (Holm over 3 shown)")
            pn["primary_setting"] = False
            tabs.append(pn)
    prim = pd.concat(tabs, ignore_index=True)
    prim.to_csv(OUT / "m1_verdicts.csv", index=False)
    p5 = prim[(prim.n == "5") & prim.encoder.isin(ENC)]
    summ["M1_holds"] = bool((p5.verdict_prereg != "adds beyond MiniRocket").all())
    summ["M1_holds_A17_2"] = bool((p5.verdict != "adds beyond MiniRocket").all())

    rep = []
    for n in budgets:
        for fam in ENC + NEW:
            src = linP if fam in ENC else lin[lin.dataset.isin(done_n)]
            if not (src.n == n).any():
                continue
            pr = prim[(prim.n == n) & (prim.encoder == fam)]
            if len(pr):
                rep.append(dict(report_row(src, n, fam, pr), status="preregistered (M1)" if (fam in ENC and n == "5")
                                else "descriptive"))
    rep = pd.DataFrame(rep)
    rep.to_csv(OUT / "per_encoder.csv", index=False)

    # w = 0.5 (descriptive): G_cond and B(E_twin) at fixed w
    w = []
    for fam in ENC + NEW:
        dsx = done_p if fam in ENC else done_n
        q5 = S.quantities(w05[w05.dataset.isin(dsx)], "5", fam)
        for k in ("G_cond", "B_pre", "B_rand"):
            w.append(ci(q5[k], encoder=fam, quantity=k.replace("B_rand", "B_twin") + " (w=0.5)"))
    pd.DataFrame(w).to_csv(OUT / "w05.csv", index=False)

    # controls: B of Hydra, QUANT, MR-Hydra (and Catch22) with BCa, n = 5
    ctl = []
    for n in budgets:
        for b in ("hydra", "quant", "mr_hydra", "catch22"):
            ctl.append(ci(S.block_B(linP, n, b).B, block=b, n=n))
    pd.DataFrame(ctl).to_csv(OUT / "controls.csv", index=False)

    # exploratory sensitivity: M1 without InsectSound (exposure)
    ex = primary_set(linP[linP.dataset != "InsectSound"], "5", ENC, pc["5"], "EXPLORATORY: without InsectSound")
    ex.to_csv(OUT / "m1_without_insectsound_exploratory.csv", index=False)

    per = pd.concat([S.quantities(linP if f in ENC else lin[lin.dataset.isin(done_n)], n, f).assign(encoder=f, n=n)
                     for n in budgets for f in ENC + NEW])
    per.to_csv(OUT / "per_dataset.csv")
    chance_and_classes(names).to_csv(OUT / "chance_and_classes.csv", index=False)
    et = embedding_time(names)
    et.to_csv(OUT / "embedding_time.csv", index=False)
    r5 = r512(names)
    r5.to_csv(OUT / "r512_per_dataset.csv", index=False)
    if len(r5):
        nat = per[(per.n == "5")].reset_index().rename(columns={"index": "dataset"})
        r5 = r5.merge(nat[["dataset", "encoder", "B_pre", "R"]], on=["dataset", "encoder"], how="left")
        r5.to_csv(OUT / "r512_per_dataset.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    pd.set_option("display.width", 300)
    cols = ["encoder", "n", "status", "n_datasets", "acc_R", "acc_E_pre", "acc_E_twin", "acc_R_E_pre", "acc_R_E_twin",
            "G_alone", "G_cond", "G_cond_lo95", "G_cond_hi95", "G_cond_bca_lo95", "G_cond_bca_hi95", "B_pre", "B_twin",
            "mean_w_pre", "mean_w_twin", "p_signflip", "p_holm", "verdict_prereg", "verdict_A17_2"]
    print(rep[cols].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "manifest"}, indent=1, default=str))


if __name__ == "__main__":
    main()
