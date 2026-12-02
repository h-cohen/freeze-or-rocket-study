"""L0-L3 read-only arithmetic for the 2026-11-24 L round.

Consumes committed probe/statistics CSVs only. No fitting, scoring, embedding,
or mutation of source files. Results are written under results/l/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402

PRIMARY = {
    "moment": "MOMENT",
    "mantis": "Mantis-8M",
    "mantis_plus": "Mantis+",
    "mantis_v2": "MantisV2",
    "chronos": "Chronos-T5",
}
GAMMAS = (0, 0.5, 1, 2, 4, 8)
TWINS = ("twin0", "twin7", "twin42", "twin123", "twin2026")


def _read_score(path: Path, *, probe="linear", n="5", arm=None) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["n"] = d.n.astype(str)
    d = d[(d.probe == probe) & (d.n == str(n))]
    if arm is not None:
        d = d[d.arm == arm]
    if d.empty:
        raise ValueError(f"No matching committed score rows in {path}")
    d = d.copy()
    d["score"] = d.acc.astype(float) * 100.0
    return d


def _unit_gcond(unit_dir: Path, fam: str) -> float:
    required = [f"{fam}__pre"] + [f"{fam}__{t}" for t in TWINS]
    by_block = {}
    for block in required:
        p = unit_dir / f"{block}.csv"
        if not p.is_file():
            raise ValueError(f"{unit_dir}: missing {block}.csv")
        d = _read_score(p, n="5", arm="fused")
        by_block[block] = float(d.score.mean())
    return float(by_block[f"{fam}__pre"] - np.mean([by_block[f"{fam}__{t}"] for t in TWINS]))


def l0_1() -> pd.DataFrame:
    src = ROOT / "results/a3/a5_report_n5.csv"
    d = pd.read_csv(src)
    cells = [
        ("ptbxl", "mantis_plus"),
        ("ptbxl", "mantis_v2"),
        ("sleep_edf", "timesfm"),
    ]
    out = d.set_index(["dataset", "encoder"]).loc[cells].reset_index()
    keep = [
        "dataset", "encoder", "G_cond", "G_cond_lo95", "G_cond_hi95",
        "G_cond_bca_lo95", "G_cond_bca_hi95", "p_boot_G_cond",
        "p_holm_G_cond", "verdict_prereg", "verdict_A17_2",
    ]
    out = out[keep]
    out["source"] = "results/a3/a5_report_n5.csv"
    return out


def l0_2() -> pd.DataFrame:
    audit_root = ROOT / "results/audit"
    e1_root = ROOT / "results/exploratory/e1"
    keys = sorted(
        p.name for p in audit_root.glob("*__f0")
        if (p / "R.csv").exists()
        and set(pd.read_csv(p / "R.csv", usecols=["track"]).track) == {"A"}
    )
    rows = []
    for fam, name in PRIMARY.items():
        diffs = []
        for key in keys:
            ds = key.removesuffix("__f0")
            if not (e1_root / key / f"{fam}__pre.csv").exists():
                continue
            base = _unit_gcond(audit_root / key, fam)
            mrh = _unit_gcond(e1_root / key, fam)
            diffs.append((ds, mrh - base))
        if len(diffs) != 96:
            raise ValueError(f"{fam}: expected 96 paired UCR units; found {len(diffs)}")
        x = np.asarray([v for _, v in sorted(diffs)], float)
        pct = M.mean_ci(x, n_boot=10000, seed=0, levels=(0.95,))
        bca = M.bca_ci(x, n_boot=10000, seed=20261111, level=0.95)
        rows.append({
            "encoder": name, "n_datasets": len(x), "mean_paired_difference": x.mean(),
            "lo95_percentile": pct["lo95"], "hi95_percentile": pct["hi95"],
            "lo95_bca": bca[0], "hi95_bca": bca[1],
            "definition": "G_cond(MR-Hydra) - G_cond(MiniRocket)",
            "source": "results/audit/<UCR>__f0/*.csv; results/exploratory/e1/<UCR>__f0/*.csv",
        })
    return pd.DataFrame(rows)


def l0_3() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results/stats/primary_trackA.csv")
    d = d[(d.n.astype(str) == "1") & (d.set == "all") & d.encoder.isin(PRIMARY)]
    d = d.set_index("encoder").loc[list(PRIMARY)].reset_index()
    return pd.DataFrame({
        "encoder": [PRIMARY[x] for x in d.encoder],
        "n_datasets": d.n_datasets.astype(int),
        "B_E_pre_mean": d.B_pre.astype(float),
        "B_E_twin_mean": d.B_rand.astype(float),
        "w": 0.5,
        "source": "results/stats/primary_trackA.csv (n=1; B_pre, B_rand)",
    })


def l1_planted() -> pd.DataFrame:
    audit_root = ROOT / "results/audit"
    keys = sorted(
        p.name for p in audit_root.glob("*__f0")
        if (p / "R.csv").exists()
        and set(pd.read_csv(p / "R.csv", usecols=["track"]).track) == {"A"}
    )
    by_gamma: dict[float, list[float]] = {g: [] for g in GAMMAS}
    by_zero: list[float] = []
    for key in keys:
        r = _read_score(audit_root / key / "R.csv", n="5", arm="R")
        r = r.set_index("draw").score
        if len(r) != 10:
            raise ValueError(f"{key}: expected 10 R draws, found {len(r)}")
        unit_values = {}
        for gamma in GAMMAS:
            p = _read_score(audit_root / key / f"planted__g{gamma:g}.csv",
                            n="5", arm="fused").set_index("draw").score
            if len(p) != 10 or not p.index.equals(r.index):
                raise ValueError(f"{key}, gamma={gamma}: incomplete/misaligned draws")
            unit_values[gamma] = float((p - r).mean())
        by_zero.append(unit_values[0])
        for gamma in GAMMAS:
            by_gamma[gamma].append(unit_values[gamma])
    if len(by_zero) != 96:
        raise ValueError(f"Expected 96 UCR datasets; found {len(by_zero)}")
    rows = []
    for gamma in GAMMAS:
        x = np.asarray(by_gamma[gamma], float)
        z = np.asarray(by_zero, float)
        ci = M.mean_ci(x, n_boot=10000, seed=0, levels=(0.95,))
        zci = M.mean_ci(z, n_boot=10000, seed=0, levels=(0.95,))
        rows.append({
            "gamma": gamma, "n_datasets": len(x),
            "B_p_gamma_mean": ci["mean"], "B_p_gamma_lo95": ci["lo95"],
            "B_p_gamma_hi95": ci["hi95"],
            "B_p0_mean": zci["mean"], "B_p0_lo95": zci["lo95"],
            "B_p0_hi95": zci["hi95"],
            "source": "results/audit/<UCR>__f0/{R.csv,planted__g*.csv}",
        })
    return pd.DataFrame(rows)


def _inside_margin(lo: float, hi: float, margin=1.0) -> bool:
    return bool(lo > -margin and hi < margin)


def l2_method() -> pd.DataFrame:
    src = ROOT / "results/paper/per_dataset_all.csv"
    d = pd.read_csv(src)
    d = d[(d.budget.astype(str) == "5") & (d.row_type == "encoder")
          & (d.score_type == "accuracy") & d.encoder.isin(PRIMARY.values())
          & d.benchmark.isin(["UCR", "MONSTER"])]
    rows = []
    for bench in ("UCR", "MONSTER"):
        family = []
        for fam, name in PRIMARY.items():
            q = d[(d.benchmark == bench) & (d.encoder == name)]
            expected = 96 if bench == "UCR" else 22
            if len(q) != expected:
                raise ValueError(f"{bench} {name}: expected {expected} units, got {len(q)}")
            g = q.G_cond.to_numpy(float)
            b = q.B_pre.to_numpy(float)
            raw_p = M.signflip_test(g, n_flips=100000, seed=0)
            raw_bca = M.bca_ci(g, n_boot=10000, seed=20261111, level=0.95)
            g_pct90 = M.mean_ci(g, n_boot=10000, seed=0, levels=(0.90,))
            g_bca90 = M.bca_ci(g, n_boot=10000, seed=20261111, level=0.90)
            b_pct90 = M.mean_ci(b, n_boot=10000, seed=0, levels=(0.90,))
            b_bca90 = M.bca_ci(b, n_boot=10000, seed=20261111, level=0.90)
            family.append({
                "benchmark": bench, "baseline": "MiniRocket", "encoder": name,
                "n_units": len(g), "mean_G_cond": float(g.mean()),
                "raw_signflip_p": raw_p, "raw_bca95_lo": raw_bca[0],
                "raw_bca95_hi": raw_bca[1],
                "G90_percentile_lo": g_pct90["lo90"],
                "G90_percentile_hi": g_pct90["hi90"],
                "G90_bca_lo": g_bca90[0], "G90_bca_hi": g_bca90[1],
                "G_equivalent_pm1": _inside_margin(*[g_pct90["lo90"], g_pct90["hi90"]])
                                      and _inside_margin(*g_bca90),
                "mean_B_E_pre": float(b.mean()),
                "B90_percentile_lo": b_pct90["lo90"],
                "B90_percentile_hi": b_pct90["hi90"],
                "B90_bca_lo": b_bca90[0], "B90_bca_hi": b_bca90[1],
                "B_equivalent_pm1": _inside_margin(*[b_pct90["lo90"], b_pct90["hi90"]])
                                     and _inside_margin(*b_bca90),
                "source": "results/paper/per_dataset_all.csv",
            })
        ps = np.asarray([r["raw_signflip_p"] for r in family], float)
        adjusted = M.holm(ps)
        rank = np.empty(len(family), int)
        rank[np.argsort(ps, kind="stable")] = np.arange(1, len(family) + 1)
        for i, row in enumerate(family):
            row["holm_signflip_p"] = float(adjusted[i])
            row["holm_rank"] = int(rank[i])
            row["holm_bca_confidence"] = 1.0 - 0.05 / (len(family) - rank[i] + 1)
            row["holm_bca_lo"] = M.bca_ci(
                d[(d.benchmark == bench) & (d.encoder == row["encoder"])].G_cond.to_numpy(float),
                n_boot=10000, seed=20261111, level=row["holm_bca_confidence"]
            )[0]
            row["holm_bca_hi"] = M.bca_ci(
                d[(d.benchmark == bench) & (d.encoder == row["encoder"])].G_cond.to_numpy(float),
                n_boot=10000, seed=20261111, level=row["holm_bca_confidence"]
            )[1]
            row["raw_test_bca_agree"] = bool((row["raw_signflip_p"] < 0.05)
                                               == (row["raw_bca95_lo"] > 0 or row["raw_bca95_hi"] < 0))
            row["holm_test_bca_agree"] = bool((row["holm_signflip_p"] < 0.05)
                                                == (row["holm_bca_lo"] > 0 or row["holm_bca_hi"] < 0))
        rows.extend(family)
    return pd.DataFrame(rows)


def l3_layers() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "results/b5/b5_trackA.csv")
    d = d[d.encoder.isin(["mantis", "mantis_plus", "mantis_v2"])].copy()
    out = d[["encoder", "layer", "n_datasets", "B_pre", "B_pre_lo95", "B_pre_hi95"]]
    out = out.rename(columns={
        "B_pre": "B_E_pre_mean", "B_pre_lo95": "lo95_percentile",
        "B_pre_hi95": "hi95_percentile",
    })
    out["source"] = "results/b5/b5_trackA.csv"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="validate required committed inputs and exit without analysis/output")
    args = ap.parse_args()
    required = [
        ROOT / "results/a3/a5_report_n5.csv",
        ROOT / "results/stats/primary_trackA.csv",
        ROOT / "results/paper/per_dataset_all.csv",
        ROOT / "results/b5/b5_trackA.csv",
        ROOT / "results/audit/ACSF1__f0/R.csv",
        ROOT / "results/exploratory/e1/ACSF1__f0/MRH.csv",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs: " + ", ".join(missing))
    if args.dry_run:
        print(f"dry-run: {len(required)} required inputs exist; no analysis/output performed")
        return
    outdir = ROOT / "results/l"
    outdir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "l0_1_physiological.csv": l0_1(),
        "l0_2_paired_gcond.csv": l0_2(),
        "l0_3_n1.csv": l0_3(),
        "l1_planted_vs_rocket.csv": l1_planted(),
        "l2_verdict_method.csv": l2_method(),
        "l3_mantis_layers.csv": l3_layers(),
    }
    for name, table in outputs.items():
        table.to_csv(outdir / name, index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
