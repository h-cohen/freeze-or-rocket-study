"""NB (EXPLORATORY, not confirmatory; deviation note reports/new/XB_deviation.md): nested leave-one-dataset-out
re-selection of the P3 fusion weight and the P2 readout cell, UCR freeze_or_rocket set (96 datasets, n = 5).

CPU arithmetic over committed CSVs only; nothing is embedded or fitted.
  weight: results/phase0/p3/p3_loo_choices.csv (L4(a): argmax of mean accuracy over the other 95 datasets, from
          results/k2 default-readout curves, ties to smaller w). Asserted equal to the weight stored with each
          p2 cell, so p2 cell B is already B at the re-selected weight (no refit needed).
  readout: P2 rule re-run per held-out dataset d: the cell (excluding the 'default' row, as in p2_choice.csv)
          with the highest mean B(E_pre) over the other 95; ties to lower layer, then 'mean'.
Held-out collections H, H2, W are never read. Output: results/new/nested_lodo/*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket import metrics as M  # noqa: E402

P2 = ROOT / "results" / "phase0" / "p2"
OUT = ROOT / "results" / "new" / "nested_lodo"
ENC = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
NBOOT, SEED = 10000, 20261111


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loo = pd.read_csv(ROOT / "results/phase0/p3/p3_loo_choices.csv")
    loo = loo[loo.kind == "pre"].set_index(["family", "dataset"]).w_loo
    frozen = pd.read_csv(ROOT / "results/phase0/p3/p3_frozen_weights.csv")
    frozen = frozen[frozen.kind == "pre"].set_index("family").w_frozen
    choice = pd.read_csv(P2 / "p2_choice.csv").set_index("family")
    rows, counts, summ = [], [], []
    for fam in ENC:
        c = pd.read_csv(P2 / f"p2_cells_{fam}.csv")
        c = c[(c.variant == "pre") & (c.seed == -1)]
        W = c.pivot(index="dataset", columns="cell", values="B_points")
        Wt = c.pivot(index="dataset", columns="cell", values="w")
        assert W.shape[0] == 96 and W.notna().all().all(), fam
        ds = list(W.index)
        # weight check: cell weight == LOO weight for every held-out dataset
        wl = np.array([loo[(fam, d)] for d in ds])
        assert np.allclose(Wt.values, wl[:, None]), f"{fam}: p2 cell w differs from LOO w; refit needed"
        meta = c.drop_duplicates("cell").set_index("cell")
        cand = [x for x in W.columns if x != "default"]
        order = sorted(cand, key=lambda x: (int(meta.loc[x, "layer"]), 0 if meta.loc[x, "pooling"] == "mean" else 1))
        # non-nested choice reproduces p2_choice
        m_all = W[order].mean()
        full = m_all.index[int(np.flatnonzero(np.isclose(m_all, m_all.max()))[0])]
        assert full == choice.loc[fam, "chosen_cell"], (fam, full)
        sel = []
        for d in ds:
            m = W.loc[W.index != d, order].mean()
            sel.append(m.index[int(np.flatnonzero(np.isclose(m, m.max()))[0])])
        dflt = W["default"].values
        cho_nested = np.array([W.loc[d, s] for d, s in zip(ds, sel)])
        cho_full = W[full].values
        for i, d in enumerate(ds):
            rows.append(dict(encoder=fam, dataset=d, w_loo=wl[i], cell_loo=sel[i], B_default=dflt[i],
                             B_chosen_nonnested=cho_full[i], B_chosen_nested=cho_nested[i]))
        for cell, n in pd.Series(sel).value_counts().items():
            counts.append(dict(encoder=fam, cell=cell, n_datasets_selected=int(n), full_data_choice=full))
        for label, x in (("default_nonnested", dflt), ("default_nested", dflt),
                         ("chosen_nonnested", cho_full), ("chosen_nested", cho_nested)):
            lo, hi = M.bca_ci(x, NBOOT, SEED, 0.95)
            summ.append(dict(encoder=fam, setting=label, n_datasets=96, mean_B_points=float(np.mean(x)),
                             bca_lo95=lo, bca_hi95=hi, cell=("default" if label.startswith("default") else
                                                             (full if label.endswith("_nonnested") else "LOO per dataset")),
                             w=float(frozen[fam]), n_loo_cell_ne_full=int(sum(s != full for s in sel)),
                             label="EXPLORATORY NB [derived here]"))
    pd.DataFrame(rows).to_csv(OUT / "nb_per_dataset.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "nb_cell_choice_counts.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "nb_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
