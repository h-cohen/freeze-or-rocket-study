"""T10, Stage 2 sensitivity (plan section 8; Track A, n = 5, linear probe, draws 0-9).

  SE1  MR-Hydra as conditioning set   -> computed by scripts/05_exploratory.py e1 (identical spec; X2)
  SE2  fixed w = 0.5                  -> Stage 1 rows with probe "linear_w05"
  SE3  encoder blocks reduced to 64 principal components before the probe (alone and fused)
  SE4  MOMENT-1-small (+ its 5 twins) in place of MOMENT-1-large

Usage:
  python scripts/07_stage2.py run --se se3 --gpu 5 [--shard i/k]
  python scripts/07_stage2.py run --se se4 --gpu 5 [--shard i/k]
  python scripts/07_stage2.py stats        # -> results/sensitivity.csv
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")

import argparse
import os
import sys
import time
import traceback
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze_or_rocket.common import ROOT, config_hash, git_commit, gpu_visible  # noqa: E402

OUT = ROOT / "results" / "stage2"
LOG = ROOT / "results" / "logs" / "stage2_failures.log"
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
TWINS = ["twin0", "twin7", "twin42", "twin123", "twin2026"]


def blocks_for(se):
    from freeze_or_rocket.pipeline import encoder_blocks
    if se == "se3":
        return encoder_blocks()
    return encoder_blocks(("moment_small",))


def run_unit(key, se):
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit
    u = get_unit(*key)
    d = OUT / se / u.key
    d.mkdir(parents=True, exist_ok=True)
    todo = [b for b in blocks_for(se) if not (d / f"{b}.csv").exists()]
    if not todo:
        return
    Rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, Rp, device="cuda", budgets=(5,))
    for b in todo:
        try:
            t0 = time.time()
            Xp, meta = prepared_block(u, b, pca=64 if se == "se3" else None)
            G = GramSet(Xp, up.P, up.Erows, "cuda")
            rows, _ = up.run(G, arms=("alone", "fused"))
            df = pd.DataFrame(rows)
            fam, _, var = b.partition("__")
            for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("block", b),
                         ("family", fam), ("variant", var)][::-1]:
                df.insert(0, c, v)
            df["se"], df["width"] = se, meta.get("width")
            df["config_hash"], df["git_commit"] = config_hash(), git_commit()
            df.to_csv(d / f"{b}.tmp.csv", index=False)
            os.replace(d / f"{b}.tmp.csv", d / f"{b}.csv")
            print(u.key, b, f"{time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            traceback.print_exc()
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with open(LOG, "a") as f:
                f.write(f"{time.strftime('%F %T')}\t{se}\t{u.key}\t{b}\t{e!r}\n")


def run(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_visible(a.gpu)
    keys = import_module("02_embed").unit_keys("A")
    i, k = map(int, a.shard.split("/"))
    for key in keys[i::k]:
        run_unit(key, a.se)


# ------------------------------------------------------------------ stats
def _load(root, se=None):
    fs = [f for f in root.glob("*/*.csv") if not f.name.endswith(".tmp.csv")]
    df = pd.concat((pd.read_csv(f) for f in fs), ignore_index=True)
    df["n"] = df["n"].astype(str)
    df["score"] = df.acc * 100
    return df


def se_frames():
    """[(label, Stage-1-shaped frame for the linear probe at n = 5, note)] for SE1-SE4."""
    S3 = import_module("03_stats")
    st = S3.load_all()
    A = st[(st.track == "A") & (st.n == "5")]
    base = A[A.probe == "linear"]
    out = []
    # SE1: R arm replaced by MR-Hydra (E1 files); alone arms from Stage 1
    e1 = _load(ROOT / "results" / "exploratory" / "e1")
    e1 = e1[e1.track == "A"].copy()
    e1.loc[e1.block == "MRH", "arm"] = "R"
    e1["probe"] = "linear"
    e1["family"] = e1.block.str.split("__").str[0]
    e1["variant"] = e1.block.str.split("__").str[1]
    # baseline rows: same labels as Stage 1 R rows (family "R", variant "-"); a NaN variant made
    # groupby drop them and SE1 came out with 0 datasets (fixed after commit e0424f9)
    e1.loc[e1.block == "MRH", ["block", "family", "variant"]] = ["R", "R", "-"]
    se1 = pd.concat([e1[e1.arm.isin(["R", "fused"])], base[base.arm == "alone"]], ignore_index=True)
    out.append(("SE1 MR-Hydra conditioning", se1, "fused and R arms with MR-Hydra in place of MiniRocket"))
    # SE2: fixed w = 0.5 in the fused arm
    w05 = A[A.probe == "linear_w05"].copy()
    w05["probe"] = "linear"
    se2 = pd.concat([base[base.arm.isin(["R", "alone"])], w05], ignore_index=True)
    out.append(("SE2 fixed w = 0.5", se2, "fused arm with w = 0.5 (alpha by LOO)"))
    # SE3: 64-PC encoder blocks (alone and fused)
    s3 = _load(OUT / "se3")
    s3["probe"] = "linear"
    se3 = pd.concat([base[base.arm == "R"], s3], ignore_index=True)
    out.append(("SE3 64 PCs", se3, "encoder blocks reduced to 64 PCs before the probe"))
    # SE4: MOMENT-1-small replaces MOMENT-1-large in the family (Holm over the 5)
    s4 = _load(OUT / "se4")
    s4["probe"] = "linear"
    se4 = pd.concat([base[~base.family.isin(["moment"])], s4], ignore_index=True)
    se4["family"] = se4.family.replace({"moment_small": "moment"})
    se4["block"] = se4.block.str.replace("moment_small__", "moment__", regex=False)
    out.append(("SE4 MOMENT-1-small", se4, "row 'moment' = MOMENT-1-small; Holm over the family with it"))
    return out


def stats():
    S3 = import_module("03_stats")
    pc = True   # positive control at n = 5 (Stage 1, detected; reports/audit.md section 1)
    out = []
    for label, d, note in se_frames():
        pdf = S3.per_dataset(d, "linear")
        r = S3.primary(pdf, "5", ENC, pc)
        r.insert(0, "se", label)
        r["note"] = note
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(ROOT / "results" / "sensitivity.csv", index=False)
    print(res[["se", "encoder", "n_datasets", "G_alone", "G_cond", "G_cond_lo95", "G_cond_hi95", "p_holm",
               "verdict_prereg", "verdict"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "stats"])
    ap.add_argument("--se", choices=["se3", "se4"])
    ap.add_argument("--gpu", default="5")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    run(a) if a.what == "run" else stats()


if __name__ == "__main__":
    main()
