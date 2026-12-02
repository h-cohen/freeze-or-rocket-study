"""L6 (X22): five alternative HHAR subject partitions, A2 n=5 settings."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
UUIDS = {
    "GPU-21b34dcc-0659-c023-ebc5-79493108b99a",
    "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
    "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4",
}
DEFAULT_FAMILIES = ("mantis", "mantis_plus", "mantis_v2")
DEFAULT_TWIN_SEEDS = (0, 7, 42, 123, 2026)
DEFAULT_PARTITION_SEEDS = (20261124, 20261125, 20261126, 20261127, 20261128)


def partition_subjects(subjects, sizes, seed):
    assert len(subjects) == sum(sizes) == 9 and len(sizes) == 3
    perm = np.random.default_rng(seed).permutation(np.sort(subjects))
    folds, pos = [], 0
    for size in sizes:
        folds.append(np.sort(perm[pos:pos + size]).tolist())
        pos += size
    assert sorted(x for fold in folds for x in fold) == sorted(subjects)
    assert all(len(x) == n for x, n in zip(folds, sizes))
    return folds


def make_units(seed):
    from freeze_or_rocket import data_har
    from freeze_or_rocket.common import load_config
    from freeze_or_rocket.units import Unit, draw_cap

    split = json.loads((ROOT / "data" / "splits" / "hhar.json").read_text())
    d = data_har.load("hhar", ROOT)
    subjects, sizes = split["subjects"], [len(f["eval_subjects"]) for f in split["folds"]]
    eval_groups = partition_subjects(subjects, sizes, seed)
    out = []
    cfg = load_config()
    classes = np.asarray(split["folds"][0]["probe_classes"], dtype=np.int64)
    for fold, ev_subjects in enumerate(eval_groups):
        fit_subjects = sorted(set(subjects) - set(ev_subjects))
        iF, iE = np.isin(d["subject"], fit_subjects), np.isin(d["subject"], ev_subjects)
        assert int(iF.sum()) + int(iE.sum()) == len(d["X"])
        ok = d["pure"] & np.isin(d["label"], classes)
        yF = np.where(ok[iF], d["label"][iF], -1).astype(np.int64)
        yE = np.where(ok[iE], d["label"][iE], -1).astype(np.int64)
        cap = draw_cap(int(iF.sum()), cfg["units"]["fit_cap_b"], cfg["units"]["fit_cap_seed"])
        u = Unit("hhar", fold, "B", d["X"][iF], yF, d["X"][iE], yE,
                 d["subject"][iF], d["subject"][iE], cap, classes)
        out.append((u, np.concatenate([np.flatnonzero(iF), np.flatnonzero(iE)])))
    assert [len(u.gE) and len(np.unique(u.gE)) for u, _ in out] == sizes
    return out


def custom_prepared(u, rows, block):
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.blocks.reference import impute_nan
    from freeze_or_rocket.prepare import BlockPrep, pca_reduce

    if block == "R":
        all_z = np.load(cache.EMB / "hhar__all" / "series.npy", mmap_mode="r")
        z = np.asarray(all_z[rows], dtype=np.float32)
        assert z.shape[0] == len(u.yF) + len(u.yE)
        from freeze_or_rocket.blocks.minirocket import minirocket
        raw = minirocket(z, u.cap)
    else:
        raw_all = cache.load("hhar__all", block)
        raw = np.asarray(raw_all[rows], dtype=np.float32)
        assert raw.shape[0] == len(u.yF) + len(u.yE)
        raw, _ = impute_nan(raw, u.cap)
        if raw.shape[1] > 4096:
            raw = pca_reduce(raw, u.cap, 1024)
    bp = BlockPrep.fit(raw[u.cap])
    out = bp.transform(raw)
    assert out.shape[0] == len(u.yF) + len(u.yE) and np.isfinite(out).all()
    return out


def acquire_lock(uuid):
    if uuid not in UUIDS:
        raise ValueError(f"unapproved GPU UUID: {uuid}")
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{uuid}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return lock


def run(args):
    if not args.gpu_uuid:
        raise ValueError("--gpu-uuid is required for L6 --run")
    if tuple(args.partition_seeds) != DEFAULT_PARTITION_SEEDS:
        raise ValueError("L6 run seeds are fixed by X22; use the five preregistered values")
    if tuple(args.families) != DEFAULT_FAMILIES or tuple(args.twin_seeds) != DEFAULT_TWIN_SEEDS:
        raise ValueError("L6 families and twin seeds are fixed by the A2 settings")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    lock = acquire_lock(args.gpu_uuid)
    logdir = ROOT / "results" / "logs" / "l6"
    logdir.mkdir(parents=True, exist_ok=True)
    secfile = logdir / f"gpu_seconds_{args.gpu_uuid}.txt"
    t_all = time.time()
    try:
        split = json.loads((ROOT / "data" / "splits" / "hhar.json").read_text())
        original_groups = [tuple(sorted(f["eval_subjects"])) for f in split["folds"]]
        original = tuple(sorted(original_groups))
        original_sizes = sorted(map(len, original_groups))
        all_users = set(split["subjects"])
        partition_set = set()
        rows_out = []
        from freeze_or_rocket.metrics import macro_f1
        from freeze_or_rocket.pipeline import GramSet, UnitProbe

        for seed in args.partition_seeds:
            units = make_units(seed)
            eval_groups = [tuple(sorted(np.unique(u.gE).tolist())) for u, _ in units]
            eval_partition = tuple(sorted(eval_groups))
            eval_users = set().union(*(set(group) for group in eval_groups))
            assert len(eval_groups) == len(original_groups)
            assert sorted(map(len, eval_groups)) == original_sizes, \
                f"partition seed {seed} changed the original fold sizes"
            assert sum(map(len, eval_groups)) == len(all_users) and eval_users == all_users, \
                f"partition seed {seed} folds are not disjoint and covering all 9 users"
            assert eval_partition != original and eval_partition not in partition_set, \
                f"partition seed {seed} did not create a distinct non-original partition"
            partition_set.add(eval_partition)
            pooled = {}
            t_seed = time.time()
            for u, idx in units:
                rp = custom_prepared(u, idx, "R")
                up = UnitProbe(u, rp, device="cuda", budgets=(args.budget,),
                               draws=tuple(range(args.draws)))
                y_eval = up.yE.copy()
                base_rows, base_preds = up.run(None, keep_pred=True)
                pooled.setdefault("R", []).append((y_eval, base_rows, base_preds))
                for family in args.families:
                    for variant in ("pre",) + tuple(f"twin{s}" for s in args.twin_seeds):
                        name = f"{family}__{variant}"
                        xp = custom_prepared(u, idx, name)
                        gram = GramSet(xp, up.P, up.Erows, "cuda")
                        score_rows, preds = up.run(gram, arms=("fused",), keep_pred=True)
                        pooled.setdefault(name, []).append((y_eval, score_rows, preds))
            for family in args.families:
                for variant in ("pre",) + tuple(f"twin{s}" for s in args.twin_seeds):
                    name = f"{family}__{variant}"
                    per_draw = []
                    for draw in range(args.draws):
                        y = np.concatenate([item[0] for item in pooled["R"]])
                        rpred = np.concatenate([item[2][f"R|{args.budget}|{draw}"]
                                                for item in pooled["R"]])
                        epred = np.concatenate([item[2][f"fused|{args.budget}|{draw}"]
                                                for item in pooled[name]])
                        rscore = macro_f1(y, rpred, units[0][0].classes) * 100
                        escore = macro_f1(y, epred, units[0][0].classes) * 100
                        per_draw.append(escore - rscore)
                    pooled[(family, variant)] = float(np.mean(per_draw))
                bpre = pooled[(family, "pre")]
                btw = float(np.mean([pooled[(family, f"twin{s}")] for s in args.twin_seeds]))
                rows_out.append(dict(partition_seed=seed, encoder=family, B_pre=bpre, B_twin=btw,
                                     G_cond=bpre - btw, metric="macro-F1 points (A2/W1)"))
            print(f"L6 partition seed={seed} elapsed={time.time() - t_seed:.1f}s", flush=True)
        part = pd.DataFrame(rows_out)
        assert len(part) == len(args.partition_seeds) * len(args.families)
        part.to_csv(args.out_dir / "l6_per_partition.csv", index=False)
        spread = (part.groupby("encoder")[["B_pre", "B_twin", "G_cond"]]
                  .agg(["mean", "std", "min", "max"]))
        spread.columns = [f"{a}_{b}" for a, b in spread.columns]
        spread.to_csv(args.out_dir / "l6_partition_spread.csv")
        print(spread.round(3).to_string())
    finally:
        elapsed = time.time() - t_all
        prev = float(secfile.read_text()) if secfile.exists() else 0.0
        secfile.write_text(f"{prev + elapsed:.1f}\n")
        lock.unlink(missing_ok=True)


def repro_check(args):
    # Refit one stored A2 HHAR unit on CPU and compare the base and fused baseline rows.
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit

    u = get_unit("hhar", 0)
    rp, _ = prepared_block(u, "R")
    up = UnitProbe(u, rp, device=None, budgets=(args.budget,), draws=tuple(range(args.draws)))
    rr, _ = up.run(None)
    xp, _ = prepared_block(u, "mantis__pre")
    gg = GramSet(xp, up.P, up.Erows, None)
    er, _ = up.run(gg, arms=("fused",))
    source = ROOT / "results" / "audit" / "hhar__f0"
    sr = pd.read_csv(source / "R.csv")
    se = pd.read_csv(source / "mantis__pre.csv")
    sr = sr[(sr.probe == "linear") & (sr.n.astype(str) == str(args.budget))]
    se = se[(se.probe == "linear") & (se.arm == "fused") & (se.n.astype(str) == str(args.budget))]
    def maxdiff(a, b, arm):
        aa = pd.DataFrame(a).sort_values("draw")
        bb = b.sort_values("draw")
        m = aa[["draw", "acc", "macro_f1"]].merge(bb[["draw", "acc", "macro_f1"]],
                                                    on="draw", suffixes=("_new", "_stored"))
        assert len(m) == args.draws
        return float(np.max(np.abs(m.filter(regex="_new$").to_numpy()
                                   - m.filter(regex="_stored$").to_numpy())))
    d0 = maxdiff(rr, sr[sr.arm == "R"], "R")
    d1 = maxdiff(er, se, "fused")
    print(f"L6 repro hhar__f0 R + Mantis pre vs A2 rows: max |diff|={max(d0, d1):.12g}")
    assert max(d0, d1) <= args.repro_tolerance


def dry_run(args):
    rng = np.random.default_rng(args.seed)
    from freeze_or_rocket.pipeline import GramSet, UnitProbe
    from freeze_or_rocket.units import Unit

    subjects = np.arange(9)
    groups = partition_subjects(subjects, (3, 3, 3), args.partition_seeds[0])
    assert len(groups) == 3 and all(len(g) == 3 for g in groups)
    yF, yE = np.array([0, 0, 0, 1, 1, 1]), np.array([0, 1, 0, 1])
    u = Unit("dry", 0, "B", np.zeros((6, 1, 8), np.float32), yF,
             np.zeros((4, 1, 8), np.float32), yE, None, None, np.arange(6), np.array([0, 1]))
    r = rng.normal(size=(10, 5)).astype(np.float32)
    x = rng.normal(size=(10, 4)).astype(np.float32)
    up = UnitProbe(u, r, device=None, budgets=(2,), draws=(0, 1))
    base, _ = up.run(None)
    fused, _ = up.run(GramSet(x, up.P, up.Erows, None), arms=("fused",))
    assert len(base) == len(fused) == 2 and np.isfinite(x).all()
    print(f"L6 dry-run PASS seed={args.seed} partition_seed={args.partition_seeds[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-uuid", choices=sorted(UUIDS))
    ap.add_argument("--partition-seeds", type=int, nargs="+", default=list(DEFAULT_PARTITION_SEEDS))
    ap.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    ap.add_argument("--twin-seeds", type=int, nargs="+", default=list(DEFAULT_TWIN_SEEDS))
    ap.add_argument("--budget", type=int, default=5)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "l" / "l6")
    ap.add_argument("--repro-tolerance", type=float, default=1e-7)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repro-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
    if args.repro_check:
        repro_check(args)
    if args.run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        run(args)
    if not (args.dry_run or args.repro_check or args.run):
        ap.error("select --dry-run, --repro-check, or --run")


if __name__ == "__main__":
    main()
