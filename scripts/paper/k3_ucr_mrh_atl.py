"""K3.2 (2026-11-24c, EXPLORATORY, DEVIATIONS X21): UCR, n = 5, R = MR-Hydra, Mantis @L blocks + @L twins.

Settings of SE1 (05_exploratory.e1_unit): R arm prepared_block(u, "mr_hydra"), fused arm learned w, budgets (5,).
  cpu   : recompute deleted multirocket.npy (02_embed do_cpu functions); sidecar .json backed up first
  gpu   : probe on one GPU under results/logs/gpu_locks/<uuid>.lock; GPU seconds -> results/logs/k3/gpu_seconds_<g>.txt
  stats : SE1-style frame (MRH as R, fused @L rows here, alone @L rows from results/b5) -> 03_stats.primary
  clean : delete recomputed multirocket.npy, restore backed-up sidecars
"""
import argparse
import os
import shutil
import sys
import time
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "k3" / "ucr_mrh_atl"
LOG = ROOT / "results" / "logs" / "k3"
EMB = ROOT / "data" / "emb"
BK = LOG / "multirocket_sidecar_backup"
ATL = {"mantis": "L2", "mantis_plus": "L1", "mantis_v2": "L2"}
TW = [0, 7, 42, 123, 2026]
BLOCKS = [f"{f}__{l}{v}" for f, l in ATL.items() for v in ["pre"] + [f"twin{s}" for s in TW]]
UUID = {5: "GPU-21b34dcc-0659-c023-ebc5-79493108b99a", 6: "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
        7: "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4"}
CAP_S = 15 * 3600


def keys():
    return import_module("05_exploratory").unit_keys("A")


def cpu_one(key):
    from freeze_or_rocket.blocks import reference
    from freeze_or_rocket.units import get_unit
    E = import_module("02_embed")
    u = get_unit(*key)
    npy, js = EMB / u.key / "multirocket.npy", EMB / u.key / "multirocket.json"
    if npy.exists():
        return
    BK.mkdir(parents=True, exist_ok=True)
    if js.exists() and not (BK / f"{u.key}.json").exists():
        shutil.copy2(js, BK / f"{u.key}.json")
    t0 = time.time()
    Z = reference.multirocket(E.Xz_of(u), u.cap)
    import numpy as np
    np.save(npy, np.asarray(Z, dtype=np.float32))  # as cache.save (float32), sidecar untouched
    print(u.key, Z.shape, f"{time.time() - t0:.0f}s", flush=True)


def gpu_total():
    return sum(float(p.read_text().split()[0]) for p in LOG.glob("gpu_seconds_*.txt"))


def gpu(g, shard):
    import pandas as pd
    import numpy as np
    from freeze_or_rocket.common import config_hash, git_commit
    from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
    from freeze_or_rocket.units import get_unit
    os.environ["CUDA_VISIBLE_DEVICES"] = UUID[g]
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{UUID[g]}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    secf = LOG / f"gpu_seconds_{g}.txt"
    i, k = map(int, shard.split("/"))
    try:
        for key in keys()[i::k]:
            if gpu_total() > CAP_S:
                print("stop rule reached", flush=True); break
            u = get_unit(*key)
            d = OUT / u.key
            if all((d / f"{b}.csv").exists() for b in ["MRH"] + BLOCKS):
                continue
            d.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            Bp, _ = prepared_block(u, "mr_hydra")
            up = UnitProbe(u, Bp, device="cuda", budgets=(5,))
            del Bp

            def save(name, rows):
                df = pd.DataFrame(rows)
                for c, v in [("dataset", u.dataset), ("fold", u.fold), ("track", u.track), ("block", name)][::-1]:
                    df.insert(0, c, v)
                df["baseline"] = "mr_hydra"
                df["config_hash"], df["git_commit"] = config_hash(), git_commit()
                df["experiment"] = "k3.2 exploratory (X21)"
                df.to_csv(d / f"{name}.csv", index=False)

            if not (d / "MRH.csv").exists():
                save("MRH", up.run(None)[0])
            for b in BLOCKS:
                if (d / f"{b}.csv").exists():
                    continue
                Xp, _ = prepared_block(u, b)
                G = GramSet(Xp, up.P, up.Erows, "cuda")
                save(b, up.run(G, arms=("fused",))[0])
            prev = float(secf.read_text()) if secf.exists() else 0.0
            secf.write_text(f"{prev + time.time() - t0:.1f}")
            print(u.key, f"{time.time() - t0:.1f}s total GPU-h {gpu_total() / 3600:.3f}", flush=True)
    finally:
        lock.unlink(missing_ok=True)


def stats():
    import numpy as np
    import pandas as pd
    from freeze_or_rocket import metrics as M
    S3 = import_module("03_stats")
    S2 = import_module("07_stage2")
    k3 = S2._load(OUT)
    k3 = k3[k3.track == "A"].copy()
    k3.loc[k3.block == "MRH", "arm"] = "R"
    k3["probe"] = "linear"
    k3["family"] = k3.block.str.split("__").str[0]
    k3["variant"] = k3.block.str.split("__").str[1].str[2:]
    k3.loc[k3.block == "MRH", ["block", "family", "variant"]] = ["R", "R", "-"]
    b5 = S2._load(ROOT / "results" / "b5")
    b5 = b5[(b5.track == "A") & (b5.arm == "alone") & (b5.n == "5") & (b5.probe == "linear")].copy()
    b5 = b5[b5.block.isin(BLOCKS)]
    b5["variant"] = b5.variant.str[2:]
    frame = pd.concat([k3[k3.arm.isin(["R", "fused"])], b5], ignore_index=True)
    enc = frame.family != "R"   # @L block names -> <family>__pre / __twinS, as 03_stats expects
    frame.loc[enc, "block"] = frame.family[enc] + "__" + frame.variant[enc]
    # check: MRH rows equal SE1 MRH rows
    e1 = S2._load(ROOT / "results" / "exploratory" / "e1")
    e1 = e1[(e1.block == "MRH") & (e1.track == "A")][["dataset", "draw", "acc"]]
    m = k3[k3.arm == "R"][["dataset", "draw", "acc"]].merge(e1, on=["dataset", "draw"], suffixes=("", "_e1"))
    print("MRH check rows", len(m), "max |diff|", float((m.acc - m.acc_e1).abs().max()))
    pdf = S3.per_dataset(frame, "linear")
    res = S3.primary(pdf, "5", list(ATL), True)
    res.insert(0, "encoder_label", [f"{e}@{ATL[e]}" for e in res.encoder])
    rows = []
    for fam in ATL:
        q = S3.quantities(pdf, "5", fam)
        for qty in ("B_pre", "B_rand", "G_cond"):
            x = q[qty].to_numpy(float)
            ci = M.mean_ci(x, n_boot=10000, seed=0)
            rows.append(dict(encoder=f"{fam}@{ATL[fam]}", quantity=qty, n_datasets=len(x), mean=x.mean(),
                             lo95=ci["lo95"], hi95=ci["hi95"],
                             median=float(np.median(x)), n_pos=int((x > 0).sum())))
    res.to_csv(ROOT / "results" / "k3" / "k32_a5_ucr_mrh_atl.csv", index=False)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "k3" / "k32_median_counts.csv", index=False)
    m.to_csv(ROOT / "results" / "k3" / "k32_mrh_check.csv", index=False)
    print(res[["encoder_label", "n_datasets", "G_alone", "G_cond", "G_cond_lo95", "G_cond_hi95", "B_pre", "B_rand",
               "p_holm", "verdict_prereg", "verdict"]].round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def clean():
    for key in keys():
        u = key[0] + f"__f{key[1]}"
        (EMB / u / "multirocket.npy").unlink(missing_ok=True)
        if (BK / f"{u}.json").exists():
            shutil.copy2(BK / f"{u}.json", EMB / u / "multirocket.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cpu", "gpu", "stats", "clean"])
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.what == "cpu":
        from multiprocessing import Pool
        with Pool(12) as p:
            list(p.imap_unordered(cpu_one, keys()))
    elif a.what == "gpu":
        gpu(a.gpu, a.shard)
    elif a.what == "stats":
        stats()
    else:
        clean()
