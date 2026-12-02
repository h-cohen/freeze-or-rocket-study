"""EXPLORATORY P3 = R2 (DEVIATIONS X18 addendum): the UCR support-set rule (05_exploratory.py e3) on more units.

  python scripts/paper/p3_e3.py cpu [--shard i/k]   UEA, wearables, UCR @L (caches on disk)
  python scripts/paper/p3_e3.py monster             per A4 group: re-embed R + pre blocks (+ @L pre), e3, cleanup
  python scripts/paper/p3_e3.py summarize           -> results/p3/e3_support_signals.csv, e3_per_draw.csv
Per unit output results/p3/e3/<unit>.csv, schema of results/exploratory/e3 (column `block`). Same loo_accuracy,
draw_support, fused kernel and stored (w, alpha) as e3_unit.
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "4")
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from importlib import import_module  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "p3"
LOG = ROOT / "results" / "logs" / "p3"
PY = str(ROOT / ".venv" / "bin" / "python")
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
ENC = ["moment", "mantis", "mantis_plus", "mantis_v2", "chronos"]
LAY = {"mantis": 2, "mantis_plus": 1, "mantis_v2": 2}
AUD, B5, R3 = ROOT / "results" / "audit", ROOT / "results" / "b5", ROOT / "results" / "r3"
CAP_S = 24 * 3600
# A4 embedding seconds / 6 per MONSTER dataset group (pre only), used by the stop rule (X18 addendum)
A4_PRE_S = {"moment": 63083.2 / 6 / 19, "chronos": 145391.1 / 6 / 19, "mantis": 5586.2 / 6 / 19, "L": 300 / 19}


def log(msg):
    LOG.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%F %T')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(LOG / "driver.log", "a") as f:
        f.write(line + "\n")


def stored(root, key, block):
    """Stored linear n = 5 rows of a block (all budget files of the unit), indexed by (arm, draw)."""
    fs = [f for f in sorted((root / key).glob(f"{block}*.csv"))
          if re.fullmatch(rf"{re.escape(block)}(~[0-9a-z-]+)?\.csv", f.name)]
    for f in fs:   # first file with n = 5 linear rows (plain file first), as 20_a2_stats.mean_w
        d = pd.read_csv(f)
        d = d[(d.probe == "linear") & (d.n.astype(str) == "5")]
        if len(d):
            return d
    raise KeyError(f"{key} {block}: no n = 5 rows")


def e3_unit(key, blocks, tag=""):
    """blocks: list of (block, csv_root). Same computation as 05_exploratory.e3_unit."""
    from freeze_or_rocket import probe_linear as PL
    from freeze_or_rocket.pipeline import prepared_block
    from freeze_or_rocket.units import draw_support, get_unit
    E = import_module("05_exploratory")
    u = get_unit(*key)
    p = OUT / "e3" / f"{u.key}{tag}.csv"
    if p.exists():
        return
    st = stored(AUD, u.key, "R")
    st = st[st.arm == "R"].set_index("draw")
    Rp, _ = prepared_block(u, "R")
    rows, RS = [], {}
    for dr in range(10):
        sF = draw_support(u.yF, u.classes, 5, dr)
        RS[dr] = (sF, PL.gram(Rp[sF], Rp[sF]))
        a = float(st.loc[dr, "alpha"])
        acc, sq = E.loo_accuracy(RS[dr][1], u.yF[sF], u.classes, a)
        rows.append(dict(block="R", draw=dr, w=1.0, alpha=a, loo_acc=acc, loo_sq=sq, loo_sq_stored=float(st.loc[dr, "loo"])))
    del Rp
    for b, root in blocks:
        fb = stored(root, u.key, b)
        fb = fb[fb.arm == "fused"].set_index("draw")
        Xp, _ = prepared_block(u, b)
        for dr in range(10):
            sF, KR = RS[dr]
            KX = PL.gram(Xp[sF], Xp[sF])
            w, a = float(fb.loc[dr, "w"]), float(fb.loc[dr, "alpha"])
            acc, sq = E.loo_accuracy(w * KR + (1 - w) * KX, u.yF[sF], u.classes, a)
            rows.append(dict(block=b, draw=dr, w=w, alpha=a, loo_acc=acc, loo_sq=sq,
                             loo_sq_stored=float(fb.loc[dr, "loo"])))
        del Xp
    df = pd.DataFrame(rows)
    df.insert(0, "track", u.track); df.insert(0, "fold", u.fold); df.insert(0, "dataset", u.dataset)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p.with_suffix(".tmp.csv"), index=False)
    os.replace(p.with_suffix(".tmp.csv"), p)
    log(f"e3 {u.key}{tag} done")


def lblocks(root):
    return [(f"{f}__L{k}pre", root) for f, k in LAY.items()]


def cpu_jobs():
    from freeze_or_rocket.units import all_unit_keys, trackb_unit_keys, uea_set
    jobs = []
    for d in uea_set():
        jobs.append(((d, 0), [(f"{f}__pre", AUD) for f in ENC] + lblocks(R3), ""))
    for k in trackb_unit_keys(("wisdm",)):
        jobs.append((k, [(f"{f}__pre", AUD) for f in ENC] + lblocks(B5), ""))
    for k in trackb_unit_keys(("capture24", "hhar", "pamap2")):
        jobs.append((k, [(f"{f}__pre", AUD) for f in ENC], ""))
    for k in trackb_unit_keys(("uci_har", "mhealth", "harth")):   # primary rows: results/exploratory/e3 (stored)
        jobs.append((k, lblocks(B5), "__L"))
    for k in all_unit_keys("A"):
        jobs.append((k, lblocks(B5), "__L"))
    return jobs


def run_cpu(shard):
    i, k = map(int, shard.split("/"))
    for key, blocks, tag in cpu_jobs()[i::k]:
        try:
            e3_unit(key, blocks, tag)
        except Exception as e:
            traceback.print_exc(); log(f"FAIL {key} {tag} {e!r}")
    log(f"CPU_DONE {shard}")


# ------------------------------------------------------------------ GPU: re-embedding (MONSTER; UEA @L)
GPU_S = [0.0]


def run(cmd, logname, gpu_cost=True):
    t0 = time.time()
    with open(LOG / logname, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    if gpu_cost:
        GPU_S[0] += time.time() - t0
        (LOG / "gpu_seconds.txt").write_text(f"{GPU_S[0]:.0f}\n")
    return rc


def guard(next_s, what):
    if GPU_S[0] + next_s > CAP_S:
        log(f"STOP: running GPU total {GPU_S[0] / 3600:.2f} h + next {what} {next_s / 3600:.2f} h > 24 h")
        raise SystemExit(3)


def embed_l(units, logname):
    for f, k in LAY.items():
        run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "scripts/b/embed_variants.py", "--units", units,
             "--families", f, "--variants", f"L{k}pre", "--gpu", "@GPU@"], logname)


MANTIS_PRE = """
import os, sys, time
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from freeze_or_rocket.common import gpu_visible
os.environ['CUDA_VISIBLE_DEVICES'] = gpu_visible(sys.argv[2])
from importlib import import_module
from freeze_or_rocket.blocks import cache, mantis
E = import_module('02_embed')
from freeze_or_rocket.units import get_unit
u = get_unit(sys.argv[1], 0)
X = E.Xz_of(u)
for fam in mantis.CHECKPOINTS:
    if cache.exists(u.key, f'{fam}__pre'):
        continue
    t0 = time.time(); net = mantis.load(fam, 'cuda')
    Z = mantis.embed(net, X, 'cuda')
    cache.save(u.key, f'{fam}__pre', Z, dict(seconds=time.time() - t0, note='P3 (X18 addendum): pre only'))
    print(u.key, fam, Z.shape, flush=True)
"""


def monster_group(group):
    from freeze_or_rocket.data_monster import link_cache
    ds = group[0]
    if all((OUT / "e3" / f"{m}__f0.csv").exists() for m in group):
        return
    for m in group:
        link_cache(m)
    # R: same function as 02_embed do_cpu (CPU)
    run([PY, "-c", "import sys; sys.path.insert(0,'scripts/r3'); import driver; driver.r_block(sys.argv[1])", ds],
        f"embed_{ds}.log", gpu_cost=False)
    guard(A4_PRE_S["mantis"] + A4_PRE_S["L"], f"{ds} mantis")
    run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "-c", MANTIS_PRE, ds, "@GPU@"],
        f"embed_{ds}.log")
    embed_l(ds, f"embed_{ds}.log")
    for fam in ("moment", "chronos"):
        guard(A4_PRE_S[fam], f"{ds} {fam}")
        run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "scripts/02_embed.py", "--units", ds, "--what", fam,
             "--variants", "pre", "--gpu", "@GPU@"], f"embed_{ds}.log")
    for m in group:
        try:
            e3_unit((m, 0), [(f"{f}__pre", AUD) for f in ENC] + lblocks(R3))
        except Exception as e:
            traceback.print_exc(); log(f"FAIL {m} {e!r}")
    d = ROOT / "data" / "emb" / f"{ds}__f0"
    n = 0
    for p in list(d.glob("*__pre.npy")) + list(d.glob("*__L[12]pre.npy")) + [d / "R.npy"]:
        if p.exists():
            n += p.stat().st_size; p.unlink()
    log(f"group {group} done; cleanup {n / 1e9:.1f} GB; GPU total {GPU_S[0] / 3600:.2f} h")


def run_monster():
    sys.path.insert(0, str(ROOT / "scripts" / "a4"))
    Q = import_module("driver").QUEUE
    sys.path.pop(0)
    sys.modules.pop("driver", None)
    for g in Q:
        monster_group(g)
    log("MONSTER_DONE")


def run_uea_embed():
    embed_l("UEA", "embed_UEA.log")
    log("UEA_L_EMBED_DONE")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cpu", "monster", "uea_embed", "summarize"])
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.what == "cpu":
        run_cpu(a.shard)
    elif a.what == "monster":
        run_monster()
    elif a.what == "uea_embed":
        run_uea_embed()
    else:
        import_module("paper.p3_summary").main()
