"""EXPLORATORY R3 (DEVIATIONS X18): B5's Mantis setting (X13) on MONSTER and UEA. No new choice.

  python scripts/r3/driver.py uea       embed L blocks (GPU 5/6/7 via scripts/b/gpu_run.sh), then probes (CPU, n = 5)
  python scripts/r3/driver.py monster   per group in the A4 QUEUE order: R (same function as 02_embed do_cpu),
                                        L blocks (GPU), probes n = 5 and 20 (CPU), then the group's R and L
                                        caches are deleted (disk), as the A4 driver did.
Embedding: scripts/b/embed_variants.py (-> variant_worker.py). Probe: scripts/b/run_linear.py --item r3.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
PY = str(ROOT / ".venv" / "bin" / "python")
LOG = ROOT / "results" / "logs" / "r3"
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
SPEC = [("mantis", 2), ("mantis_plus", 1), ("mantis_v2", 2)]
SEEDS = [0, 7, 42, 123, 2026]
BLOCKS = [f"{f}__L{k}{v}" for f, k in SPEC for v in ["pre"] + [f"twin{s}" for s in SEEDS]]


def log(msg):
    LOG.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%F %T')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(LOG / "driver.log", "a") as f:
        f.write(line + "\n")


def run(cmd, logname):
    with open(LOG / logname, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n"); f.flush()
        return subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def embed(units, logname):
    for f, k in SPEC:
        v = ",".join([f"L{k}pre"] + [f"L{k}twin{s}" for s in SEEDS])
        rc = run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "scripts/b/embed_variants.py", "--units", units,
                  "--families", f, "--variants", v, "--gpu", "@GPU@"], logname)
        log(f"embed {units} {f} rc={rc}")


def probe(units, budgets, logname, shard="0/1"):
    rc = run([PY, "scripts/b/run_linear.py", "--item", "r3", "--units", units, "--blocks", *BLOCKS,
              "--budgets", *map(str, budgets), "--shard", shard], logname)
    log(f"probe {units} {shard} rc={rc}")


def uea():
    embed("UEA", "embed_UEA.log")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: probe("UEA", [5], f"probe_UEA_{i}.log", f"{i}/4"), range(4)))
    log("UEA_DONE")


def r_block(ds):
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.blocks.minirocket import minirocket
    from freeze_or_rocket.units import get_unit
    from importlib import import_module
    E = import_module("02_embed")
    u = get_unit(ds, 0)
    if cache.exists(u.key, "R"):
        return
    t0 = time.time()
    Z = minirocket(E.Xz_of(u), u.cap)
    cache.save(u.key, "R", Z, dict(seconds=time.time() - t0, note="R3 (X18): recomputed, same function as do_cpu"))
    log(f"R {ds} {Z.shape} {time.time() - t0:.0f}s")


def cleanup(ds):
    d = ROOT / "data" / "emb" / f"{ds}__f0"
    n = 0
    for b in BLOCKS + ["R"]:
        p = d / f"{b}.npy"
        if p.exists():
            n += p.stat().st_size; p.unlink()
    log(f"cleanup {ds}: deleted {n / 1e9:.1f} GB (R and L blocks; sidecars kept)")


def monster_group(group):
    from freeze_or_rocket.data_monster import link_cache
    ds = group[0]
    for m in group:
        link_cache(m)
    r_block(ds)
    embed(ds, f"embed_{ds}.log")
    for m in group:
        probe(m, [5, 20], f"probe_{m}.log")
    cleanup(ds)
    log(f"group done {group}")


def monster():
    from importlib import import_module
    sys.path.insert(0, str(ROOT / "scripts" / "a4"))
    Q = import_module("driver").QUEUE
    # GPU embedding is serial (one GPU at a time is enough, ~1.7 GPU-h); probes of up to 3 groups overlap.
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(monster_group, Q))
    log("MONSTER_DONE")


if __name__ == "__main__":
    {"uea": uea, "monster": monster}[sys.argv[1]]()
