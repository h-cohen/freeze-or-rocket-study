"""EXPLORATORY R-B (DEVIATIONS X19): MONSTER at budget "all" (full A4-capped fit set, one draw), no twins.

Per A4 group (QUEUE order): CPU blocks R, Hydra, MultiRocket (same functions and settings as 02_embed do_cpu, fitted on
the cap rows); GPU pre blocks only: Mantis x3 (mantis.load + mantis.embed), MOMENT and Chronos-T5 (02_embed --variants
pre), the three @L pre blocks (embed_variants.py, X13); then the Stage 1 linear probe (UnitProbe, learned w, A4 grids,
budget "all", draw 0, GPU eigh up to 12,000 rows, CPU LAPACK above) for R, the 8 encoder blocks, Hydra and MR-Hydra;
then the group's caches are deleted. Output results/rb/<ds>__f0/<block>.csv (Stage 1 schema).
Stop rule: GPU seconds are summed (results/logs/rb/gpu_seconds.txt); no new GPU step starts above 30 GPU-h.
"""
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "rb"
LOG = ROOT / "results" / "logs" / "rb"
PY = str(ROOT / ".venv" / "bin" / "python")
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
LAY = {"mantis": 2, "mantis_plus": 1, "mantis_v2": 2}
BLOCKS = ["moment__pre", "mantis__pre", "mantis_plus__pre", "mantis_v2__pre", "chronos__pre",
          "mantis__L2pre", "mantis_plus__L1pre", "mantis_v2__L2pre", "hydra", "mr_hydra"]
CAP_S = 30 * 3600
GPU_S = [0.0]
P3 = import_module("paper.p3_e3")


def log(msg):
    LOG.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%F %T')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(LOG / "driver.log", "a") as f:
        f.write(line + "\n")


def run(cmd, logname, gpu=True):
    t0 = time.time()
    with open(LOG / logname, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    if gpu:
        GPU_S[0] += time.time() - t0
        (LOG / "gpu_seconds.txt").write_text(f"{GPU_S[0]:.0f}\n")
    return rc


def guard(what):
    if GPU_S[0] > CAP_S:
        log(f"STOP: GPU total {GPU_S[0] / 3600:.2f} h > 30 h before {what}")
        raise SystemExit(3)


CPU = """
import sys, time
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from importlib import import_module
from freeze_or_rocket.blocks import cache, reference
from freeze_or_rocket.blocks.minirocket import minirocket
from freeze_or_rocket.units import get_unit
E = import_module('02_embed')
u = get_unit(sys.argv[1], 0)
X = None
for name, fn in (('R', minirocket), ('hydra', reference.hydra), ('multirocket', reference.multirocket)):
    if cache.exists(u.key, name):
        continue
    X = E.Xz_of(u) if X is None else X
    t0 = time.time(); Z = fn(X, u.cap)
    cache.save(u.key, name, Z, dict(seconds=time.time() - t0, note='R-B (X19)'))
    print(u.key, name, Z.shape, flush=True)
"""

PROBE = """
import sys, os, time
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from freeze_or_rocket.common import gpu_visible
os.environ['CUDA_VISIBLE_DEVICES'] = gpu_visible(sys.argv[2])
from importlib import import_module
from pathlib import Path
from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
from freeze_or_rocket.units import get_unit
A = import_module('02_audit')
u = get_unit(sys.argv[1], 0)
d = Path('results/rb') / u.key
d.mkdir(parents=True, exist_ok=True)
Rp, Rmeta = prepared_block(u, 'R')
up = UnitProbe(u, Rp, device='cuda', budgets=('all',))
del Rp
def save(b, rows, meta):
    df = A.frame(rows, u, b, meta); df['experiment'] = 'rb exploratory'
    df.to_csv(d / f'{b}.tmp.csv', index=False); os.replace(d / f'{b}.tmp.csv', d / f'{b}.csv')
if not (d / 'R.csv').exists():
    rows, _ = up.run(None); save('R', rows, Rmeta)
for b in sys.argv[3].split(','):
    if (d / f'{b}.csv').exists():
        continue
    t0 = time.time()
    Xp, meta = prepared_block(u, b)
    G = GramSet(Xp, up.P, up.Erows, 'cuda'); del Xp
    rows, _ = up.run(G); save(b, rows, meta)
    print(u.key, b, f'{time.time() - t0:.0f}s', flush=True)
"""


def group(g):
    from freeze_or_rocket.data_monster import link_cache
    ds = g[0]
    if all((OUT / f"{m}__f0" / f"{b}.csv").exists() for m in g for b in BLOCKS + ["R"]):
        return
    for m in g:
        link_cache(m)
    run([PY, "-c", CPU, ds], f"cpu_{ds}.log", gpu=False)
    guard(f"{ds} embed")
    run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "-c", P3.MANTIS_PRE, ds, "@GPU@"], f"embed_{ds}.log")
    for f, k in LAY.items():
        run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "scripts/b/embed_variants.py", "--units", ds, "--families", f,
             "--variants", f"L{k}pre", "--gpu", "@GPU@"], f"embed_{ds}.log")
    for fam in ("moment", "chronos"):
        guard(f"{ds} {fam}")
        run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "scripts/02_embed.py", "--units", ds, "--what", fam,
             "--variants", "pre", "--gpu", "@GPU@"], f"embed_{ds}.log")
    for m in g:
        guard(f"{m} probe")
        run(["bash", "scripts/b/gpu_run.sh", "5,6,7", PY, "-c", PROBE, m, "@GPU@", ",".join(BLOCKS)], f"probe_{m}.log")
        miss = [b for b in BLOCKS + ["R"] if not (OUT / f"{m}__f0" / f"{b}.csv").exists()]
        log(f"probe {m} missing: {miss}")
    d = ROOT / "data" / "emb" / f"{ds}__f0"
    n = 0
    for p in list(d.glob("*__pre.npy")) + list(d.glob("*__L[12]pre.npy")) + [d / x for x in ("R.npy", "hydra.npy", "multirocket.npy")]:
        if p.exists():
            n += p.stat().st_size; p.unlink()
    log(f"group {g} done; cleanup {n / 1e9:.1f} GB; GPU total {GPU_S[0] / 3600:.2f} h")


def main():
    sys.path.insert(0, str(ROOT / "scripts" / "a4"))
    Q = import_module("driver").QUEUE
    with ThreadPoolExecutor(1) as ex:   # CPU blocks of one group overlap the GPU work of another
        list(ex.map(lambda g: (lambda: group(g))() if True else None, Q))
    log("RB_DONE")


if __name__ == "__main__":
    main()
