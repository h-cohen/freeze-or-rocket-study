"""EXPLORATORY I3 (DEVIATIONS X20): MR-Hydra as the baseline R (exactly SE1 / 05_exploratory e1) on MONSTER and the
A2 wearables. Linear probe (UnitProbe, learned w, preregistered grids), fused arm only (alone arms are the stored
A4 / A2 / R-B rows, as SE1 takes them from Stage 1); the baseline arm "MRH" = MR-Hydra alone.

  python scripts/paper/i3_mrhydra.py cpu <i/k>     MONSTER CPU blocks multirocket + hydra (02_embed do_cpu functions)
  python scripts/paper/i3_mrhydra.py gpu <5|6|7>   claims MONSTER groups (A4 QUEUE), then wearable units; per item
        under the exclusive GPU lock (a4/driver.acquire): embed, probe, delete caches.
  python scripts/paper/i3_mrhydra.py probe <ds> <fold> <gpu> <tag> <blocks>   (internal)

MONSTER: A4 units, caps, fold 0; n = 5 (support_pool as A4) for Mantis x3 + MOMENT pre + 5 twins and Chronos-T5 pre;
budget "all" (draw 0, no support_pool, as R-B) for the 5 pre blocks. Wearables (capture24, hhar, pamap2, all folds):
n = 5, Mantis x3 pre + twins. Outputs results/i3/<unit>/<block>~<tag>.csv (Stage 1 schema + baseline).
Stop rule: GPU step seconds summed over the three GPUs (results/logs/i3/gpu_seconds_<gpu>.txt; one job per GPU at a
time, so this is real GPU time); no new GPU step starts once the total exceeds 30 GPU-h.
"""
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "scripts" / "a4"))
OUT = ROOT / "results" / "i3"
LOG = ROOT / "results" / "logs" / "i3"
CLAIM = LOG / "claims"
PY = str(ROOT / ".venv" / "bin" / "python")
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
EMB = ROOT / "data" / "emb"
CAP_S = 30 * 3600
TW = ["twin0", "twin7", "twin42", "twin123", "twin2026"]
FAM5 = ["mantis", "mantis_plus", "mantis_v2", "moment"]
M_N5 = [f"{f}__{v}" for f in FAM5 for v in ["pre"] + TW] + ["chronos__pre"]
M_ALL = [f"{f}__pre" for f in ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")]
W_N5 = [f"{f}__{v}" for f in ("mantis", "mantis_plus", "mantis_v2") for v in ["pre"] + TW]
WEAR = [("capture24", k) for k in range(5)] + [("hhar", k) for k in range(3)] + [("pamap2", k) for k in range(4)]


def log(msg):
    LOG.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%F %T')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(LOG / "driver.log", "a") as f:
        f.write(line + "\n")


def gpu_total():
    return sum(float(p.read_text() or 0) for p in LOG.glob("gpu_seconds_*.txt"))


def run(cmd, logname, gpu=None):
    if gpu is not None and gpu_total() > CAP_S:
        log(f"STOP RULE: GPU total {gpu_total() / 3600:.2f} h > 30 h; not starting {' '.join(cmd[:4])}")
        return "stop"
    t0 = time.time()
    with open(LOG / logname, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
    if gpu is not None:
        p = LOG / f"gpu_seconds_{gpu}.txt"
        prev = float(p.read_text() or 0) if p.exists() else 0.0
        p.write_text(f"{prev + time.time() - t0:.0f}\n")
    return rc


PROBE = """
import sys, os, time
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from freeze_or_rocket.common import gpu_visible
os.environ['CUDA_VISIBLE_DEVICES'] = gpu_visible(sys.argv[3])
from importlib import import_module
from pathlib import Path
from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block
from freeze_or_rocket.units import get_unit
A = import_module('02_audit')
u = get_unit(sys.argv[1], int(sys.argv[2]))
tag = sys.argv[4]
d = Path('results/i3') / u.key
d.mkdir(parents=True, exist_ok=True)
Bp, Bmeta = prepared_block(u, 'mr_hydra')
bud = ('all',) if tag == 'all' else (5,)
up = UnitProbe(u, Bp, device='cuda', budgets=bud, support_pool=(tag != 'all'))
del Bp
import numpy as np
kp = u.track != 'M'   # Track B units: predictions kept for the pooled cluster bootstrap (as e1, A2)
def save(b, rows, meta, preds=None):
    if preds:
        np.savez_compressed(d / f'{b}~{tag}.preds.npz', **{f'linear|{k}': v for k, v in preds.items()})
    df = A.frame(rows, u, b, meta); df['baseline'] = 'mr_hydra'; df['experiment'] = 'i3 exploratory (X20)'
    p = d / f'{b}~{tag}.csv'
    df.to_csv(str(p) + '.tmp', index=False); os.replace(str(p) + '.tmp', p)
if not (d / f'MRH~{tag}.csv').exists():
    rows, pr = up.run(None, keep_pred=kp); save('MRH', rows, Bmeta, pr)
for b in sys.argv[5].split(','):
    if (d / f'{b}~{tag}.csv').exists():
        continue
    t0 = time.time()
    Xp, meta = prepared_block(u, b)
    G = GramSet(Xp, up.P, up.Erows, 'cuda'); del Xp
    rows, pr = up.run(G, arms=('fused',), keep_pred=kp); save(b, rows, meta, pr)
    print(u.key, b, tag, f'{time.time() - t0:.0f}s', flush=True)
"""


def done(key, blocks, tag):
    return all((OUT / key / f"{b}~{tag}.csv").exists() for b in blocks + ["MRH"])


def cpu_ready(ds):
    return all((EMB / f"{ds}__f0" / f"{b}.npy").exists() for b in ("multirocket", "hydra"))


def cpu_worker(shard):
    from freeze_or_rocket.data_monster import link_cache
    Q = import_module("driver").QUEUE
    i, k = map(int, shard.split("/"))
    for g in Q[i::k]:
        ds = g[0]
        if all(done(f"{m}__f0", M_N5, "n5") and done(f"{m}__f0", M_ALL, "all") for m in g):
            continue
        for m in g:
            link_cache(m)
        code = ("import sys,time;sys.path.insert(0,'src');sys.path.insert(0,'scripts');from importlib import import_module;"
                "from freeze_or_rocket.blocks import cache, reference;from freeze_or_rocket.units import get_unit;E=import_module('02_embed');"
                "u=get_unit(sys.argv[1],0);X=None\n"
                "for n,fn in (('multirocket',reference.multirocket),('hydra',reference.hydra)):\n"
                " if cache.exists(u.key,n): continue\n"
                " X=E.Xz_of(u) if X is None else X;t0=time.time();Z=fn(X,u.cap)\n"
                " cache.save(u.key,n,Z,dict(seconds=time.time()-t0,note='I3 (X20)'));print(u.key,n,Z.shape,flush=True)")
        rc = run([PY, "-c", code, ds], f"cpu_{ds}.log")
        log(f"cpu {ds} rc={rc} ready={cpu_ready(ds)}")
    log("CPU_DONE")


def claim(name):
    CLAIM.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(CLAIM / name); return True
    except FileExistsError:
        return False


def monster_group(g, gpu):
    ds = g[0]
    if all(done(f"{m}__f0", M_N5, "n5") and done(f"{m}__f0", M_ALL, "all") for m in g):
        return True
    gs = str(gpu)
    for what, var in (("mantis", None), ("moment", None), ("chronos", ["pre"])):
        cmd = [PY, "scripts/02_embed.py", "--units", ds, "--what", what, "--gpu", gs] + (["--variants"] + var if var else [])
        rc = run(cmd, f"embed_{ds}.log", gpu)
        log(f"embed {ds} {what} rc={rc}")
        if rc == "stop":
            return False
    for m in g:
        for tag, bl in (("n5", M_N5), ("all", M_ALL)):
            rc = run([PY, "-c", PROBE, m, "0", gs, tag, ",".join(bl)], f"probe_{m}.log", gpu)
            if rc == "stop":
                return False
            log(f"probe {m} {tag} rc={rc} complete={done(f'{m}__f0', bl, tag)}")
    d = EMB / f"{ds}__f0"
    n = 0
    for p in d.glob("*.npy"):
        if p.name != "series.npy":
            n += p.stat().st_size; p.unlink()
    log(f"group {g} done; deleted {n / 1e9:.1f} GB; GPU total {gpu_total() / 3600:.2f} h")
    return True


def gpu_worker(gpu):
    D = import_module("driver")
    gpu = int(gpu)
    items = [("M", g) for g in D.QUEUE] + [("W", w) for w in WEAR]
    for kind, it in items:
        name = (it[0] if kind == "M" else f"{it[0]}__f{it[1]}")
        if (CLAIM / name).exists() or not claim(name):
            continue
        if kind == "M":
            while not cpu_ready(it[0]):
                time.sleep(60)
        elif not (EMB / f"{name}" / "multirocket.npy").exists():
            log(f"{name}: multirocket missing; skipped"); continue
        lock = D.acquire(gpu)
        try:
            log(f"gpu{gpu} start {name}")
            if kind == "M":
                ok = monster_group(it, gpu)
            else:
                rc = run([PY, "-c", PROBE, it[0], str(it[1]), str(gpu), "n5", ",".join(W_N5)], f"probe_{name}.log", gpu)
                ok = rc != "stop"
                log(f"probe {name} rc={rc} complete={done(name, W_N5, 'n5')}")
            if not ok:
                os.rmdir(CLAIM / name); log(f"gpu{gpu} STOPPED at {name}"); break
        finally:
            D.release(lock)
        time.sleep(5)
    log(f"GPU_WORKER_DONE {gpu}")


if __name__ == "__main__":
    {"cpu": cpu_worker, "gpu": gpu_worker}[sys.argv[1]](sys.argv[2])
