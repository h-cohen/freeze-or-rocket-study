"""PREREG-ADDENDUM-2 A4 (MONSTER) driver (DEVIATIONS X10).

  python scripts/a4/driver.py cpu <i/k>    CPU blocks (R, Hydra, Catch22, QUANT, MultiRocket), in QUEUE order
  python scripts/a4/driver.py gpu <5|6|7>  claims dataset groups in QUEUE order; per group, under the GPU lock:
        frozen encoders (Mantis x3, MOMENT, Chronos-T5, Chronos-2, TimesFM-2.5, Toto; pre + 5 twins) for the
        group's first member, then the probes of every member (02_audit.py, budgets 5 and 20, Grams over
        support rows, linear probe, learned w + linear_w05), then R512 for the six long datasets, then the
        group's cached blocks are deleted (disk; data/monster keeps the series).

GPU lock: results/logs/gpu_locks/<uuid>.lock holds the PID of the holder; taken only when absent or its PID
is dead. GPUs 5 and 6 are taken only while no "02_audit.py --units sleep_edf|ptbxl" process runs.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from freeze_or_rocket.common import GPU_UUID  # noqa: E402
from freeze_or_rocket.data_monster import LONG, SHARED  # noqa: E402

PY = str(ROOT / ".venv" / "bin" / "python")
A4 = ROOT / "results" / "logs" / "a4"
CLAIM = A4 / "claims"
EMB = ROOT / "data" / "emb"
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))

# cheapest first (channel-series x encoder cost), so that most groups complete if time or disk runs out
QUEUE = [["LakeIce"], ["InsectSound"], ["Traffic"], ["CornellWhaleChallenge"], ["AudioMNIST-DS"], ["FruitFlies"],
         ["WhaleSounds"], ["MosquitoSound"], ["WISDM2"], ["LenDB"], ["USCActivity"], ["AudioMNIST"],
         ["CrowdSourced"], ["Tiselac"], ["S2Agri-10pc-17", "S2Agri-10pc-34"], ["S2Agri-17", "S2Agri-34"],
         ["TimeSen2Crop"], ["STEW"], ["DREAMERA", "DREAMERV"]]
KB_PER_CS = 141   # frozen encoder blocks, all 6 variants, float32, per channel-series
FAMS = "moment mantis mantis_plus mantis_v2 chronos hydra catch22 quant mr_hydra planted".split()


def log(msg):
    A4.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%F %T')} [{os.getpid()}] {msg}"
    print(line, flush=True)
    with open(A4 / "driver.log", "a") as f:
        f.write(line + "\n")


def info(ds):
    p = ROOT / "data" / "monster" / ds / "info.json"
    return json.loads(p.read_text()) if p.exists() else None


def run(cmd, logname):
    with open(A4 / logname, "a") as f:
        f.write(f"\n### {time.strftime('%F %T')} {' '.join(cmd)}\n"); f.flush()
        return subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def free_gb():
    return shutil.disk_usage(ROOT).free / 1e9


def cpu_done(ds):
    return all((EMB / f"{ds}__f0" / f"{b}.npy").exists() for b in ("R", "hydra", "catch22", "quant", "multirocket"))


def cpu_worker(shard):
    i, k = map(int, shard.split("/"))
    groups = QUEUE[i::k]
    pending = [g[0] for g in groups]
    while pending:
        for ds in list(pending):
            if (CLAIM / f"{ds}.done").exists() or cpu_done(ds):
                pending.remove(ds); continue
            if info(ds) is None:
                continue
            log(f"cpu {ds}")
            rc = run([PY, "scripts/02_embed.py", "--units", ds, "--what", "cpu"], f"cpu_{ds}.log")
            log(f"cpu {ds} rc={rc} done={cpu_done(ds)}")
            pending.remove(ds)
        if pending:
            time.sleep(60)
    log("CPU_WORKER_DONE")


def a3_busy():
    return subprocess.run(["pgrep", "-f", r"02_audit.py --units (sleep_edf|ptbxl)"], capture_output=True).returncode == 0


def acquire(gpu):
    lock = ROOT / "results" / "logs" / "gpu_locks" / f"{GPU_UUID[gpu]}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    while True:
        if gpu in (5, 6) and a3_busy():
            time.sleep(120); continue
        if lock.exists():
            try:
                pid = int(lock.read_text().strip() or 0)
            except ValueError:
                pid = 0
            if pid and pid != os.getpid():
                try:
                    os.kill(pid, 0); time.sleep(5); continue
                except ProcessLookupError:
                    pass
                except PermissionError:
                    time.sleep(60); continue
        tmp = lock.with_name(f"{lock.name}.{os.getpid()}")
        tmp.write_text(str(os.getpid()))
        if lock.exists():   # stale lock (dead PID): remove, then take it without clobbering a new holder
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
        try:
            os.link(tmp, lock)   # atomic, fails if another holder wrote the lock meanwhile
        except FileExistsError:
            tmp.unlink(); continue
        tmp.unlink()
        time.sleep(2)
        if lock.read_text().strip() == str(os.getpid()):
            return lock


def release(lock):
    try:
        if lock.read_text().strip() == str(os.getpid()):
            lock.unlink()
    except FileNotFoundError:
        pass


def claim(group):
    CLAIM.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(CLAIM / f"{group[0]}.claim")
        return True
    except FileExistsError:
        return False


def probes(ds, gpu):
    base = [PY, "scripts/02_audit.py", "--units", ds, "--gpu", str(gpu), "--skip-nonlinear", "--budgets", "5", "20",
            "--support-pool"]
    run(base + ["--families"] + FAMS, f"audit_{ds}.log")
    run(base + ["--new-encoders"], f"audit_{ds}.log")


def embed(ds, gpu):
    g = str(gpu)
    for what in ("mantis", "moment", "chronos"):
        rc = run([PY, "scripts/02_embed.py", "--units", ds, "--what", what, "--gpu", g], f"embed_{ds}.log")
        log(f"embed {ds} {what} rc={rc}")
    rc = run([PY, "scripts/19_a1_embed.py", "--units", ds, "--models", "chronos2,timesfm,toto", "--gpu", g],
             f"embed_{ds}.log")
    log(f"embed {ds} new rc={rc}")


def missing(ds):
    from freeze_or_rocket.pipeline import ENCODERS, NEW_ENCODERS, REFERENCE, encoder_blocks, planted_blocks
    blocks = ["R"] + encoder_blocks(ENCODERS + NEW_ENCODERS) + list(REFERENCE) + planted_blocks()
    d = ROOT / "results" / "audit" / f"{ds}__f0"
    return [b for b in blocks if not (d / f"{b}~5-20.csv").exists()]


def cleanup(group):
    d = EMB / f"{group[0]}__f0"
    n = 0
    for p in d.glob("*.npy"):
        if p.name != "series.npy":
            n += p.stat().st_size; p.unlink()
    log(f"cleanup {group[0]}: deleted {n / 1e9:.1f} GB of cached blocks (sidecars kept)")


def next_group():
    for group in QUEUE + QUEUE:   # second pass: groups skipped for disk are retried once
        ds = group[0]
        if (CLAIM / f"{ds}.done").exists():
            continue
        if claim(group):
            return group
        try:   # a skipped group is re-claimed by renaming its marker (atomic)
            os.rename(CLAIM / f"{ds}.skipped", CLAIM / f"{ds}.retried")
            return group
        except FileNotFoundError:
            continue
    return None


def gpu_worker(gpu):
    gpu = int(gpu)
    while True:
        lock = acquire(gpu)   # lock first, then claim, so a waiting worker holds no dataset
        try:
            group = next_group()
            if group is None:
                break
            ds = group[0]
            while any(info(m) is None for m in group):
                time.sleep(60)
            it = info(ds)
            need = (it["n_fit"] + it["n_eval"]) * it["channels"] * KB_PER_CS / 1e6 + 10
            if free_gb() < need + 25:
                log(f"SKIP {group}: needs ~{need:.0f} GB, free {free_gb():.0f} GB")
                if not (CLAIM / f"{ds}.retried").exists():
                    (CLAIM / f"{ds}.skipped").write_text(f"need {need:.0f} GB free {free_gb():.0f} GB\n")
                continue
            log(f"gpu{gpu} start {group} (need ~{need:.0f} GB, free {free_gb():.0f} GB)")
            for m in group:
                if m in SHARED:
                    from freeze_or_rocket.data_monster import link_cache
                    link_cache(m)
            cpu = None
            if not cpu_done(ds):   # disk (X10): CPU blocks are computed alongside the group's embedding
                fh = open(A4 / f"cpu_{ds}.log", "a")
                cpu = subprocess.Popen([PY, "scripts/02_embed.py", "--units", ds, "--what", "cpu"], cwd=ROOT, env=ENV,
                                       stdout=fh, stderr=subprocess.STDOUT)
            embed(ds, gpu)
            if cpu is not None:
                log(f"cpu {ds} rc={cpu.wait()} done={cpu_done(ds)}")
            for m in group:
                probes(m, gpu)
                if missing(m):
                    probes(m, gpu)
                log(f"probes {m} done; missing: {missing(m)}")
            if ds in LONG:
                rc = run([PY, "scripts/24_a4_r512.py", ds, "--gpu", str(gpu)], f"r512_{ds}.log")
                log(f"r512 {ds} rc={rc}")
            cleanup(group)
            (CLAIM / f"{ds}.done").write_text(time.strftime("%F %T") + "\n")
            log(f"gpu{gpu} done {group}")
        finally:
            release(lock)
        time.sleep(90)   # let other lock holders in
    release(lock)
    log(f"GPU_WORKER_DONE {gpu}")


if __name__ == "__main__":
    {"cpu": cpu_worker, "gpu": gpu_worker}[sys.argv[1]](sys.argv[2])
