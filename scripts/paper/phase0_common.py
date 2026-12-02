"""Shared helpers for the Phase 0 item scripts (spec `experiments/specs/phase0_2026-11-25c.md`).

Used by p4_baselines.py, p1_power.py, p5_late_fusion.py, p2_readouts.py. Nothing here computes a
score on its own; the settings of record are DEVIATIONS X24 (+ its P1 addendum) and the spec.

This module imports only the standard library at import time on purpose: the item scripts must set
the BLAS thread environment variables BEFORE numpy is first imported (`set_thread_env(threads_from_argv())`).
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase0"
FROZEN_WEIGHTS = RESULTS / "p3" / "p3_frozen_weights.csv"
ENCODERS = ("moment", "mantis", "mantis_plus", "mantis_v2", "chronos")
TWINS = (0, 7, 42, 123, 2026)
DEPTH_FRACS = (0.25, 0.5, 0.75, 1.0)
N_DRAWS = 10
NBUDGET = 5
ALLOWED_GPUS = ("GPU-21b34dcc-0659-c023-ebc5-79493108b99a",
                "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
                "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4")


# ---------------------------------------------------------------------------------- threads / timing
def threads_from_argv(default: int = 1, argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if a.startswith("--threads="):
            return int(a.split("=", 1)[1])
    return int(default)


def set_thread_env(threads: int) -> None:
    """BLAS/OpenMP thread count. Must run before numpy is imported to take effect."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = str(int(threads))


class Elapsed:
    """Wall and CPU seconds for a block: ``with Elapsed() as t: ...`` then ``t.wall``, ``t.cpu``."""

    def __enter__(self):
        self._w0, self._c0 = time.perf_counter(), time.process_time()
        self.wall = self.cpu = 0.0
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self._w0
        self.cpu = time.process_time() - self._c0
        return False


class CapReached(RuntimeError):
    """Stop rule: the next unit would exceed the item's X24 cap. Raised before a unit starts."""


class Budget:
    """Per-item X24 stop rule. Caps are real device time; the check runs before a new unit only.

    ``check(est)`` raises CapReached when ``used + est`` exceeds the cap. ``est`` is the largest
    per-unit cost measured so far (or the X24 prior for the first unit), so no unit is started that
    the remaining budget may not cover.
    """

    def __init__(self, cap_hours: float, label: str = "", gpu_cap_hours: float | None = None):
        self.cap_s = float(cap_hours) * 3600.0
        self.gpu_cap_s = None if gpu_cap_hours is None else float(gpu_cap_hours) * 3600.0
        self.label = label
        self.wall = self.cpu = self.gpu = 0.0
        self.n_units = 0

    def add(self, wall: float = 0.0, cpu: float = 0.0, gpu: float = 0.0) -> None:
        self.wall += float(wall)
        self.cpu += float(cpu)
        self.gpu += float(gpu)
        self.n_units += 1

    def check(self, est_cpu: float = 0.0, est_gpu: float = 0.0) -> None:
        if self.cap_s > 0 and self.cpu + float(est_cpu) > self.cap_s:
            raise CapReached(
                f"{self.label}: CPU cap would be exceeded: used {self.cpu / 3600.0:.3f} h + next unit "
                f"{float(est_cpu) / 3600.0:.3f} h > cap {self.cap_s / 3600.0:.3f} h")
        if self.gpu_cap_s is not None and self.gpu + float(est_gpu) > self.gpu_cap_s:
            raise CapReached(
                f"{self.label}: GPU cap would be exceeded: used {self.gpu / 3600.0:.3f} h + next unit "
                f"{float(est_gpu) / 3600.0:.3f} h > cap {self.gpu_cap_s / 3600.0:.3f} h")

    def summary(self) -> dict:
        return dict(units=self.n_units, wall_s=round(self.wall, 3), cpu_s=round(self.cpu, 3),
                    cpu_h=round(self.cpu / 3600.0, 4), gpu_s=round(self.gpu, 3),
                    gpu_h=round(self.gpu / 3600.0, 4), cap_cpu_h=round(self.cap_s / 3600.0, 3),
                    cap_gpu_h=None if self.gpu_cap_s is None else round(self.gpu_cap_s / 3600.0, 3))


def unit_line(item: str, unit: str, wall: float, cpu: float, gpu: float = 0.0, **extra) -> str:
    parts = [f"UNIT item={item}", f"unit={unit}", f"wall_s={wall:.3f}", f"cpu_s={cpu:.3f}"]
    if gpu:
        parts.append(f"gpu_s={gpu:.3f}")
    parts += [f"{k}={v}" for k, v in extra.items()]
    line = " ".join(parts)
    print(line, flush=True)
    return line


# ---------------------------------------------------------------------------------- data / settings
def audit_datasets() -> list[str]:
    """The 96 UCR audit-set datasets (sorted), from data/eligible.csv."""
    from freeze_or_rocket.units import ucr_set

    names = ucr_set("audit_set")
    assert len(names) == 96, len(names)
    return names


def frozen_weights(path: Path | None = None) -> dict[tuple[str, str], float]:
    """P3 frozen block weight per (family, kind); kind is "pre" or "twin". Asserts the frozen file."""
    path = FROZEN_WEIGHTS if path is None else Path(path)
    out: dict[tuple[str, str], float] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["kind"] in ("pre", "twin"):
                w = float(row["w_frozen"])
                assert 0.0 <= w <= 1.0, (row["family"], row["kind"], w)
                out[(row["family"], row["kind"])] = w
    assert sorted(out) == sorted([(f, k) for f in ENCODERS for k in ("pre", "twin")]), sorted(out)
    return out


def depth_layers(n_layers: int, fracs=DEPTH_FRACS) -> list[int]:
    """0-based block index closest to each depth fraction (X24 convention; no final norm implied)."""
    assert n_layers >= 1
    return [max(0, min(n_layers - 1, int(round(f * n_layers)) - 1)) for f in fracs]


def guarded_prepare(Z, fit_rows):
    """BlockPrep with the Phase 0 numerical guard. Returns (prepared, prep, n_dropped_by_guard)."""
    from freeze_or_rocket.prepare import BlockPrep

    bp, dropped = BlockPrep.fit_guarded(Z[fit_rows])
    Xp = bp.transform(Z)
    assert Xp.shape[0] == Z.shape[0] and Xp.shape[1] == bp.width, (Xp.shape, Z.shape, bp.width)
    assert Xp.shape[1] > 0, "numerical guard removed every component"
    assert bool(np_isfinite(Xp)), "non-finite prepared block"
    return Xp, bp, dropped


def guarded_block(u, name):
    """A committed/pipeline block through the Phase 0 guard (X24 addendum ruling 4: every Phase 0
    block). Returns (prepared, n_dropped_by_guard, meta). For committed-row repros use
    ``pipeline.prepared_block`` (unguarded, as stored) and report the guarded count next to it."""
    from freeze_or_rocket.pipeline import raw_block

    Z, meta = raw_block(u, name)
    Xp, bp, dropped = guarded_prepare(Z, u.cap)
    meta = dict(meta, width=bp.width)
    return Xp, dropped, meta


def np_isfinite(X) -> bool:
    import numpy as np

    return bool(np.isfinite(X).all())


# ---------------------------------------------------------------------------------- CSV I/O
def _lock_path(path: Path) -> Path:
    """Cross-process lock file for one results CSV, kept outside the repo so nothing is committed."""
    p = Path(path).resolve()
    d = Path("/tmp/freeze_or_rocket/phase0_locks")
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(str(p).encode()).hexdigest()[:16] + ".lock")


@contextlib.contextmanager
def csv_lock(path: Path, exclusive: bool = True):
    """flock on a results CSV's lock file so sharded processes never interleave rows.

    Sharding (X24 addendum 2026-11-26) runs several processes that append to the same per-unit
    CSV; each append is one whole block of rows, and a reader must not see a half-written block.
    """
    import fcntl

    fd = os.open(_lock_path(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to a CSV, writing the header from the first row when the file is new.

    Columns of an existing file are reused and checked; a mismatched row is an error, never a
    silent reshape. The whole block is written under an exclusive lock (sharded runs).
    """
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with csv_lock(path):
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
            if new:
                w.writeheader()
            else:
                with open(path, newline="") as g:
                    header = next(csv.reader(g))
                assert header == cols, f"{path}: header mismatch {header} vs {cols}"
            for r in rows:
                assert list(r.keys()) == cols, f"{path}: row key mismatch"
                w.writerow(r)


def read_column(path: Path, columns: list[str]):
    """Read selected columns of a CSV into a list of dicts (strings as stored)."""
    import pandas as pd

    df = pd.read_csv(path, usecols=columns)
    return df


def done_keys(path: Path, key: str) -> set[str]:
    """Set of already-finished unit keys in a per-unit CSV (resumability). Read under a shared lock."""
    import pandas as pd

    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return set()
    with csv_lock(path, exclusive=False):
        return set(pd.read_csv(path, usecols=[key])[key].astype(str).unique())


def write_csv(path: Path, rows: list[dict]) -> None:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def points(x):
    """Fraction -> accuracy points (the paper's unit)."""
    import numpy as np

    return np.asarray(x, np.float64) * 100.0


# ---------------------------------------------------------------------------------- GPU locking
def check_gpu_uuid(uuid: str) -> None:
    if uuid not in ALLOWED_GPUS:
        raise ValueError(f"unapproved GPU UUID {uuid!r}; allowed: {list(ALLOWED_GPUS)}")


def gpu_free(uuid: str, max_used_mib: int = 1024, min_util: int = 0) -> tuple[bool, str]:
    """Spec rule: take a GPU only when free (< 1024 MiB used, 0% utilisation)."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
             "-i", uuid], capture_output=True, text=True, timeout=30)
    except Exception as e:  # noqa: BLE001 - report, never guess
        return False, f"nvidia-smi failed: {e!r}"
    if out.returncode != 0:
        return False, f"nvidia-smi -i {uuid} rc={out.returncode}: {out.stderr.strip()[:200]}"
    txt = out.stdout.strip().splitlines()[0]
    used, util = (int(float(v)) for v in txt.split(","))
    ok = used < max_used_mib and util <= min_util
    return ok, f"{uuid}: memory.used={used} MiB utilization={util}%"


def acquire_gpu(uuid: str, lock_dir: Path | None = None, wait_free: bool = False,
                allow_busy: bool = False) -> Path:
    """Validate the UUID, check the device is free, take results/logs/gpu_locks/<uuid>.lock.

    Returns the lock path; the caller must call ``release_gpu`` in a finally block.
    """
    check_gpu_uuid(uuid)
    ok, msg = gpu_free(uuid)
    print(f"GPU check {msg}", flush=True)
    if not ok and not allow_busy:
        raise RuntimeError(f"GPU not free ({msg}); refusing to start. wait_free/--allow-busy is opt-in.")
    if not ok and allow_busy:
        print("WARNING: starting on a busy GPU because --allow-busy was given", flush=True)
    lock_dir = (ROOT / "results" / "logs" / "gpu_locks") if lock_dir is None else Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_dir / f"{uuid}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}".encode())
    os.close(fd)
    return lock


def release_gpu(lock: Path) -> None:
    Path(lock).unlink(missing_ok=True)


def gpu_seconds(fn):
    """Run ``fn()`` and return (result, GPU seconds) with a synchronise around it (CUDA only)."""
    import torch

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0
