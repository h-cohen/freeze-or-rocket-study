"""Shared helpers: config, manifest (config hash + git commit), logging."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "study.yaml"


def load_config() -> dict:
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def config_hash() -> str:
    return hashlib.sha256(CONFIG.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def manifest(extra: dict | None = None) -> dict:
    m = dict(config_hash=config_hash(), git_commit=git_commit(),
             time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if extra:
        m.update(extra)
    return m


def write_manifest(path: Path, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest(extra), indent=2))


# nvidia-smi index -> UUID. CUDA skips the faulty GPU 3 when numbering devices, so plain CUDA
# indices do not match nvidia-smi indices on this machine (DEVIATIONS A2). Always select by UUID.
GPU_UUID = {
    1: "GPU-d54a30ae-7b4d-cc41-7d72-7ebdaf0f4798",
    2: "GPU-a867db5d-e391-4ccc-825a-8443e68b59a3",
    4: "GPU-acdb7bbc-75c8-fe29-0597-7db4eaefb248",
    5: "GPU-21b34dcc-0659-c023-ebc5-79493108b99a",
    6: "GPU-7d513fa3-4201-a1b3-7d45-cdd984b56c57",
    7: "GPU-3e8744fb-7aff-6a5a-4d03-52ea0ae8b3a4",
}


def gpu_visible(index) -> str:
    """Value for CUDA_VISIBLE_DEVICES selecting nvidia-smi GPU ``index`` (never GPU 0)."""
    i = int(index)
    if i not in GPU_UUID:
        raise ValueError(f"GPU {i} not allowed")
    return GPU_UUID[i]
