"""A4 (DEVIATIONS X10): `02_embed.py --what cpu` with a smaller transform batch, for memory only.

At T = 47,998 (AudioMNIST) the Hydra transform of a 1,000-series batch peaked near 180 GB and the CPU job
was killed (SIGKILL) twice. Every reference transformer maps each series independently; on random data
(300 x 700, fitted on 200 rows) Hydra, MultiRocket, Catch22 and QUANT gave bitwise-identical outputs with
batch 1000 and 37. Usage: cpu_small_batch.py <dataset> [batch]
"""
import functools
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from freeze_or_rocket.blocks import minirocket, reference  # noqa: E402

ds, batch = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
small = functools.partial(minirocket.transform_batched, batch=batch)
reference.transform_batched = small
minirocket.transform_batched = small
E = import_module("02_embed")
sys.argv = ["02_embed.py", "--units", ds, "--what", "cpu"]
print(f"transform batch {batch}", flush=True)
E.main()
