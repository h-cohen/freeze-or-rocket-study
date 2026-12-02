"""B2a (EXPLORATORY, X15): MiniRocket R for the <ds>_win units of the four original wearables, fitted on each
unit's cap rows (same function and settings as 02_embed --what cpu), and per-fold slices of the three Mantis
families (pretrained + twins) from <ds>__all. Only the blocks A2b uses."""
import sys
import time
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE.parent))
import b2_patch  # noqa: E402

b2_patch.apply()
E = import_module("02_embed")
from freeze_or_rocket.blocks import cache  # noqa: E402
from freeze_or_rocket.blocks.minirocket import minirocket  # noqa: E402
from freeze_or_rocket.pipeline import encoder_blocks  # noqa: E402
from freeze_or_rocket.units import get_unit, trackb_unit_keys  # noqa: E402

keys = trackb_unit_keys(b2_patch.WIN)
for k in keys:
    u = get_unit(*k)
    if not cache.exists(u.key, "R"):
        t0 = time.time()
        Z = minirocket(E.Xz_of(u), u.cap)
        cache.save(u.key, "R", Z, dict(seconds=time.time() - t0, label="EXPLORATORY B2a"))
        print(u.key, "R", Z.shape, flush=True)
for b in encoder_blocks(("mantis", "mantis_plus", "mantis_v2")):
    E.slice_folds(keys, b)
print("done")
