"""B2 (EXPLORATORY, DEVIATIONS X15): runtime registration of the B2 units, without editing src/ (shared code).

  <ds>_win  (B2a) the A2b window split of the four original wearables: data/splits/<ds>_win.json written by
            audit.data_new.make_window_splits (unchanged code). Encoder blocks are row slices of <ds>__all,
            as A2b (units.base_dataset already maps "<ds>_win" -> "<ds>").
  <ds>_raw  (B2b) the subject split of <ds> (data/splits/<ds>_raw.json = copy of <ds>.json) on the same windows
            WITHOUT per-window z-normalisation: data/emb/<ds>_raw__all/series.npy and
            data/emb/<ds>_raw__f<k>/series.npy hold the raw cached windows (float32), so every block
            (MiniRocket, references, encoders) reads un-normalised input. Encoders keep their own internal
            scaling (it is part of the model). data_har.load("<ds>_raw") reads the "<ds>" cache.
Call apply() before importing 02_embed / audit.pipeline users.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ORIG = ("uci_har", "mhealth", "harth", "wisdm")
WIN = tuple(f"{d}_win" for d in ORIG)
RAW = tuple(f"{d}_raw" for d in ORIG)


def apply():
    from freeze_or_rocket import data_har, units
    if getattr(units, "_B2_PATCHED", False):
        return
    units.TRACK_B = tuple(units.TRACK_B) + WIN + RAW
    # as the A3 datasets (X9): encoder blocks of <ds>_raw are row slices of <ds>_raw__all (no per-fold copy),
    # QUANT and MultiRocket are computed in the probe run from the unit's (raw) series; same numbers.
    units.LAZY_DATASETS = tuple(units.LAZY_DATASETS) + RAW
    _load = data_har.load
    data_har.load = lambda name, root: _load(name[:-4] if name.endswith("_raw") else name, root)
    units._B2_PATCHED = True
    if "02_embed" in sys.modules:
        sys.modules["02_embed"].TRACK_B = units.TRACK_B
        sys.modules["02_embed"].LAZY_DATASETS = units.LAZY_DATASETS


def prepare_raw():
    """Split copies and raw series files for the <ds>_raw units (idempotent)."""
    apply()
    from freeze_or_rocket import data_har, units
    for ds in ORIG:
        sp = ROOT / "data" / "splits" / f"{ds}_raw.json"
        if not sp.exists():
            j = json.loads((ROOT / "data" / "splits" / f"{ds}.json").read_text())
            j["dataset"] = f"{ds}_raw"
            j["b2b_note"] = f"copy of {ds}.json; B2b: no per-window z-normalisation (DEVIATIONS X15)"
            sp.write_text(json.dumps(j, indent=1))
        X = np.asarray(data_har.load(ds, ROOT)["X"], np.float32)
        p = ROOT / "data" / "emb" / f"{ds}_raw__all" / "series.npy"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, X)
        for k, _ in [(k, None) for d, k in units.trackb_unit_keys((f"{ds}_raw",))]:
            q = ROOT / "data" / "emb" / f"{ds}_raw__f{k}" / "series.npy"
            if not q.exists():
                q.parent.mkdir(parents=True, exist_ok=True)
                np.save(q, X[units.fold_rows(f"{ds}_raw", k)])
