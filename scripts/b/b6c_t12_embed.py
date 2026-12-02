"""B6c (EXPLORATORY, DEVIATIONS X16): the earlier in-house encoder (T12, in-house from ../decomp) + 5 twins,
outside the primary family, through the current protocol.

Checkpoint (read-only): ../decomp/results/models/<unit>__p4_seed0.pt (the in-house seed-0 encoder that decomp's
T12 evaluation uses for seed 0; key "model", prefix "encoder."). It was trained per unit on that unit's fit set
in decomp. The unit must be identical in both repos: the raw fit and eval series of the audit unit are asserted
equal to decomp's before embedding; a unit that differs is skipped and logged.
Input: decomp's own input rule, features.full_normalise (per series and channel z-normalisation, series trimmed
to T % 4 == 0) on the audit unit's raw series. Embedding: decomp encoder.embed (128-d).
Twins: decomp encoder.Encoder(c_in) built under torch.manual_seed(s), s in 0, 7, 42, 123, 2026 (its default
init); no state loaded. Blocks t12__pre, t12__twin<s> in the block cache. CPU only.
Python bytecode is not written into ../decomp (sys.dont_write_bytecode).
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEC = ROOT.parent / "decomp"
sys.path.insert(0, str(ROOT / "src"))


def main():
    import importlib.util
    import torch
    torch.set_num_threads(4)

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
    enc = load("dec_encoder", DEC / "src/decomp/encoder.py")
    feat = load("dec_features", DEC / "src/decomp/features.py")
    from freeze_or_rocket.blocks import cache
    from freeze_or_rocket.pipeline import TWIN_SEEDS
    from freeze_or_rocket.units import all_unit_keys, get_unit
    sys.path.insert(0, str(DEC / "src"))
    from decomp.units import get_unit as dget
    keys = all_unit_keys("A") + all_unit_keys("B")
    log = ROOT / "results" / "b6" / "b6c_units.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds, fold in keys:
        key = f"{ds}__f{fold}"
        ck = DEC / "results" / "models" / f"{key}__p4_seed0.pt"
        if not ck.exists():
            continue
        u = get_unit(ds, fold)
        try:
            du = dget(ds, fold)
            same = (u.XF.shape == du.XF.shape and u.XE.shape == du.XE.shape and np.array_equal(u.XF, du.XF)
                    and np.array_equal(u.XE, du.XE) and np.array_equal(u.yF, du.yF))
        except Exception as e:
            same = False
            print(key, "decomp unit failed", repr(e))
        rows.append(dict(unit=key, identical_unit=same))
        if not same:
            print(key, "unit differs between repos: skipped", flush=True)
            continue
        X = feat.full_normalise(np.concatenate([u.XF, u.XE], 0))
        st = torch.load(ck, map_location="cpu", weights_only=False)
        st = {k[len("encoder."):]: v for k, v in st["model"].items() if k.startswith("encoder.")}
        for var in ["pre"] + [f"twin{s}" for s in TWIN_SEEDS]:
            name = f"t12__{var}"
            if cache.exists(key, name):
                continue
            if var == "pre":
                e = enc.Encoder(X.shape[1]); e.load_state_dict(st)
            else:
                torch.manual_seed(int(var[4:])); e = enc.Encoder(X.shape[1])
            e.eval()
            t0 = time.time()
            Z = enc.embed(e, X, dev="cpu")
            cache.save(key, name, Z.astype(np.float32), dict(checkpoint=str(ck.relative_to(ROOT.parent)),
                                                            variant=var, seconds=time.time() - t0,
                                                            label="EXPLORATORY B6c"))
        print(key, "done", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(log, index=False)


if __name__ == "__main__":
    main()
