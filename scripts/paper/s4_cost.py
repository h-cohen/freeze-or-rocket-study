"""Feature-extraction wall-clock per dataset: MiniRocket (CPU) versus each frozen encoder (GPU), 96 UCR datasets.

No new runs. Sources:
  - Per-dataset seconds logged by the main embedding run in each cache sidecar
    (data/emb/<dataset>__f0/<block>.json, field "seconds"): MiniRocket (fit on the capped train rows + transform
    of train and test; aeon, 10,000 kernels, CPU, n_jobs=16, Xeon Silver 4114) and the pretrained Mantis-8M,
    Mantis+, MantisV2, Chronos-2, TimesFM-2.5-200M and Toto-Open-Base-1.0 (one RTX 2080 Ti, forward pass only).
  - MOMENT-1-large and Chronos-T5-large were embedded in batched jobs whose sidecars hold only a batch total, so
    their per-dataset time is ESTIMATED as (series in dataset) x (ms per series), with ms per series the median of
    the one-off GPU timing on GunPoint, Yoga, Wafer, StarLightCurves and ElectricDevices
    (results/logs/timing_oneoff_{moment,chronos}.json, scripts/22_timing_moment_chronos.py; model load excluded).
Model loading (one-off, 1-45 s) is excluded for every method. The probe is the same for every arm and not counted.
Output: results/cost/extraction_seconds.csv (per dataset) and results/cost/summary.csv.
Usage: python scripts/paper/s4_cost.py [--emb DIR] [--logs DIR]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGGED = {"R": "MiniRocket", "mantis__pre": "Mantis-8M", "mantis_plus__pre": "Mantis+", "mantis_v2__pre": "MantisV2",
          "chronos2__pre": "Chronos-2", "timesfm__pre": "TimesFM-2.5-200M", "toto__pre": "Toto-Open-Base-1.0"}
ONEOFF = {"moment": "MOMENT-1-large", "chronos": "Chronos-T5-large"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default=os.environ.get("FREEZE_OR_ROCKET_EMB", str(ROOT / "data/emb")))
    ap.add_argument("--logs", default=str(ROOT / "results/logs"))
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from freeze_or_rocket.units import ucr_set

    rows = []
    for ds in ucr_set("audit_set"):
        for b, name in LOGGED.items():
            m = json.loads((Path(a.emb) / f"{ds}__f0" / f"{b}.json").read_text())
            rows.append(dict(dataset=ds, method=name, n_series=m["shape"][0], seconds=m["seconds"], source="logged"))
    d = pd.DataFrame(rows)
    nser = d[d.method == "MiniRocket"].set_index("dataset").n_series
    for k, name in ONEOFF.items():
        t = json.loads((Path(a.logs) / f"timing_oneoff_{k}.json").read_text())
        ms = float(np.median([r["ms_per_series"] for r in t if r["variant"] == "pre"]))
        d = pd.concat([d, pd.DataFrame(dict(dataset=nser.index, method=name, n_series=nser.to_numpy(),
                                            seconds=nser.to_numpy() * ms / 1000, source=f"estimated ({ms:.2f} ms/series)"))])
    out = ROOT / "results/cost"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "extraction_seconds.csv", index=False)
    R = d[d.method == "MiniRocket"].set_index("dataset").seconds
    summ = []
    for name, g in d.groupby("method"):
        g = g.set_index("dataset")
        ratio = g.seconds / R
        summ.append(dict(method=name, device="CPU (16 threads)" if name == "MiniRocket" else "GPU (RTX 2080 Ti)",
                         total_s=g.seconds.sum(), median_s_per_dataset=g.seconds.median(),
                         ms_per_series=1000 * g.seconds.sum() / g.n_series.sum(),
                         ratio_total_vs_MiniRocket=g.seconds.sum() / R.sum(),
                         median_ratio_per_dataset=ratio.median(), source=g.source.iloc[0]))
    s = pd.DataFrame(summ).sort_values("total_s")
    s.to_csv(out / "summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
