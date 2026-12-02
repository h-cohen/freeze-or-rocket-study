"""T6 / G0 item 2: probe sanity on synthetic data. Prints PASS or FAIL; writes results/synthetic.json.

Checks (AMENDMENT 3; n = 5 labels per class, mean over draws 0-9, linear probe of section 6.4):
 (a) R + planted(gamma = 0) changes accuracy by less than 1 point;
 (b) R + planted(gamma = 8) raises accuracy by at least 3 points;
 (c) mean chosen w at gamma = 8 is below the mean chosen w at gamma = 0.
gamma = 2, 4 descriptive. Failure handling: (b) fails and the gamma = 8 block alone > 90% -> probe at
fault, stop; gamma = 8 block alone < 90% -> block built wrongly, fix code.
Also reported for n = 1, 10, 20 (descriptive).
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")  # 40 BLAS threads make eigh ~100x slower here

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.blocks.minirocket import minirocket  # noqa: E402
from freeze_or_rocket.common import ROOT, load_config, manifest  # noqa: E402
from freeze_or_rocket.pipeline import GramSet, UnitProbe, prepared_block  # noqa: E402
from freeze_or_rocket.prepare import BlockPrep, znorm  # noqa: E402
from freeze_or_rocket.synthetic import synthetic_unit  # noqa: E402


def main():
    cfg = load_config()
    dev = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1") else None
    u = synthetic_unit(cfg["synthetic"])
    Xz = znorm(np.concatenate([u.XF, u.XE]))
    Z = minirocket(Xz, u.cap)
    Rp = BlockPrep.fit(Z[u.cap]).transform(Z)
    up = UnitProbe(u, Rp, device=dev, budgets=(1, 5, 10, 20))
    res = {}
    rowsR, _ = up.run(None)
    G = (0, 0.5, 1, 2, 4, 8)  # 0.5, 1 descriptive (A11)
    for c in G:
        Xp, meta = prepared_block(u, f"planted__g{c}")
        rows, _ = up.run(GramSet(Xp, up.P, up.Erows, dev), arms=("alone", "fused"))
        res[c] = rows
    out = {"manifest": manifest(), "by_n": {}}
    ok_all = True
    for n in ("1", "5", "10", "20"):
        accR = np.mean([r["acc"] for r in rowsR if r["n"] == n])
        d = {"acc_R": accR}
        for c, rows in res.items():
            f = [r for r in rows if r["n"] == n and r["arm"] == "fused"]
            a = [r for r in rows if r["n"] == n and r["arm"] == "alone"]
            d[f"c{c}"] = dict(acc_fused=np.mean([r["acc"] for r in f]), acc_alone=np.mean([r["acc"] for r in a]),
                              B_pts=100 * (np.mean([r["acc"] for r in f]) - accR),
                              mean_w=np.mean([r["w"] for r in f]))
        out["by_n"][n] = d
    d5 = out["by_n"]["5"]
    checks = {
        "a_noise_abs_change_lt_1pt": bool(abs(d5["c0"]["B_pts"]) < 1.0),
        "b_gamma8_gain_ge_3pt": bool(d5["c8"]["B_pts"] >= 3.0),
        "c_w_gamma8_below_w_gamma0": bool(d5["c8"]["mean_w"] < d5["c0"]["mean_w"]),
    }
    out["checks"] = checks
    ok_all = all(checks.values())
    out["result"] = "PASS" if ok_all else "FAIL"
    if not checks["b_gamma8_gain_ge_3pt"]:
        out["failure_case"] = ("probe at fault: stop" if d5["c8"]["acc_alone"] > 0.90
                               else "gamma=8 block alone < 90%: block built wrongly, fix code")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "synthetic.json").write_text(json.dumps(out, indent=1, default=float))
    for n, d in out["by_n"].items():
        print(f"n={n} acc_R={d['acc_R']:.3f} " + " ".join(
            f"c{c}: B={d[f'c{c}']['B_pts']:+.2f} w={d[f'c{c}']['mean_w']:.2f} alone={d[f'c{c}']['acc_alone']:.2f}"
            for c in G))
    print(checks)
    print("G0 item 2:", out["result"], out.get("failure_case", ""))


if __name__ == "__main__":
    main()
