"""P6: metadata for univariate 2024 bake-off datasets not in our 96 (no scores).

Sources:
- aeon.datasets.tsc_datasets (redux, univariate, univariate_equal_length, ...) for the lists;
- data/eligible.csv (built by scripts/00_ucr.py) for the 96 and the 16 equal-length excluded;
- local .ts files in data/raw/ucr for the 16 (no download);
- aeon load_classification for the 15 new-archive + 15 reprocessed variants (download to
  data/new/p6_ucr, which is untracked).

Writes results/p6/heldout_ucr.csv. Rule set (configs/, reports/ucr_eligibility.md): equal length,
no missing values, T >= 16, >= 5 training series in every class.
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ucr"
DL = ROOT / "data" / "new" / "p6_ucr"
OUT = ROOT / "results" / "p6" / "heldout_ucr.csv"

NEW_ARCHIVE = [
    "AconityMINIPrinterLarge", "AconityMINIPrinterSmall", "AsphaltObstaclesUni",
    "AsphaltPavementTypeUni", "AsphaltRegularityUni", "Colposcopy", "Covid3Month_disc",
    "ElectricDeviceDetection", "FloodModeling1_disc", "FloodModeling2_disc",
    "FloodModeling3_disc", "KeplerLightCurves", "PhoneHeartbeatSound",
    "SharePriceIncrease", "Tools",
]
VARIANTS = {  # redux name -> (aeon loader name, original archive dataset)
    "AllGestureWiimoteX": ("AllGestureWiimoteX_eq", "AllGestureWiimoteX"),
    "AllGestureWiimoteY": ("AllGestureWiimoteY_eq", "AllGestureWiimoteY"),
    "AllGestureWiimoteZ": ("AllGestureWiimoteZ_eq", "AllGestureWiimoteZ"),
    "GestureMidAirD1": ("GestureMidAirD1_eq", "GestureMidAirD1"),
    "GestureMidAirD2": ("GestureMidAirD2_eq", "GestureMidAirD2"),
    "GestureMidAirD3": ("GestureMidAirD3_eq", "GestureMidAirD3"),
    "GesturePebbleZ1": ("GesturePebbleZ1_eq", "GesturePebbleZ1"),
    "GesturePebbleZ2": ("GesturePebbleZ2_eq", "GesturePebbleZ2"),
    "PLAID": ("PLAID_eq", "PLAID"),
    "PickupGestureWiimoteZ": ("PickupGestureWiimoteZ_eq", "PickupGestureWiimoteZ"),
    "ShakeGestureWiimoteZ": ("ShakeGestureWiimoteZ_eq", "ShakeGestureWiimoteZ"),
    "DodgerLoopDay": ("DodgerLoopDay_nmv", "DodgerLoopDay"),
    "DodgerLoopGame": ("DodgerLoopGame_nmv", "DodgerLoopGame"),
    "DodgerLoopWeekend": ("DodgerLoopWeekend_nmv", "DodgerLoopWeekend"),
    "MelbournePedestrian": ("MelbournePedestrian_nmv", "MelbournePedestrian"),
}


def describe(X, y):
    try:
        X = np.asarray(X, dtype=float)
    except ValueError:  # ragged
        lengths = [np.asarray(x).shape[-1] for x in X]
        counts = np.unique(y, return_counts=True)[1]
        return dict(T=int(min(lengths)), T_min=int(min(lengths)), T_max=int(max(lengths)),
                    equal_length=False,
                    missing=bool(any(np.isnan(np.asarray(x, dtype=float)).any() for x in X)),
                    n_classes=int(counts.size), n_train=int(len(y)),
                    min_class_train=int(counts.min()))
    if X.ndim == 3:
        lengths = [X.shape[2]] * X.shape[0]
        missing = bool(np.isnan(X).any())
    else:  # list of 2-D arrays
        lengths = [np.asarray(x).shape[-1] for x in X]
        missing = bool(any(np.isnan(np.asarray(x)).any() for x in X))
    counts = np.unique(y, return_counts=True)[1]
    T = lengths[0] if len(set(lengths)) == 1 else int(min(lengths))
    return dict(T=T, T_min=int(min(lengths)), T_max=int(max(lengths)),
                equal_length=len(set(lengths)) == 1, missing=missing,
                n_classes=int(counts.size), n_train=int(len(y)),
                min_class_train=int(counts.min()))


def eligible(d):
    fails = []
    if not d["equal_length"]:
        fails.append("unequal_length")
    if d["missing"]:
        fails.append("missing_values")
    if d["T"] < 16:
        fails.append("T<16")
    if d["min_class_train"] < 5:
        fails.append("min_class_train<5")
    return ";".join(fails)


def load_local(name, split):
    from aeon.datasets._data_loaders import load_from_ts_file
    return load_from_ts_file(str(RAW / name / f"{name}_{split.upper()}.ts"), return_meta_data=False)


def load_remote(loader, split):
    from aeon.datasets import load_classification
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, y = load_classification(loader, split=split, extract_path=str(DL))
    return X, y


def row(name, group, loader, kind, exposure, source, note=""):
    try:
        if kind == "local":
            Xtr, ytr = load_local(loader, "train")
            Xte, yte = load_local(loader, "test")
        else:
            Xtr, ytr = load_remote(loader, "train")
            Xte, yte = load_remote(loader, "test")
    except Exception as exc:  # noqa: BLE001
        return dict(dataset=name, group=group, aeon_loader=loader, status="LOAD_FAIL",
                    error=f"{type(exc).__name__}: {exc}"[:200], exposure=exposure,
                    exposure_source=source, note=note)
    a, b = describe(Xtr, ytr), describe(Xte, yte)
    d = dict(T=a["T"], T_min=min(a["T_min"], b["T_min"]), T_max=max(a["T_max"], b["T_max"]),
             equal_length=a["equal_length"] and b["equal_length"] and a["T"] == b["T"],
             missing=a["missing"] or b["missing"], n_classes=a["n_classes"],
             n_train=a["n_train"], n_test=b["n_train"], min_class_train=a["min_class_train"])
    fail = eligible(d)
    return dict(dataset=name, group=group, aeon_loader=loader, status="OK",
                download="tsc.com via aeon load_classification" if kind == "remote"
                else "data/raw/ucr (already local)",
                n_classes=d["n_classes"], n_train=d["n_train"], n_test=d["n_test"],
                length=d["T"], length_min=d["T_min"], length_max=d["T_max"],
                equal_length=d["equal_length"], missing=d["missing"],
                min_class_train=d["min_class_train"], in_our_96="False",
                eligible=(fail == ""), eligibility_fail=fail or "none",
                exposure=exposure, exposure_source=source, note=note)


def main():
    import aeon.datasets.tsc_datasets as t  # noqa: PLC0415

    audit = {r["name"] for r in csv.DictReader(open(ROOT / "data" / "eligible.csv"))
             if r["audit_set"] == "True"}
    extra = sorted(set(t.univariate_equal_length) - audit)
    assert len(extra) == 16, len(extra)
    assert set(NEW_ARCHIVE) <= set(t.redux)
    assert set(VARIANTS) <= set(t.redux)

    UCR_EXP = "exposed: UCR archive train splits are in the Mantis-8M corpus and in MOMENT's Time Series Pile"
    SRC_UCR = ("Mantis 2502.15637 v1 Sec. 2.4 ('UCR'); MOMENT 2402.03885 v3 App. E Table 16 "
               "(all 128 UCR); reports/exposure.md")
    NEW_EXP = "not named in any documented corpus of the 5 primary encoders or A1 (Mantis+/V2 synthetic only)"
    SRC_NEW = ("not named in 2502.15637 v1 Sec. 2.4; 2402.03885 v3 App. E Tables 10-16; 2403.07815 v3 "
               "App. B Table 3; GIFT-Eval 2410.10393 App. E (Chronos-2/TimesFM/Toto source); "
               "2602.17868 v1 (CauKer synthetic)")

    rows = []
    for n in extra:
        rows.append(row(n, "ucr112_not_in_96", n, "local", UCR_EXP, SRC_UCR,
                        "in bake-off 112; excluded from our 96 (min_class_train<5)"))
    for n in NEW_ARCHIVE:
        rows.append(row(n, "new_archive_2024", n, "remote", NEW_EXP, SRC_NEW,
                        "one of the 15 genuinely new univariate datasets (Table 1)"))
    for n, (loader, orig) in VARIANTS.items():
        rows.append(row(n, "reprocessed_variant", loader, "remote", UCR_EXP, SRC_UCR,
                        f"bake-off reprocessing (_eq padded / _nmv missing rows dropped) of {orig}, "
                        "which is in the UCR archive"))

    fields = ["dataset", "group", "aeon_loader", "status", "error", "download", "n_classes",
              "n_train", "n_test", "length", "length_min", "length_max", "equal_length",
              "missing", "min_class_train",
              "in_our_96", "eligible", "eligibility_fail", "exposure", "exposure_source", "note"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print("rows", len(rows), "->", OUT)
    for r in rows:
        print(r.get("group"), r["dataset"], r["status"], r.get("n_classes"), r.get("n_train"),
              r.get("length"), r.get("equal_length"), r.get("eligible"), r.get("eligibility_fail"),
              r.get("error", ""))


if __name__ == "__main__":
    main()
