"""T3: build Track B caches and split files; --check prints the audit.

Usage: python scripts/00_har.py --check [--dataset NAME] [--rebuild]
Output also written to results/logs/har_check.txt (or har_check_<NAME>.txt with --dataset).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket import data_har as H  # noqa: E402
from freeze_or_rocket.common import ROOT, load_config, config_hash, git_commit  # noqa: E402


def check_config():
    tb = load_config()["track_b"]
    assert tb["window"] == H.WIN and tb["max_windows_per_subject"] == H.CAP
    assert tb["window_cap_seed"] == H.CAP_SEED and tb["fold_seed"] == H.FOLD_SEED
    assert tb["wisdm_gap_seconds"] == H.WISDM_GAP_S and tb["min_pure_fit_per_class"] == H.MIN_PURE_FIT
    assert tb["inner_val_subject_frac"] == H.INNER_FRAC and tb["inner_val_seed"] == H.INNER_SEED
    for k, v in H.FOLD_SIZES.items():
        assert tb["datasets"][k]["fold_sizes"] == v, k


def report(name, rebuild, out):
    log = []
    if rebuild or not H.cache_path(name, ROOT).exists():
        H.build_cache(name, ROOT, log=log)
    import json
    sp = H.make_splits(name, ROOT)
    sj = json.loads(Path(sp).read_text())
    d = H.load(name, ROOT)
    p = lambda s="": out.append(s)
    p(f"===== {name}  channels={list(d['channels'])}")
    for ln in log:
        p("  [parse] " + ln)
    p(f"  classes={[f'{c}:{n}' for c, n in zip(d['classes'], d['class_names'])]}")
    p(f"  windows={len(d['subject'])} pure={int(d['pure'].sum())} subjects={len(sj['subjects'])} "
      f"X={d['X'].shape} {d['X'].dtype} nan={int(np.isnan(d['X']).sum())}")
    fold_of = {}
    for f in sj["folds"]:
        for s in f["eval_subjects"]:
            fold_of[s] = f["fold"]
    p("  subject  windows  pure  eval_fold  class_counts(pure)")
    for s in sj["subjects"]:
        m = d["subject"] == s
        cc = Counter(d["label"][m & d["pure"]].tolist())
        p(f"  {s:>7} {int(m.sum()):>8} {int((m & d['pure']).sum()):>5} {fold_of.get(s, '-'):>10}  "
          f"{dict(sorted(cc.items()))}")
    for f in sj["folds"]:
        p(f"  fold {f['fold']}: n_fit={len(f['fit_subjects'])} n_eval={len(f['eval_subjects'])} "
          f"eval={f['eval_subjects']} inner_val={f['inner_val_subjects']}")
        p(f"     probe_classes={f['probe_classes']} dropped={f['dropped_classes']}")
    p(f"  split file: {sp}")
    p()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dataset", choices=H.DATASETS)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    check_config()
    names = [a.dataset] if a.dataset else list(H.DATASETS)
    out = [f"config_hash={config_hash()} commit={git_commit()}", ""]
    for n in names:
        try:
            report(n, a.rebuild, out)
        except Exception as e:  # log, continue
            import traceback
            out.append(f"===== {n} FAILED: {e!r}\n{traceback.format_exc()}")
    text = "\n".join(out)
    print(text)
    if a.check:
        lp = ROOT / "results" / "logs" / ("har_check.txt" if not a.dataset else f"har_check_{a.dataset}.txt")
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(text + "\n")


if __name__ == "__main__":
    main()
