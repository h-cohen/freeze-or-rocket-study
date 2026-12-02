"""Part D (X2): download UEA multivariate datasets (official train/test) and record size metadata only.
No model, probe or accuracy. Output: data/uea/<name>/{X_train,y_train,X_test,y_test}.npy (equal length
only) and data/uea/metadata.csv."""
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freeze_or_rocket.common import ROOT  # noqa: E402

UEA30 = ["ArticularyWordRecognition", "AtrialFibrillation", "BasicMotions", "CharacterTrajectories", "Cricket",
         "DuckDuckGeese", "EigenWorms", "Epilepsy", "ERing", "EthanolConcentration", "FaceDetection",
         "FingerMovements", "HandMovementDirection", "Handwriting", "Heartbeat", "InsectWingbeat",
         "JapaneseVowels", "Libras", "LSST", "MotorImagery", "NATOPS", "PenDigits", "PEMS-SF", "PhonemeSpectra",
         "RacketSports", "SelfRegulationSCP1", "SelfRegulationSCP2", "SpokenArabicDigits", "StandWalkJump",
         "UWaveGestureLibrary"]
D = ROOT / "data" / "uea"


def main():
    from aeon.datasets import load_classification
    rows = []
    for name in UEA30:
        try:
            out = D / name
            Xtr, ytr = load_classification(name, split="train", extract_path=str(D / "_raw"))
            Xte, yte = load_classification(name, split="test", extract_path=str(D / "_raw"))
            eq = isinstance(Xtr, np.ndarray) and isinstance(Xte, np.ndarray) and Xtr.shape[2] == Xte.shape[2]
            r = dict(name=name, equal_length=bool(eq), n_train=len(ytr), n_test=len(yte),
                     n_classes=len(np.unique(np.concatenate([ytr, yte]))))
            if eq:
                r.update(channels=Xtr.shape[1], length=Xtr.shape[2])
                out.mkdir(parents=True, exist_ok=True)
                for k, v in dict(X_train=Xtr.astype(np.float32), y_train=ytr, X_test=Xte.astype(np.float32),
                                 y_test=yte).items():
                    np.save(out / f"{k}.npy", v)
            else:
                r.update(channels=Xtr[0].shape[0], length=max(x.shape[1] for x in list(Xtr) + list(Xte)))
            rows.append(r)
            print(r, flush=True)
        except Exception as e:
            traceback.print_exc()
            rows.append(dict(name=name, error=repr(e)[:200]))
    pd.DataFrame(rows).to_csv(D / "metadata.csv", index=False)


if __name__ == "__main__":
    main()
