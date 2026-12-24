"""Étape 2 : entraînement des modèles ML classiques (HOG+SVM, LBP+HSV+RF, fusion+boosting)."""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import ml, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=ml.ML_MODELS)
    ap.add_argument("--max-train", type=int, default=None, help="plafond global d'exemples d'entraînement")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    tr, va = np.load(Path(a.data) / "patches_train.npz"), np.load(Path(a.data) / "patches_val.npz")
    Xtr, ytr, Xva, yva = tr["X"], tr["y"].astype(int), va["X"], va["y"].astype(int)
    Path(a.out).mkdir(exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for name in a.models:
        cap = min(filter(None, [a.max_train, ml.MAX_TRAIN.get(name)]), default=None)
        idx = np.arange(len(Xtr))
        if cap and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        print(f"== {name} : {len(idx)} vignettes d'entraînement")
        model = ml.build_ml_model(name, a.seed)
        t0 = time.time(); model.fit(Xtr[idx], ytr[idx]); t_fit = time.time() - t0
        pv = model.predict_proba(Xva)[:, 1]
        thr = metrics.best_threshold(yva, pv)
        m = metrics.patch_metrics(yva, pv, thr)
        print(f"   val : F1={m['f1_occ']:.4f}  acc={m['accuracy']:.4f}  seuil={thr:.2f}  ({t_fit:.0f}s)")
        joblib.dump(model, Path(a.out) / f"{name}.joblib", compress=3)
        (Path(a.out) / f"{name}.json").write_text(json.dumps(
            {"name": name, "family": "ML", "threshold": thr, "train_seconds": t_fit, "n_train": int(len(idx)),
             "val": m}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
