"""Étape 2 : entraînement des modèles ML classiques actifs (HOG + SVM linéaire, LBP + HSV + Random Forest)."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import ml, metrics  # noqa: E402


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        X = np.array(d["X"], copy=True)
        y = np.array(d["y"], dtype=np.int64, copy=True)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=ml.ML_MODELS)
    ap.add_argument("--max-train", type=int, default=None, help="plafond global d'exemples d'entraînement")
    ap.add_argument("--out", default="models")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    data_dir = Path(a.data)
    Xtr, ytr = _load_npz(data_dir / "patches_train.npz")
    Xva, yva = _load_npz(data_dir / "patches_val.npz")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print(f"Dataset loaded: train={Xtr.shape} (occ={100*(ytr==1).mean():.2f}%), "
          f"val={Xva.shape} (occ={100*(yva==1).mean():.2f}%)", flush=True)

    for name in a.models:
        cap = min(filter(None, [a.max_train, ml.MAX_TRAIN.get(name)]), default=None)
        idx = np.arange(len(Xtr))
        if cap and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        print(f"== {name} : {len(idx)} vignettes d'entraînement", flush=True)
        model = ml.build_ml_model(name, a.seed)
        t0 = time.perf_counter()
        model.fit(Xtr[idx], ytr[idx])
        t_fit = time.perf_counter() - t0

        pv = model.predict_proba(Xva)[:, 1]
        thr = metrics.best_threshold(yva, pv)
        m = metrics.patch_metrics(yva, pv, thr)

        model_path = out_dir / f"{name}.joblib"
        joblib.dump(model, model_path, compress=3)
        size_bytes = int(model_path.stat().st_size)

        print(
            f"   val : Acc={m['accuracy']:.4f}  Prec={m['precision_occ']:.4f}  "
            f"Rec={m['recall_occ']:.4f}  F1={m['f1_occ']:.4f}  seuil={thr:.2f}  "
            f"size={size_bytes/1024:.1f} KB  ({t_fit:.1f}s)",
            flush=True,
        )
        (out_dir / f"{name}.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "family": "ML",
                    "threshold": thr,
                    "train_seconds": t_fit,
                    "n_train": int(len(idx)),
                    "n_val": int(len(Xva)),
                    "model_size_bytes": size_bytes,
                    "model_size_kb": round(size_bytes / 1024.0, 2),
                    "train_data": str(data_dir / "patches_train.npz"),
                    "val_data": str(data_dir / "patches_val.npz"),
                    "val": m,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        del model, pv
        gc.collect()


if __name__ == "__main__":
    main()
