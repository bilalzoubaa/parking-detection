"""Étape 3 : entraînement des modèles Deep Learning (CNN léger, MobileNetV2) - nécessite PyTorch."""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import dl, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=dl.DL_MODELS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-pretrained", action="store_true", help="MobileNetV2 sans poids ImageNet")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    tr, va = np.load(Path(a.data) / "patches_train.npz"), np.load(Path(a.data) / "patches_val.npz")
    Xtr, ytr, Xva, yva = tr["X"], tr["y"].astype(np.uint8), va["X"], va["y"].astype(int)
    Path(a.out).mkdir(exist_ok=True)
    for name in a.models:
        path = Path(a.out) / f"{name}.pt"
        t0 = time.time()
        lr = a.lr if name == "small_cnn" else min(a.lr, 5e-4)
        res = dl.train_dl(name, Xtr, ytr, Xva, yva, path, epochs=a.epochs, batch_size=a.batch_size,
                          lr=lr, pretrained=not a.no_pretrained)
        t_fit = time.time() - t0
        model, size = dl.load_dl_checkpoint(path)                      # meilleur point de contrôle
        pv = dl.predict_proba_dl(model, Xva, size)
        thr = metrics.best_threshold(yva, pv)
        m = metrics.patch_metrics(yva, pv, thr)
        n_par = int(sum(p.numel() for p in model.parameters()))
        print(f"[{name}] val F1={m['f1_occ']:.4f} seuil={thr:.2f}  paramètres={n_par:,}")
        path.with_suffix(".json").write_text(json.dumps(
            {"name": name, "family": "DL", "threshold": thr, "train_seconds": t_fit, "n_train": int(len(Xtr)),
             "n_params": n_par, "val": m}, indent=1), encoding="utf-8")
        h = res["history"]
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].plot(h["train_loss"], label="train"); ax[0].plot(h["val_loss"], label="val"); ax[0].set_title("Perte"); ax[0].legend()
        ax[1].plot(h["val_f1"]); ax[1].set_title("F1 validation"); ax[1].set_xlabel("époque")
        for x in ax: x.set_xlabel("époque")
        plt.tight_layout(); Path("results/figures").mkdir(parents=True, exist_ok=True)
        plt.savefig(f"results/figures/curve_{name}.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
