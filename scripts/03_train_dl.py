"""Étape 3 : entraînement du modèle Deep Learning actif (Small CNN) — optimisé CPU / 8 GB RAM."""
import argparse
import gc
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


def _load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        X = np.array(d["X"], copy=True)
        y = np.array(d["y"], dtype=np.uint8, copy=True)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=dl.DL_MODELS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    data_dir = Path(a.data)
    Xtr, ytr = _load_npz(data_dir / "patches_train.npz")
    Xva, yva_u8 = _load_npz(data_dir / "patches_val.npz")
    yva = yva_u8.astype(np.int64)
    del yva_u8
    gc.collect()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Dataset loaded: train={Xtr.shape} (occ={100*(ytr==1).mean():.2f}%), "
        f"val={Xva.shape} (occ={100*(yva==1).mean():.2f}%) | device={dl.get_device()}",
        flush=True,
    )

    for name in a.models:
        path = out_dir / f"{name}.pt"
        t0 = time.perf_counter()
        res = dl.train_dl(
            name,
            Xtr,
            ytr,
            Xva,
            yva,
            path,
            epochs=a.epochs,
            batch_size=a.batch_size,
            eval_batch_size=a.eval_batch_size,
            lr=a.lr,
            patience=a.patience,
            seed=a.seed,
            num_threads=a.num_threads,
        )
        t_fit = time.perf_counter() - t0
        model, size = dl.load_dl_checkpoint(path)
        pv = dl.predict_proba_dl(model, Xva, size, batch_size=a.eval_batch_size)
        thr = metrics.best_threshold(yva, pv)
        m = metrics.patch_metrics(yva, pv, thr)
        n_par = int(sum(p.numel() for p in model.parameters()))
        size_bytes = int(path.stat().st_size)

        print(
            f"[{name}] best_epoch={res['best_epoch']}  val Acc={m['accuracy']:.4f}  "
            f"Prec={m['precision_occ']:.4f}  Rec={m['recall_occ']:.4f}  F1={m['f1_occ']:.4f}  "
            f"seuil={thr:.2f}  params={n_par:,}  size={size_bytes/1024:.1f} KB  ({t_fit:.1f}s)",
            flush=True,
        )
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "name": name,
                    "family": "DL",
                    "threshold": thr,
                    "train_seconds": t_fit,
                    "n_train": int(len(Xtr)),
                    "n_val": int(len(Xva)),
                    "n_params": n_par,
                    "epochs_trained": len(res["history"]["train_loss"]),
                    "max_epochs": a.epochs,
                    "best_epoch": res["best_epoch"],
                    "batch_size": a.batch_size,
                    "lr": a.lr,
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
        h = res["history"]
        fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
        ep_axis = np.arange(1, len(h["train_loss"]) + 1)
        ax[0].plot(ep_axis, h["train_loss"], "o-", label="train")
        ax[0].plot(ep_axis, h["val_loss"], "s-", label="val")
        ax[0].set_title("Loss (BCEWithLogits)")
        ax[0].set_xlabel("Epoch")
        ax[0].set_ylabel("Loss")
        ax[0].legend()
        ax[0].grid(alpha=0.3)

        ax[1].plot(ep_axis, h["val_f1"], "o-", color="#2563eb", label="Val F1")
        ax[1].plot(ep_axis, h["val_acc"], "s--", color="#16a34a", label="Val Acc")
        ax[1].set_title("Validation Metrics")
        ax[1].set_xlabel("Epoch")
        ax[1].set_ylim(min(0.5, min(h["val_f1"] + h["val_acc"]) - 0.05), 1.005)
        ax[1].legend()
        ax[1].grid(alpha=0.3)

        plt.tight_layout()
        Path("results/figures").mkdir(parents=True, exist_ok=True)
        plt.savefig(f"results/figures/curve_{name}.png", dpi=130)
        plt.close()
        del model, pv
        gc.collect()


if __name__ == "__main__":
    main()
