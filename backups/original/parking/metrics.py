"""Métriques à l'échelle des places (classification) et du nombre de places libres (comptage).

Convention : classe positive = « occupée » (1). Le nombre de places libres prédit sur une image est
    libres_prédit = libres_vrai + FP_libres - FN_libres
avec FN_libres = places libres prédites occupées, FP_libres = places occupées prédites libres.
Les deux types d'erreur se COMPENSENT dans le total : c'est l'objet de l'analyse d'erreurs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def best_threshold(y, p) -> float:
    """Seuil maximisant le F1 (classe « occupée ») sur la validation."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    scores = np.asarray(scores)
    ties = np.flatnonzero(scores >= scores.max() - 1e-9)              # égalités : seuil le plus proche de 0,5
    return float(grid[ties[np.argmin(np.abs(grid[ties] - 0.5))]])


def patch_metrics(y, p, thr: float = 0.5) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision_occ": precision_score(y, pred, zero_division=0), "recall_occ": recall_score(y, pred, zero_division=0),
            "f1_occ": f1_score(y, pred, zero_division=0),
            "precision_free": precision_score(y, pred, pos_label=0, zero_division=0),
            "recall_free": recall_score(y, pred, pos_label=0, zero_division=0),
            "f1_free": f1_score(y, pred, pos_label=0, zero_division=0),
            "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr}


def per_image_counts(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    """df : une ligne par (image, place) avec colonnes image, y, p (+ weather...)."""
    d = df.copy()
    d["pred"] = (d["p"] >= thr).astype(int)
    d["free_to_occ"] = ((d["y"] == 0) & (d["pred"] == 1)).astype(int)    # libre vue occupée
    d["occ_to_free"] = ((d["y"] == 1) & (d["pred"] == 0)).astype(int)    # occupée vue libre
    keep = [c for c in ["weather", "date", "hour", "camera"] if c in d.columns]
    g = d.groupby("image").agg(n=("y", "size"), true_free=("y", lambda s: int((s == 0).sum())),
                               pred_free=("pred", lambda s: int((s == 0).sum())),
                               free_to_occ=("free_to_occ", "sum"), occ_to_free=("occ_to_free", "sum"),
                               **{c: (c, "first") for c in keep}).reset_index()
    g["err"] = g["pred_free"] - g["true_free"]
    return g


def count_metrics(g: pd.DataFrame) -> dict:
    e = g["err"].to_numpy(float)
    sp = (g["free_to_occ"] + g["occ_to_free"]).to_numpy(float)       # erreurs « brutes » par image
    t, p = g["true_free"].to_numpy(float), g["pred_free"].to_numpy(float)
    ss_tot = float(((t - t.mean()) ** 2).sum())
    return {"n_images": int(len(g)), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean()), "max_abs_err": float(np.abs(e).max()),
            "exact_pct": float((e == 0).mean() * 100), "within1_pct": float((np.abs(e) <= 1).mean() * 100),
            "within2_pct": float((np.abs(e) <= 2).mean() * 100),
            "mape_pct": float((np.abs(e) / np.maximum(t, 1)).mean() * 100),
            "r2": float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
            "space_errors_per_img": float(sp.mean()),
            "compensation_pct": float((1 - np.abs(e).sum() / sp.sum()) * 100) if sp.sum() > 0 else 100.0}
