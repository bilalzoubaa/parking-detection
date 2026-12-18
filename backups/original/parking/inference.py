"""Chargement d'un modèle entraîné et analyse d'une image complète du parking."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .pklot import extract_patches, PATCH_SIZE


class SpaceClassifier:
    """Enveloppe unifiée : predict_proba(patches uint8 (N,S,S,3)) -> P(occupée) (N,)."""

    def __init__(self, model_path: str | Path):
        self.path = Path(model_path)
        self.name = self.path.stem
        meta = self.path.with_suffix(".json")
        self.threshold = 0.5
        if meta.exists():
            self.threshold = float(json.loads(meta.read_text(encoding="utf-8")).get("threshold", 0.5))
        if self.path.suffix == ".joblib":
            import joblib
            self._m, self._kind = joblib.load(self.path), "ml"
        elif self.path.suffix == ".pt":
            from .dl import load_dl_checkpoint
            (self._m, self._size), self._kind = load_dl_checkpoint(self.path), "dl"
        else:
            raise ValueError(f"Format de modèle non supporté : {self.path.suffix}")

    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        if len(patches) == 0:
            return np.zeros(0, np.float32)
        if self._kind == "ml":
            return self._m.predict_proba(patches)[:, 1]
        from .dl import predict_proba_dl
        return predict_proba_dl(self._m, patches, self._size)


def list_models(models_dir: str | Path = "models") -> list[Path]:
    d = Path(models_dir)
    return sorted([p for p in d.glob("*") if p.suffix in (".joblib", ".pt")])


def analyze_image(img_bgr: np.ndarray, spaces: list[dict], clf: SpaceClassifier,
                  ref_size: tuple[int, int] | None = None, threshold: float | None = None) -> dict:
    """Classe chaque place. Si l'image n'a pas la taille de référence, elle est redimensionnée
    (le point de vue est supposé fixe : les contours sont exprimés dans le repère de référence)."""
    if ref_size and (img_bgr.shape[1], img_bgr.shape[0]) != tuple(ref_size):
        img_bgr = cv2.resize(img_bgr, tuple(ref_size), interpolation=cv2.INTER_AREA)
    thr = clf.threshold if threshold is None else threshold
    probs = clf.predict_proba(extract_patches(img_bgr, spaces, PATCH_SIZE))
    occ = (probs >= thr).astype(int)
    return {"image": img_bgr, "prob_occupied": probs, "occupied": occ,
            "n_total": len(spaces), "n_free": int((occ == 0).sum()), "n_occupied": int(occ.sum()),
            "threshold": thr}
