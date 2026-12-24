"""Chargement d'un modèle entraîné et analyse d'une image complète du parking."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .pklot import PATCH_SIZE, extract_patches, parse_xml, parse_xml_bytes

ACTIVE_MODELS = ["hog_linsvm", "lbp_hsv_rf", "small_cnn"]

MODEL_LABELS = {
    "hog_linsvm": "HOG + Linear SVM",
    "lbp_hsv_rf": "LBP + HSV + Random Forest",
    "small_cnn": "Small CNN",
}

MODEL_FAMILIES = {
    "hog_linsvm": "ML",
    "lbp_hsv_rf": "ML",
    "small_cnn": "DL",
}


def get_model_label(name: str) -> str:
    """Return a human-readable display name for a model stem."""
    return MODEL_LABELS.get(name, name)


class SpaceClassifier:
    """Enveloppe unifiée : predict_proba(patches uint8 (N,S,S,3)) -> P(occupée) (N,)."""

    def __init__(self, model_path: str | Path):
        self.path = Path(model_path)
        self.name = self.path.stem
        self.display_name = get_model_label(self.name)
        meta = self.path.with_suffix(".json")
        self.metadata = {}
        self.threshold = 0.5
        if meta.exists():
            self.metadata = json.loads(meta.read_text(encoding="utf-8"))
            self.threshold = float(self.metadata.get("threshold", 0.5))
        self.family = self.metadata.get("family", "DL" if self.path.suffix == ".pt" else "ML")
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


def list_models(models_dir: str | Path = "models", active_only: bool = True) -> list[Path]:
    d = Path(models_dir)
    if not d.exists():
        return []
    found = [p for p in d.iterdir() if p.is_file() and p.suffix in (".joblib", ".pt")]
    if active_only:
        found = [p for p in found if p.stem in ACTIVE_MODELS]
        order = {name: i for i, name in enumerate(ACTIVE_MODELS)}
        return sorted(found, key=lambda p: order.get(p.stem, len(order)))
    return sorted(found)


def align_ground_truth(xml_source: bytes | str | Path, spaces: list[dict]) -> tuple[np.ndarray | None, int]:
    """Align PKLot XML ground truth to configured spaces (-1 for unlabeled spaces)."""
    parsed = parse_xml_bytes(xml_source) if isinstance(xml_source, (bytes, bytearray)) else parse_xml(xml_source)
    gt = {s["id"]: int(s["occupied"]) for s in parsed}
    matched = sum(1 for s in spaces if s["id"] in gt)
    if matched == 0:
        return None, 0
    truth = np.array([gt.get(s["id"], -1) for s in spaces], dtype=int)
    return truth, matched


def analyze_image(img_bgr: np.ndarray, spaces: list[dict], clf: SpaceClassifier,
                  ref_size: tuple[int, int] | None = None, threshold: float | None = None) -> dict:
    """Classe chaque place. Si l'image n'a pas la taille de référence, elle est redimensionnée
    (le point de vue est supposé fixe : les contours sont exprimés dans le repère de référence)."""
    if img_bgr is None:
        raise ValueError("Input image is None or could not be decoded.")
    t0 = time.perf_counter()
    orig_size = (int(img_bgr.shape[1]), int(img_bgr.shape[0]))
    resized_from = None
    if ref_size and orig_size != tuple(ref_size):
        resized_from = orig_size
        img_bgr = cv2.resize(img_bgr, tuple(ref_size), interpolation=cv2.INTER_AREA)
    thr = clf.threshold if threshold is None else float(threshold)
    probs = clf.predict_proba(extract_patches(img_bgr, spaces, PATCH_SIZE))
    occ = (probs >= thr).astype(int)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_total = len(spaces)
    n_occupied = int(occ.sum())
    n_free = int((occ == 0).sum())
    return {
        "image": img_bgr,
        "prob_occupied": probs,
        "occupied": occ,
        "n_total": n_total,
        "n_free": n_free,
        "n_occupied": n_occupied,
        "occupancy_rate": float(n_occupied / max(1, n_total)),
        "threshold": thr,
        "elapsed_ms": elapsed_ms,
        "ms_per_space": elapsed_ms / max(1, n_total),
        "resized_from": resized_from,
    }
