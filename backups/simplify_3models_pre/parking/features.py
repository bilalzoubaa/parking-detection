"""Descripteurs classiques calculés sur une vignette RGB (uint8, size x size x 3)."""
from __future__ import annotations

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog, local_binary_pattern
from sklearn.base import BaseEstimator, TransformerMixin


def hog_features(patch: np.ndarray) -> np.ndarray:
    """HOG sur l'image en niveaux de gris : 9 orientations, cellules 8x8, blocs 2x2 (L2-Hys)."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def lbp_features(patch: np.ndarray, grid: int = 4, P: int = 8, R: int = 1) -> np.ndarray:
    """Histogrammes LBP « uniform » (P+2 classes) sur une grille grid x grid, concaténés."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    h, w = lbp.shape
    feats = []
    for i in range(grid):
        for j in range(grid):
            cell = lbp[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid]
            hist, _ = np.histogram(cell, bins=P + 2, range=(0, P + 2))
            feats.append(hist / max(1, cell.size))
    return np.concatenate(feats).astype(np.float32)


def hsv_features(patch: np.ndarray, bins: int = 16) -> np.ndarray:
    """Histogrammes H, S, V normalisés + moyenne/écart-type de chaque canal."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    feats = []
    for c, rng in enumerate([(0, 180), (0, 256), (0, 256)]):
        hist = cv2.calcHist([hsv], [c], None, [bins], rng).ravel()
        feats.append(hist / max(1.0, hist.sum()))
    feats.append(hsv.reshape(-1, 3).mean(0) / 255.0)
    feats.append(hsv.reshape(-1, 3).std(0) / 255.0)
    return np.concatenate(feats).astype(np.float32)


_KINDS = {
    "hog": [hog_features],
    "lbp_hsv": [lbp_features, hsv_features],
    "all": [hog_features, lbp_features, hsv_features],
}


def _one(patch: np.ndarray, kind: str) -> np.ndarray:
    return np.concatenate([f(patch) for f in _KINDS[kind]])


class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Transformeur scikit-learn : tableau (N,S,S,3) uint8 -> matrice (N,d)."""

    def __init__(self, kind: str = "hog", n_jobs: int = -1):
        self.kind = kind
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X)
        if len(X) < 256:                       # évite le surcoût du multiprocessing
            return np.stack([_one(p, self.kind) for p in X])
        out = Parallel(n_jobs=self.n_jobs, batch_size=256)(delayed(_one)(p, self.kind) for p in X)
        return np.stack(out)
