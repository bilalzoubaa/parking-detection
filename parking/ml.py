"""Classifieurs « ML classique » actifs. Tous exposent predict_proba(X)[:, 1] = P(place occupée).

Les modèles précédents (hog_rbfsvm, fusion_hgb) sont archivés dans `parking/archive_models.py`.
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .features import FeatureExtractor

ML_MODELS = ["hog_linsvm", "lbp_hsv_rf"]

MAX_TRAIN: dict[str, int] = {}


def build_ml_model(name: str, seed: int = 42) -> Pipeline:
    if name == "hog_linsvm":      # HOG + SVM linéaire calibré (probabilités)
        clf = CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=5000, random_state=seed), cv=3)
        return Pipeline([("feat", FeatureExtractor("hog")), ("scale", StandardScaler()), ("clf", clf)])
    if name == "lbp_hsv_rf":      # texture (LBP) + couleur (HSV) + forêt aléatoire
        return Pipeline([("feat", FeatureExtractor("lbp_hsv")),
                         ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                        random_state=seed))])
    raise ValueError(f"Modèle ML inconnu ou archivé : {name}")
