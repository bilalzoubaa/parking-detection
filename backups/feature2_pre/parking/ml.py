"""Classifieurs « ML classique ». Tous exposent predict_proba(X)[:, 1] = P(place occupée)."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .features import FeatureExtractor

ML_MODELS = ["hog_linsvm", "hog_rbfsvm", "lbp_hsv_rf", "fusion_hgb"]

# Nombre maximal d'exemples pour les modèles à complexité quadratique (SVM à noyau)
MAX_TRAIN = {"hog_rbfsvm": 20000}


def build_ml_model(name: str, seed: int = 42) -> Pipeline:
    if name == "hog_linsvm":      # HOG + SVM linéaire calibré (probabilités)
        clf = CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=5000, random_state=seed), cv=3)
        return Pipeline([("feat", FeatureExtractor("hog")), ("scale", StandardScaler()), ("clf", clf)])
    if name == "hog_rbfsvm":      # HOG + PCA + SVM à noyau RBF
        return Pipeline([("feat", FeatureExtractor("hog")), ("scale", StandardScaler()),
                         ("pca", PCA(n_components=150, random_state=seed)),
                         ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=5.0, gamma="scale",
                                                            random_state=seed), cv=3, ensemble=False))])
    if name == "lbp_hsv_rf":      # texture (LBP) + couleur (HSV) + forêt aléatoire
        return Pipeline([("feat", FeatureExtractor("lbp_hsv")),
                         ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                        random_state=seed))])
    if name == "fusion_hgb":      # HOG + LBP + HSV + gradient boosting
        return Pipeline([("feat", FeatureExtractor("all")),
                         ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                                random_state=seed))])
    raise ValueError(f"Modèle ML inconnu : {name}")
