"""Archived model definitions kept strictly for experiment reproducibility.

These models are NOT exposed in the main application or default training pipelines:
- HOG + PCA + RBF SVM (hog_rbfsvm)
- Fusion (HOG + LBP + HSV) + HistGradientBoosting (fusion_hgb)
- MobileNetV2 transfer learning (mobilenetv2)
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FeatureExtractor

ARCHIVED_ML_MODELS = ["hog_rbfsvm", "fusion_hgb"]
ARCHIVED_DL_MODELS = ["mobilenetv2"]
ARCHIVED_INPUT_SIZE = {"mobilenetv2": 96}


def build_archived_ml_model(name: str, seed: int = 42) -> Pipeline:
    """Rebuild an archived classical ML pipeline for reproducibility."""
    if name == "hog_rbfsvm":
        return Pipeline([
            ("feat", FeatureExtractor("hog")),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=150, random_state=seed)),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=5.0, gamma="scale", random_state=seed),
                cv=3,
                ensemble=False,
            )),
        ])
    if name == "fusion_hgb":
        return Pipeline([
            ("feat", FeatureExtractor("all")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.08, random_state=seed
            )),
        ])
    raise ValueError(f"Unknown archived ML model: {name}")


def build_archived_dl_model(name: str, pretrained: bool = True):
    """Rebuild an archived PyTorch DL model for reproducibility."""
    if name == "mobilenetv2":
        import torch.nn as nn
        from torchvision import models

        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v2(weights=weights)
        m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.last_channel, 1))
        return m
    raise ValueError(f"Unknown archived DL model: {name}")
