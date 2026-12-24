"""Projet 11 - Repérage des places libres dans un parking (PKLot).

Modules
-------
pklot      : lecture des annotations XML, extraction des vignettes, découpage train/val/test
features   : descripteurs classiques (HOG, LBP, histogrammes HSV)
ml         : classifieurs « ML classique » actifs (HOG + SVM linéaire, LBP + HSV + Random Forest)
dl         : classifieur « Deep Learning » actif (Small CNN) - PyTorch
archive_models : définitions archivées (SVM RBF, HistGB, MobileNetV2) pour reproductibilité
inference  : chargement d'un modèle et analyse d'une image complète
viz        : dessin des places (vert = libre, rouge = occupée)
metrics    : métriques à l'échelle des places et du comptage
"""
__version__ = "1.0.0"
