"""Projet 11 - Repérage des places libres dans un parking (PKLot).

Modules
-------
pklot      : lecture des annotations XML, extraction des vignettes, découpage train/val/test
features   : descripteurs classiques (HOG, LBP, histogrammes HSV)
ml         : classifieurs « ML classique » (SVM, forêt aléatoire, boosting)
dl         : classifieurs « Deep Learning » (CNN léger, MobileNetV2) - PyTorch
inference  : chargement d'un modèle et analyse d'une image complète
viz        : dessin des places (vert = libre, rouge = occupée)
metrics    : métriques à l'échelle des places et du comptage
"""
__version__ = "1.0.0"
