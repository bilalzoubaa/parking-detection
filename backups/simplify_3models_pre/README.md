# Projet 11 — Repérage des places libres dans un parking (PKLot)

Application qui analyse une photo prise depuis un point de vue fixe, indique l'état de chaque place
(libre / occupée) et calcule le nombre de places libres. Comparaison de 4 approches **ML** (HOG+SVM linéaire,
HOG+PCA+SVM RBF, LBP+HSV+forêt aléatoire, fusion+gradient boosting) et 2 approches **DL** (CNN léger,
MobileNetV2 par transfert d'apprentissage).

```
parking/        code réutilisable (pklot, features, ml, dl, inference, viz, metrics, latex)
scripts/        01_prepare_data  02_train_ml  03_train_dl  04_evaluate  predict  make_synthetic_pklot
app/            streamlit_app.py  (interface : charger une photo -> places libres repérées)
rapport/        main.tex + chapitres (design du compte rendu de TP) -> pdflatex main
presentation/   build_pptx.js -> Projet11_Presentation.pptx (se remplit avec results/ s'il existe)
tests/          test_smoke.py (jeu synthétique, ML)
results/ data/ models/ configs/ demo/   produits par les scripts (vides à la livraison)
```

## Utilisation

```bash
pip install -r requirements.txt
# 0. Télécharger PKLot (voir le sujet) -> dossier  PKLot/PKLot/PUCPR/<METEO>/<DATE>/*.jpg|xml

python scripts/01_prepare_data.py --root PKLot/PKLot --camera PUCPR --step 10 --max-per-day 20
#   zone restreinte (facultatif) : --roi x1,y1,x2,y2
python scripts/02_train_ml.py                 # modèles ML classiques
python scripts/03_train_dl.py --epochs 15     # modèles DL (PyTorch ; GPU conseillé ; internet pour les poids ImageNet)
python scripts/04_evaluate.py                 # tableaux + figures + meilleur modèle -> results/, models/best.json
streamlit run app/streamlit_app.py            # démonstration

cd rapport && pdflatex main && pdflatex main  # le rapport insère automatiquement results/tables et results/figures
cd ../presentation && npm install && node build_pptx.js   # présentation remplie avec les résultats
```

Avant la compilation finale : faire une **capture d'écran de l'application** et la placer dans
`results/figures/app_capture.png` ; rédiger les paragraphes « Analyse » du chapitre 6 (cadres jaunes
« À compléter ») à partir de vos chiffres ; vérifier le choix du point de vue (PUCPR par défaut).

## Remarques d'honnêteté scientifique
* Le **découpage est fait par journées entières** (pas d'images quasi identiques entre train et test).
* Le seuil de décision est choisi sur la **validation**, jamais sur le test.
* `make_synthetic_pklot.py` crée un jeu **factice** uniquement pour vérifier que le code tourne
  (`pytest -q tests`) ; ses résultats ne doivent jamais apparaître dans le rapport.
