# Projet 11 — Détection des places libres dans un parking (PKLot)

Application **Smart Parking** basée sur la méthodologie **PKLot** (point de vue fixe avec transformation de perspective par place) permettant de classifier chaque place de parking comme **libre** ou **occupée**, de compter les disponibilités sur **images** et **vidéos**, et de comparer équitablement **3 modèles principaux** de Machine Learning et Deep Learning.

---

## Architecture des modèles retenus

Pour garantir une architecture claire, défendable en soutenance et optimisée pour un **PC CPU (8 Go RAM)**, seuls **trois modèles actifs** sont conservés dans l'application principale :

| # | Modèle | Famille | Caractéristiques / Architecture | Fichier |
|---:|---|---|---|---|
| 1 | **HOG + Linear SVM** | ML classique | Descripteurs **HOG** (niveaux de gris) + `StandardScaler` + `LinearSVC` calibré | `models/hog_linsvm.joblib` |
| 2 | **LBP + HSV + Random Forest** | ML classique | Texture (**LBP uniform**, grille 4×4) + couleur (**HSV**, histogrammes & moments) + `RandomForestClassifier` (300 arbres) | `models/lbp_hsv_rf.joblib` |
| 3 | **Small CNN** | Deep Learning (PyTorch) | 4 blocs `Conv2d → BatchNorm2d → ReLU → MaxPool2d` (3→16→32→64→128) + `AdaptiveAvgPool2d` + `Dropout(0.3)` + `Linear(128, 1)` (**97 809 paramètres**, entrée `64×64`) | `models/small_cnn.pt` |

### Modèles archivés (reproductibilité)

Les modèles précédents ont été retirés de l'application principale mais **conservés sans suppression** :
- `models/archive/` : anciens checkpoints (`hog_rbfsvm.*`, `fusion_hgb.*`) et sauvegardes des modèles 51k vignettes (`prev_51k_checkpoints/`).
- `parking/archive_models.py` : définitions des anciens modèles (`HOG + PCA + RBF SVM`, `Fusion + HistGradientBoosting`, `MobileNetV2`).
- `results/archive/` : anciens fichiers d'évaluation (`summary_prev.json`, `per_space_predictions_prev.csv.gz`).

---

## Jeux de données & séparation sans fuite

Le découpage suit un **partitionnement strict par journées entières** (zéro chevauchement de dates entre train, validation et test) :

| Jeu | Source locale | Images | Places / Vignettes | Libres (0) | Occupées (1) | % occupées |
|---|---|---:|---:|---:|---:|---:|
| **Train** | `data/patches_train.npz` | 138 | 13 793 | 7 370 | 6 423 | 46,57 % |
| **Validation** | `data/patches_val.npz` | 64 | 6 105 | 3 607 | 2 498 | 40,92 % |
| **Test (indépendant)** | `demo/` (`split=test` vérifié) | 10 (6 complètes) | 607 | 492 | 115 | 18,95 % |

- Les **seuils de décision** sont optimisés uniquement sur la **validation** (`hog_linsvm = 0.49`, `lbp_hsv_rf = 0.55`, `small_cnn = 0.50`).
- Les métriques sont calculées sur des **prédictions brutes**, sans lissage artificiel.

---

## Résultats comparatifs

### Validation (6 105 vignettes — jours non vus à l'entraînement)

| Modèle | Accuracy | Precision | Recall | F1-score | Temps d'entraînement | Taille |
|---|---:|---:|---:|---:|---:|---:|
| **HOG + Linear SVM** | 0,9921 | 0,9896 | 0,9912 | 0,9904 | 28,2 s | **80,5 Ko** |
| **LBP + HSV + Random Forest** | 0,9972 | 0,9944 | 0,9988 | 0,9966 | **27,1 s** | 2 025,5 Ko |
| **Small CNN** | **0,9997** | **1,0000** | **0,9992** | **0,9996** | 315,4 s (CPU, 10 époques) | 392,5 Ko |

### Test indépendant (`demo/` — 607 places labellisées, prédictions brutes)

| Modèle | Accuracy | Precision | Recall | F1-score | Matrice de confusion | `ms/place` | `ms/image` (100 places) |
|---|---:|---:|---:|---:|---|---:|---:|
| **HOG + Linear SVM** | 1,0000 | 1,0000 | 1,0000 | 1,0000 | TN=492, FP=0, FN=0, TP=115 | 7,730\* | 419,5 ms |
| **LBP + HSV + Random Forest** | 1,0000 | 1,0000 | 1,0000 | 1,0000 | TN=492, FP=0, FN=0, TP=115 | 1,457 | 1 120,1 ms |
| **Small CNN** | 1,0000 | 1,0000 | 1,0000 | 1,0000 | TN=492, FP=0, FN=0, TP=115 | **0,522** | **69,8 ms** |

*\*Sur un lot ≥ 256 vignettes sous Windows, `FeatureExtractor("hog")` subit un surcoût de lancement multiprocessing joblib ; le temps par image complète (100 places) est mesuré séparément.*

> **Meilleur modèle sélectionné dynamiquement (`models/best.json`) : Small CNN** — les trois modèles étant à égalité sur les 607 places de test (F1 = 1,0000, MAE = 0,00), le départage automatique par latence retient **Small CNN** (`0,522 ms/place`, `69,8 ms/image`, `392,5 Ko`), également premier en validation (**F1 = 0,9996**).

---

## Structure du projet

```text
projet11_parking/
├── app/
│   ├── streamlit_app.py        # Point d'entrée Streamlit (sélecteur limité aux 3 modèles)
│   ├── ui_theme.py             # Thème clair/sombre et composants UI
│   └── views/
│       ├── image_detection.py  # Feature 1 : analyse d'image(s) + XML optionnel + export JPG
│       ├── video_analysis.py   # Feature 2 : analyse vidéo MP4/AVI/MOV + courbe + export CSV/vidéo
│       ├── model_comparison.py # Page de comparaison (tableaux, graphiques Altair, matrices de confusion)
│       └── model_metrics.py    # Métriques détaillées validation/test par modèle
├── parking/
│   ├── pklot.py                # Lecture XML PKLot, redressement de perspective, split par jour
│   ├── features.py             # Descripteurs HOG, LBP, HSV
│   ├── ml.py                   # Modèles ML actifs (hog_linsvm, lbp_hsv_rf)
│   ├── dl.py                   # Modèle DL actif (small_cnn) optimisé CPU / 8 Go RAM
│   ├── archive_models.py       # Modèles archivés (reproductibilité)
│   ├── inference.py            # SpaceClassifier unifié & analyse d'image
│   ├── video.py                # Pipeline vidéo (PyAV H.264 / repli OpenCV)
│   ├── viz.py                  # Visualisation des places (vert = libre, rouge = occupée)
│   ├── metrics.py              # Métriques par place et de comptage
│   └── latex.py                # Génération des tableaux LaTeX
├── scripts/
│   ├── 01_prepare_data.py      # Préparation du jeu PKLot (index, configs, patches npz)
│   ├── 02_train_ml.py          # Entraînement HOG + Linear SVM & LBP + HSV + RF
│   ├── 03_train_dl.py          # Entraînement Small CNN (CPU / 8 Go RAM)
│   ├── 04_evaluate.py          # Évaluation équitable -> results/summary.json & models/best.json
│   ├── predict.py              # Prédiction CLI sur une image
│   └── make_synthetic_pklot.py # Générateur synthétique (tests uniquement)
├── configs/                    # Géométrie caméra (ex. spaces_PUCPR.json, ref_PUCPR.jpg)
├── data/                       # index.csv, patches_train.npz, patches_val.npz
├── demo/                       # 10 images + XML issues de split=test
├── models/                     # Modèles actifs + best.json + archive/
├── results/                    # summary.json, figures/, tables/ + archive/
├── tests/                      # test_feature1.py, test_feature2.py, test_smoke.py
├── rapport/                    # Sources LaTeX du rapport
├── presentation/               # Générateur PPTX (build_pptx.js)
├── Dockerfile
└── docker-compose.yml
```

---

## Installation & lancement

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Lancer l'application Streamlit

```bash
streamlit run app/streamlit_app.py
```

Ouvrir ensuite **http://localhost:8501**.

Onglets disponibles :
- **🖼️ Image Detection** : chargement d'une ou plusieurs images (ou galerie `demo/`), comparaison optionnelle avec une annotation `.xml`, tableau détaillé par place et export JPG annoté.
- **🎥 Video Analysis** : analyse image par image (`.mp4`, `.avi`, `.mov`) avec choix du *frame stride* et du nombre maximal de trames, aperçu H.264, courbe temporelle d'occupation et export CSV / vidéo annotée.
- **⚖️ Model Comparison** : synthèse des splits train/val/test, meilleur modèle sélectionné dynamiquement sur le test, tableau complet des métriques, graphiques interactifs (classification, latence, taille) et matrices de confusion côte à côte.
- **📊 Model Metrics** : métriques détaillées (validation et test) du modèle sélectionné dans la barre latérale.

### 3. Reproduire le pipeline complet (entraînement & évaluation)

```bash
# 1. Préparer les données depuis le dataset PKLot complet (si disponible localement)
python scripts/01_prepare_data.py --root PKLot/PKLot --camera PUCPR --step 10 --max-per-day 20
#    Option zone restreinte : --roi x1,y1,x2,y2

# 2. Entraîner les modèles ML classiques (HOG + Linear SVM, LBP + HSV + RF)
python scripts/02_train_ml.py --data data --out models --seed 42

# 3. Entraîner Small CNN (optimisé CPU / 8 Go RAM)
python scripts/03_train_dl.py --data data --models small_cnn --epochs 10 --batch-size 64 --patience 4

# 4. Évaluer les 3 modèles sur le jeu de test indépendant
#    (utilise automatiquement demo/ si les chemins de data/index.csv ne sont pas présents localement)
python scripts/04_evaluate.py --test-dir demo --index data/index.csv --data data --models-dir models

# 5. Prédiction en ligne de commande
python scripts/predict.py demo/2012-11-08_16_15_52.jpg --camera PUCPR --out resultat.jpg
```

### 4. Tests

```bash
python -m unittest tests/test_feature1.py tests/test_feature2.py -v
python -c "import tempfile; from pathlib import Path; from tests.test_smoke import test_pipeline; td = tempfile.TemporaryDirectory(); test_pipeline(Path(td.name))"
```

*(Si `pytest` est installé : `pytest -q tests`.)*

### 5. Docker (optionnel)

```bash
docker compose up --build
```

---

## Générer le rapport et la présentation

```bash
cd rapport && pdflatex main && pdflatex main
cd ../presentation && npm install && node build_pptx.js
```

Les fichiers `results/tables/*.tex` et `results/figures/*.png` sont générés automatiquement par `scripts/04_evaluate.py`.

---

## Remarques d'honnêteté scientifique & limites

- **Pas de fuite de données** : le découpage est effectué **par journées entières** (`0` date commune entre train, validation et test).
- **Seuil calibré sur validation uniquement** : aucun réglage d'hyperparamètres ou de seuil n'est effectué sur le test.
- **Taille du jeu de test local** : les chemins d'origine de `data/index.csv` pointant vers une autre machine, l'évaluation locale repose sur les **10 images `demo/` (607 places, Cloudy & Sunny, sans Rainy)**, ce qui crée un effet plafond (100 % sur le test). Le jeu de validation (**6 105 vignettes**, incluant Rainy/Cloudy/Sunny) permet de mieux différencier les trois modèles.
- **Point de vue fixe** : l'évaluation actuelle porte sur la caméra **PUCPR** uniquement ; elle ne mesure pas la généralisation inter-caméras (`UFPR04` / `UFPR05`).
- **Données synthétiques** : `scripts/make_synthetic_pklot.py` sert exclusivement à vérifier l'exécution du code ; ses scores ne doivent jamais figurer dans le rapport.
