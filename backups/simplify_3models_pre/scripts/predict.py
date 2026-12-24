"""Analyse en ligne de commande d'une image : python scripts/predict.py photo.jpg --camera PUCPR"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import pklot, viz  # noqa: E402
from parking.inference import SpaceClassifier, analyze_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--model", default=None, help="chemin du modèle (défaut : models/best.json)")
    ap.add_argument("--out", default="resultat.jpg")
    a = ap.parse_args()
    model = a.model or json.loads(Path("models/best.json").read_text())["path"]
    cfg = pklot.load_spaces_config(Path("configs") / f"spaces_{a.camera}.json")
    res = analyze_image(cv2.imread(a.image), cfg["spaces"], SpaceClassifier(model), (cfg["image_width"], cfg["image_height"]))
    cv2.imwrite(a.out, viz.draw_overlay(res["image"], cfg["spaces"], res["occupied"]))
    print(f"Places libres : {res['n_free']} / {res['n_total']}  -> {a.out}")


if __name__ == "__main__":
    main()
