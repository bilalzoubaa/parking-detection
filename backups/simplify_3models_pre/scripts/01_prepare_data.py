"""Étape 1 : choix du point de vue, découpage par jours, extraction des vignettes, statistiques.

Exemple (PKLot officiel) :
    python scripts/01_prepare_data.py --root PKLot/PKLot --camera PUCPR --step 10 --max-per-day 20
Zone d'analyse restreinte (rectangle x1,y1,x2,y2 en pixels de l'image 1280x720) :
    python scripts/01_prepare_data.py ... --roi 0,0,1280,400
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import pklot, latex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dossier contenant <CAMERA>/<METEO>/<DATE>/")
    ap.add_argument("--camera", default="PUCPR")
    ap.add_argument("--step", type=int, default=10, help="1 image sur N par jour")
    ap.add_argument("--max-per-day", type=int, default=20)
    ap.add_argument("--roi", default=None, help="x1,y1,x2,y2")
    ap.add_argument("--patch-size", type=int, default=pklot.PATCH_SIZE)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    roi = tuple(float(v) for v in a.roi.split(",")) if a.roi else None
    out, res = Path(a.out), Path("results")
    for d in (out, res / "figures", res / "tables", Path("configs"), Path("demo")):
        d.mkdir(parents=True, exist_ok=True)

    df = pklot.assign_splits(pklot.subsample(pklot.build_index(a.root, a.camera), a.step, a.max_per_day))
    df.to_csv(out / "index.csv", index=False)
    print(df.groupby(["split", "weather"]).size().unstack(fill_value=0))

    # --- configuration des places (point de vue fixe) : première image d'entraînement
    ref = df[df.split == "train"].iloc[0]
    ref_img = cv2.imread(ref.image)
    spaces = pklot.filter_roi(pklot.parse_xml(ref.xml), roi)
    h, w = ref_img.shape[:2]
    ref_path = Path("configs") / f"ref_{a.camera}.jpg"
    shutil.copy(ref.image, ref_path)
    pklot.save_spaces_config(Path("configs") / f"spaces_{a.camera}.json", a.camera, spaces, (w, h), roi, str(ref_path))
    print(f"{len(spaces)} places retenues dans la zone d'analyse ({w}x{h}).")

    # --- images de démonstration (jeu de test) avec leur XML
    for _, r in df[df.split == "test"].iloc[::max(1, len(df[df.split == 'test']) // 6)].head(6).iterrows():
        for ext in (".jpg", ".xml"):
            shutil.copy(Path(r.image).with_suffix(ext), Path("demo") / (Path(r.image).stem + ext))

    # --- extraction des vignettes (train / val) + statistiques (tous les jeux)
    stats, samples = [], {0: [], 1: []}
    for split in ("train", "val", "test"):
        sub = df[df.split == split]
        X, y, img_idx, sid = [], [], [], []
        n_patches = n_occ = 0
        for i, r in enumerate(sub.itertuples()):
            sp = pklot.filter_roi(pklot.parse_xml(r.xml), roi)
            lab = [s["occupied"] for s in sp]
            n_patches += len(lab); n_occ += sum(lab)
            if split == "test":
                continue
            img = cv2.imread(r.image)
            if img is None:
                continue
            P = pklot.extract_patches(img, sp, a.patch_size)
            X.append(P); y += lab; img_idx += [i] * len(lab); sid += [s["id"] for s in sp]
            for c in (0, 1):                                   # quelques exemples pour la figure
                if len(samples[c]) < 12:
                    k = next((j for j, v in enumerate(lab) if v == c), None)
                    if k is not None:
                        samples[c].append(P[k])
        if split != "test":
            np.savez_compressed(out / f"patches_{split}.npz", X=np.concatenate(X), y=np.asarray(y, np.uint8),
                                image_idx=np.asarray(img_idx), space_id=np.asarray(sid))
        stats.append([split, len(sub), n_patches, 100.0 * n_occ / max(1, n_patches)])
        print(f"{split}: {len(sub)} images, {n_patches} places, {100.0 * n_occ / max(1, n_patches):.1f}% occupées")

    latex.write(res / "tables" / "dataset_stats.tex", latex.latex_table(
        ["Jeu", "Images", "Places (vignettes)", "% occupées"], stats, "lrrr", nd=1))
    wt = df.groupby(["split", "weather"]).size().unstack(fill_value=0)
    latex.write(res / "tables" / "dataset_weather.tex", latex.latex_table(
        ["Jeu"] + list(wt.columns), [[i] + [int(v) for v in row] for i, row in wt.iterrows()], "l" + "r" * len(wt.columns)))

    # --- figures
    vis = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB).copy()
    for s in spaces:
        cv2.polylines(vis, [s["contour"].astype(np.int32).reshape(-1, 1, 2)], True, (255, 215, 0), 2, cv2.LINE_AA)
    plt.figure(figsize=(8, 4.6)); plt.imshow(vis); plt.axis("off"); plt.tight_layout()
    plt.savefig(res / "figures" / "parking_layout.png", dpi=130); plt.close()

    fig, ax = plt.subplots(2, 12, figsize=(12, 2.3))
    for c in (0, 1):
        for j in range(12):
            ax[c, j].axis("off")
            if j < len(samples[c]):
                ax[c, j].imshow(samples[c][j])
        ax[c, 0].set_title(pklot.LABELS[c], fontsize=8, loc="left")
    plt.tight_layout(); plt.savefig(res / "figures" / "dataset_samples.png", dpi=130); plt.close()

    ct = df.groupby(["split", "weather"]).size().unstack(fill_value=0)
    ct.plot(kind="bar", figsize=(5.5, 3.2)); plt.ylabel("images"); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(res / "figures" / "dataset_stats.png", dpi=130); plt.close()
    print("Terminé.")


if __name__ == "__main__":
    main()
