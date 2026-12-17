"""Génère un MINI jeu factice au format PKLot (images + XML) pour tester le pipeline sans télécharger
les 12 000 images. ATTENTION : ce jeu est synthétique, il ne sert qu'à vérifier que le code tourne ;
aucun résultat du rapport ne doit en provenir.

    python scripts/make_synthetic_pklot.py --out PKLot_synth/PKLot
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720
WEATHER = {"Sunny": (1.00, 4), "Cloudy": (0.80, 6), "Rainy": (0.62, 10)}   # (luminosité, bruit)


def make_layout(rng):
    spaces, sid = [], 1
    for row_y, ang in [(230, 4.0), (470, -4.0)]:
        for i in range(12):
            cx, cy, w, h = 140 + i * 90, row_y + 3 * np.sin(i / 2), 78, 150
            box = cv2.boxPoints(((float(cx), float(cy)), (float(w), float(h)), float(ang + rng.normal(0, .4))))
            spaces.append({"id": sid, "contour": box})
            sid += 1
    return spaces


def draw_scene(spaces, occ, bright, noise, rng):
    img = np.full((H, W, 3), (95, 95, 98), np.uint8)
    img = (img.astype(np.float32) + rng.normal(0, 3, img.shape)).clip(0, 255).astype(np.uint8)
    for s in spaces:
        cv2.polylines(img, [s["contour"].astype(np.int32)], True, (225, 225, 225), 3, cv2.LINE_AA)
    for s, o in zip(spaces, occ):
        if not o:
            continue
        c = s["contour"].mean(0)
        col = tuple(int(v) for v in rng.integers(30, 235, 3))
        body = cv2.boxPoints(((float(c[0]), float(c[1])), (float(60 + rng.integers(-4, 5)), float(118 + rng.integers(-8, 9))), float(4 * np.sign(rng.normal()))))
        cv2.fillPoly(img, [body.astype(np.int32)], col)
        win = cv2.boxPoints(((float(c[0]), float(c[1] - 10)), (46.0, 34.0), 0.0))
        cv2.fillPoly(img, [win.astype(np.int32)], (45, 45, 55))
        cv2.polylines(img, [body.astype(np.int32)], True, (20, 20, 20), 2, cv2.LINE_AA)
    img = img.astype(np.float32) * bright + rng.normal(0, noise, img.shape)
    if bright < 0.7:
        img[..., 0] *= 1.12                       # teinte bleutée (BGR) pour la pluie
    return img.clip(0, 255).astype(np.uint8)


def write_xml(path, spaces, occ):
    lines = ['<?xml version="1.0"?>', '<parking id="synth">']
    for s, o in zip(spaces, occ):
        c = s["contour"].mean(0)
        lines += [f'  <space id="{s["id"]}" occupied="{int(o)}">',
                  f'    <rotatedRect><center x="{c[0]:.0f}" y="{c[1]:.0f}"/><size w="78" h="150"/><angle d="0"/></rotatedRect>',
                  "    <contour>" + "".join(f'<point x="{x:.0f}" y="{y:.0f}"/>' for x, y in s["contour"]) + "</contour>",
                  "  </space>"]
    lines.append("</parking>")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="PKLot_synth/PKLot")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--per-day", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    spaces = make_layout(rng)
    for weather, (bright, noise) in WEATHER.items():
        for d in range(a.days):
            date = f"2012-{9 + list(WEATHER).index(weather)}-{d + 1:02d}".replace("2012-9", "2012-09")
            folder = Path(a.out) / "SYNTH" / weather / date
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(a.per_day):
                hour = 7 + k * 2
                p_occ = 0.25 + 0.5 * np.sin(np.pi * (hour - 6) / 12) ** 2
                occ = rng.random(len(spaces)) < p_occ
                img = draw_scene(spaces, occ, bright * rng.uniform(.9, 1.1), noise, rng)
                stem = f"{date}_{hour:02d}_{rng.integers(0, 59):02d}_{rng.integers(0, 59):02d}"
                cv2.imwrite(str(folder / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                write_xml(folder / f"{stem}.xml", spaces, occ)
    print("Jeu synthétique écrit dans", a.out)


if __name__ == "__main__":
    main()
