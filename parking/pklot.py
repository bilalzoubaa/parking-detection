"""Lecture de PKLot : annotations XML, extraction de vignettes, découpage des données.

Arborescence attendue (jeu PKLot d'origine) ::

    PKLot/PKLot/<CAMERA>/<METEO>/<AAAA-MM-JJ>/<AAAA-MM-JJ_HH_MM_SS>.jpg|.xml

avec CAMERA in {PUCPR, UFPR04, UFPR05} et METEO in {Sunny, Cloudy, Rainy}.
Dans le XML, ``occupied="1"`` signifie place occupée, ``"0"`` place libre.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PATCH_SIZE = 64          # côté (px) des vignettes carrées données aux classifieurs
LABELS = {0: "libre", 1: "occupée"}


# --------------------------------------------------------------------------- XML
def order_points(pts: np.ndarray) -> np.ndarray:
    """Ordonne 4 points en (haut-gauche, haut-droit, bas-droit, bas-gauche)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()          # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _rect_to_contour(cx, cy, w, h, angle_deg) -> np.ndarray:
    box = cv2.boxPoints(((cx, cy), (w, h), angle_deg))
    return order_points(box)


def _parse_xml_root(root: ET.Element) -> list[dict]:
    """Extract labeled parking spaces from a parsed PKLot XML root element."""
    spaces = []
    for sp in root.iter("space"):
        occ = sp.get("occupied")
        if occ is None:                         # place non étiquetée -> ignorée
            continue
        contour = [(float(p.get("x")), float(p.get("y"))) for p in sp.iter("point")]
        if len(contour) == 4:
            pts = order_points(np.array(contour))
        else:                                   # repli : rectangle orienté
            rr = sp.find("rotatedRect")
            c, s, a = rr.find("center"), rr.find("size"), rr.find("angle")
            pts = _rect_to_contour(float(c.get("x")), float(c.get("y")),
                                   float(s.get("w")), float(s.get("h")), float(a.get("d")))
        spaces.append({"id": int(sp.get("id")), "occupied": int(occ),
                       "contour": pts, "center": pts.mean(axis=0)})
    return spaces


def parse_xml(xml_path: str | Path) -> list[dict]:
    """Retourne la liste des places annotées : id, occupied (0/1), contour (4x2), centre."""
    return _parse_xml_root(ET.parse(str(xml_path)).getroot())


def parse_xml_bytes(xml_bytes: bytes) -> list[dict]:
    """Parse labeled parking spaces directly from XML bytes without temp files."""
    return _parse_xml_root(ET.fromstring(xml_bytes))


def filter_roi(spaces: list[dict], roi: tuple[float, float, float, float] | None) -> list[dict]:
    """Ne garde que les places dont le centre est dans le rectangle roi=(x1,y1,x2,y2)."""
    if roi is None:
        return spaces
    x1, y1, x2, y2 = roi
    return [s for s in spaces if x1 <= s["center"][0] <= x2 and y1 <= s["center"][1] <= y2]


# ------------------------------------------------------------------ vignettes
def extract_patch(img_bgr: np.ndarray, contour: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    """Redresse la place (transformation de perspective) en une vignette RGB size x size."""
    src = order_points(contour)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(img_bgr, M, (size, size), flags=cv2.INTER_AREA,
                                borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)


def extract_patches(img_bgr: np.ndarray, spaces: list[dict], size: int = PATCH_SIZE) -> np.ndarray:
    if not spaces:
        return np.zeros((0, size, size, 3), np.uint8)
    return np.stack([extract_patch(img_bgr, s["contour"], size) for s in spaces])


# ---------------------------------------------------------------------- index
_STEM = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})")


def build_index(root: str | Path, camera: str) -> pd.DataFrame:
    """Parcourt PKLot/<camera> et retourne un DataFrame (une ligne par image)."""
    root = Path(root)
    rows = []
    for jpg in sorted((root / camera).glob("*/*/*.jpg")):
        xml = jpg.with_suffix(".xml")
        if not xml.exists():
            continue
        weather, date = jpg.parent.parent.name, jpg.parent.name
        m = _STEM.search(jpg.stem)
        hour = int(m.group(2)) if m else -1
        rows.append(dict(image=str(jpg), xml=str(xml), camera=camera,
                         weather=weather, date=date, hour=hour, stem=jpg.stem))
    if not rows:
        raise FileNotFoundError(f"Aucune image trouvée dans {root / camera}")
    return pd.DataFrame(rows)


def subsample(df: pd.DataFrame, step: int = 10, max_per_day: int | None = 20) -> pd.DataFrame:
    """Sous-échantillonne dans le temps : 1 image sur ``step`` par jour (images très corrélées)."""
    out = []
    for _, g in df.sort_values("stem").groupby(["weather", "date"]):
        g = g.iloc[::max(1, step)]
        if max_per_day:
            idx = np.linspace(0, len(g) - 1, min(max_per_day, len(g))).round().astype(int)
            g = g.iloc[np.unique(idx)]
        out.append(g)
    return pd.concat(out).reset_index(drop=True)


def assign_splits(df: pd.DataFrame, ratios=(0.6, 0.2, 0.2)) -> pd.DataFrame:
    """Découpage **par jours entiers** (et par météo) pour éviter la fuite de données.

    Deux images prises à quelques secondes d'écart sont quasi identiques ; les mettre l'une
    dans train et l'autre dans test gonflerait artificiellement les scores. On découpe donc
    chronologiquement par journées, séparément pour chaque condition météo.
    """
    df = df.copy()
    df["split"] = "train"
    for weather, g in df.groupby("weather"):
        dates = sorted(g["date"].unique())
        n = len(dates)
        n_tr = max(1, int(round(ratios[0] * n)))
        n_va = max(1, int(round(ratios[1] * n))) if n >= 3 else 0
        tr, va = set(dates[:n_tr]), set(dates[n_tr:n_tr + n_va])
        for i in g.index:
            d = df.at[i, "date"]
            df.at[i, "split"] = "train" if d in tr else ("val" if d in va else "test")
    return df


# ------------------------------------------------------------------ config JSON
def save_spaces_config(path: str | Path, camera: str, spaces: list[dict], img_size: tuple[int, int],
                       roi=None, ref_image: str | None = None) -> None:
    cfg = {"camera": camera, "image_width": int(img_size[0]), "image_height": int(img_size[1]),
           "roi": list(roi) if roi else None, "reference_image": ref_image,
           "spaces": [{"id": s["id"], "contour": np.asarray(s["contour"]).round(1).tolist()}
                      for s in spaces]}
    Path(path).write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def load_spaces_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["spaces"]:
        s["contour"] = np.asarray(s["contour"], dtype=np.float32)
        s["center"] = s["contour"].mean(axis=0)
    return cfg
