"""Visualisation : contours verts (libre) / rouges (occupée) et bandeau de comptage."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, BLUE = (60, 190, 60), (50, 50, 220), (219, 152, 52)      # BGR


def draw_overlay(img_bgr: np.ndarray, spaces: list[dict], occupied, show_ids: bool = False,
                 probs=None, truth=None, alpha: float = 0.30) -> np.ndarray:
    """Dessine chaque place. Si ``truth`` est fourni, les erreurs sont entourées en bleu."""
    out = img_bgr.copy()
    fill = img_bgr.copy()
    for k, s in enumerate(spaces):
        poly = np.asarray(s["contour"], dtype=np.int32).reshape(-1, 1, 2)
        color = RED if occupied[k] else GREEN
        cv2.fillPoly(fill, [poly], color)
    out = cv2.addWeighted(fill, alpha, out, 1 - alpha, 0)
    for k, s in enumerate(spaces):
        poly = np.asarray(s["contour"], dtype=np.int32).reshape(-1, 1, 2)
        color = RED if occupied[k] else GREEN
        cv2.polylines(out, [poly], True, color, 2, cv2.LINE_AA)
        if truth is not None and int(truth[k]) != int(occupied[k]):
            cv2.polylines(out, [poly], True, BLUE, 4, cv2.LINE_AA)
        if show_ids:
            cx, cy = np.asarray(s["center"]).astype(int)
            cv2.putText(out, str(s["id"]), (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
    n_free = int((np.asarray(occupied) == 0).sum())
    txt = f"Libres: {n_free} / {len(spaces)}"
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(out, (8, 8), (w + 24, h + 24), (30, 30, 30), -1)
    cv2.putText(out, txt, (16, h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out
