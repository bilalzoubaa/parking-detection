"""Visualisation : contours verts (libre) / rouges (occupée) et bandeau de comptage."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, BLUE = (60, 190, 60), (50, 50, 220), (219, 152, 52)      # BGR


def draw_overlay(img_bgr: np.ndarray, spaces: list[dict], occupied, show_ids: bool = False,
                 probs=None, truth=None, alpha: float = 0.30, show_probs: bool = False,
                 banner_extra: str | None = None) -> np.ndarray:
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
        if truth is not None and truth[k] in (0, 1) and int(truth[k]) != int(occupied[k]):
            cv2.polylines(out, [poly], True, BLUE, 4, cv2.LINE_AA)
        if show_ids or (show_probs and probs is not None):
            cx, cy = np.asarray(s["center"]).astype(int)
            parts = []
            if show_ids:
                parts.append(str(s["id"]))
            if show_probs and probs is not None:
                parts.append(f"{100 * float(probs[k]):.0f}%")
            label = " ".join(parts)
            cv2.putText(out, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(out, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (255, 255, 255), 1, cv2.LINE_AA)
    n_free = int((np.asarray(occupied) == 0).sum())
    n_occ = int((np.asarray(occupied) == 1).sum())
    txt = f"Free: {n_free}/{len(spaces)} | Occ: {n_occ}"
    if banner_extra:
        txt = f"{txt} | {banner_extra}"
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.rectangle(out, (8, 8), (w + 26, h + 26), (22, 32, 44), -1)
    cv2.putText(out, txt, (17, h + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    return out
