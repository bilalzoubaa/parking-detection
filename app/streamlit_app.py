"""Smart Parking Occupancy System (PKLot) — Streamlit Entry Point.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui_theme import inject_theme, render_hero  # noqa: E402
from app.views.image_detection import render_image_detection  # noqa: E402
from app.views.video_analysis import render_video_analysis  # noqa: E402
from parking import pklot  # noqa: E402
from parking.inference import SpaceClassifier, get_model_label, list_models  # noqa: E402

st.set_page_config(page_title="Smart Parking · PKLot AI", page_icon="🅿️", layout="wide")
inject_theme()


@st.cache_resource
def get_classifier(path: str) -> SpaceClassifier:
    return SpaceClassifier(path)


@st.cache_data
def get_config(path: str) -> dict:
    return pklot.load_spaces_config(path)


def _discover_configs(configs_dir: Path) -> list[str]:
    return sorted(p.stem.replace("spaces_", "") for p in configs_dir.glob("spaces_*.json"))


def _default_model_index(model_paths: list[Path], best_file: Path) -> int:
    if best_file.exists():
        try:
            best_name = Path(json.loads(best_file.read_text(encoding="utf-8"))["path"]).name
            names = [m.name for m in model_paths]
            if best_name in names:
                return names.index(best_name)
        except Exception:
            pass
    return 0


def main() -> None:
    cams = _discover_configs(ROOT / "configs")
    models = list_models(ROOT / "models")

    if not cams or not models:
        st.error("Missing parking configuration (`configs/spaces_*.json`) or trained models (`models/`). "
                 "Run scripts 01–04 first.")
        st.stop()

    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        camera = st.selectbox("Parking Camera Layout", cams)
        cfg = get_config(str(ROOT / "configs" / f"spaces_{camera}.json"))
        st.caption(
            f"{len(cfg['spaces'])} spaces · Reference {cfg['image_width']}×{cfg['image_height']} px"
        )

        default_idx = _default_model_index(models, ROOT / "models" / "best.json")
        selected_model_path = st.selectbox(
            "Classification Model",
            models,
            index=default_idx,
            format_func=lambda p: f"{get_model_label(p.stem)} ({p.suffix})",
        )
        clf = get_classifier(str(selected_model_path))

        val_f1 = clf.metadata.get("val", {}).get("f1_occ")
        if val_f1 is not None:
            st.caption(f"Family: **{clf.family}** · Val F1: **{val_f1:.4f}** · Default thr: **{clf.threshold:.2f}**")
        else:
            st.caption(f"Family: **{clf.family}** · Default threshold: **{clf.threshold:.2f}**")

        threshold = st.slider(
            "Occupancy Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(clf.threshold),
            step=0.05,
            help="A parking space is classified as Occupied when P(occupied) >= threshold.",
        )

        st.divider()
        st.markdown("## 🎨 Display")
        show_ids = st.checkbox("Show space IDs", value=False)
        show_probs = st.checkbox("Show confidence (%)", value=False)
        overlay_alpha = st.slider("Overlay opacity", 0.10, 0.65, 0.30, 0.05)

    render_hero(
        ROOT,
        title="Smart Parking Occupancy Detection",
        subtitle=(
            "PKLot patch-based classification using HOG+SVM, Random Forest, Fusion Gradient Boosting, "
            "and PyTorch CNN / MobileNetV2 — preserving fixed-camera perspective geometry."
        ),
    )

    tab_img, tab_vid = st.tabs(["🖼️ Image Detection", "🎥 Video Analysis"])
    with tab_img:
        render_image_detection(
            root=ROOT,
            camera=camera,
            cfg=cfg,
            clf=clf,
            threshold=threshold,
            show_ids=show_ids,
            show_probs=show_probs,
            overlay_alpha=overlay_alpha,
        )
    with tab_vid:
        render_video_analysis(
            camera=camera,
            cfg=cfg,
            clf=clf,
            threshold=threshold,
            show_ids=show_ids,
            show_probs=show_probs,
            overlay_alpha=overlay_alpha,
        )


if __name__ == "__main__":
    main()
