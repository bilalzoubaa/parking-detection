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

from app.ui_theme import inject_theme, render_hero, render_navbar  # noqa: E402
from app.views.image_detection import render_image_detection  # noqa: E402
from app.views.model_comparison import render_model_comparison  # noqa: E402
from app.views.model_metrics import render_model_metrics  # noqa: E402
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


def _best_model_name(best_file: Path) -> str | None:
    if not best_file.exists():
        return None
    try:
        return Path(json.loads(best_file.read_text(encoding="utf-8"))["path"]).stem
    except Exception:
        return None


def _default_model_index(model_paths: list[Path], best_name: str | None) -> int:
    names = [m.stem for m in model_paths]
    return names.index(best_name) if best_name in names else 0


def main() -> None:
    cams = _discover_configs(ROOT / "configs")
    models = list_models(ROOT / "models")

    if not cams or not models:
        st.error("Missing parking configuration (`configs/spaces_*.json`) or trained models (`models/`). "
                 "Run scripts 01–04 first.")
        st.stop()

    best_name = _best_model_name(ROOT / "models" / "best.json")

    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        camera = st.selectbox("Parking Camera Layout", cams)
        cfg = get_config(str(ROOT / "configs" / f"spaces_{camera}.json"))
        st.caption(
            f"{len(cfg['spaces'])} spaces · Reference {cfg['image_width']}×{cfg['image_height']} px"
        )

        selected_model_path = st.selectbox(
            "Classification Model",
            models,
            index=_default_model_index(models, best_name),
            format_func=lambda p: f"{get_model_label(p.stem)} ({p.suffix})",
        )
        try:
            clf = get_classifier(str(selected_model_path))
        except Exception as exc:
            st.error(f"Failed to load model `{selected_model_path.name}`: {exc}")
            st.stop()

        val = clf.metadata.get("val", {})
        bits = [f"Family: **{clf.family}**", f"Default thr: **{clf.threshold:.2f}**"]
        if val.get("f1_occ") is not None:
            bits.insert(0, f"Val F1: **{val['f1_occ']:.4f}**")
        st.caption(" · ".join(bits))
        if best_name == clf.name:
            st.caption("⭐ Selected as best model by `04_evaluate.py`")

        threshold = st.slider(
            "Occupancy Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(clf.threshold),
            step=0.05,
            key=f"threshold_{clf.name}",
            help="A parking space is classified as Occupied when P(occupied) >= threshold.",
        )

        st.divider()
        st.markdown("## 🎨 Display")
        show_ids = st.checkbox("Show space IDs", value=False)
        show_probs = st.checkbox("Show confidence (%)", value=False)
        overlay_alpha = st.slider("Overlay opacity", 0.10, 0.65, 0.30, 0.05)

    render_navbar(ROOT)
    render_hero(
        ROOT,
        title="Smart Parking Occupancy Detection",
        subtitle=(
            "PKLot patch-based classification using 3 active models: "
            "HOG + Linear SVM, LBP + HSV + Random Forest, and Small CNN (PyTorch) — "
            "preserving fixed-camera perspective geometry."
        ),
    )

    tab_img, tab_vid, tab_cmp, tab_metrics = st.tabs(
        ["🖼️ Image Detection", "🎥 Video Analysis", "⚖️ Model Comparison", "📊 Model Metrics"]
    )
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
    with tab_cmp:
        render_model_comparison(ROOT)
    with tab_metrics:
        render_model_metrics(ROOT, clf)


if __name__ == "__main__":
    main()