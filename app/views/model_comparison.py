"""Dedicated Model Comparison page: fair side-by-side evaluation of the 3 active models."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.ui_theme import render_kpi, render_meta_pills
from parking.inference import ACTIVE_MODELS, get_model_label


def _comparison_signature(root: Path) -> float:
    files = [
        root / "results" / "summary.json",
        root / "models" / "best.json",
        root / "results" / "figures" / "roc.png",
        root / "results" / "figures" / "curve_small_cnn.png",
    ]
    return max((p.stat().st_mtime for p in files if p.exists()), default=0.0)


@st.cache_data(show_spinner=False)
def load_comparison_data(root: str, signature: float) -> dict:
    root_path = Path(root)
    summary_path = root_path / "results" / "summary.json"
    summary: dict = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            summary = {}

    best_info: dict = {}
    best_path = root_path / "models" / "best.json"
    if best_path.exists():
        try:
            best_info = json.loads(best_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            best_info = {}

    return {"summary": summary, "best_info": best_info}


def _build_confusion_matrix_chart(title: str, pm: dict) -> alt.Chart:
    cm_df = pd.DataFrame([
        {"Actual": "Free", "Predicted": "Free", "Count": int(pm.get("tn", 0)), "Cell": "TN"},
        {"Actual": "Free", "Predicted": "Occupied", "Count": int(pm.get("fp", 0)), "Cell": "FP"},
        {"Actual": "Occupied", "Predicted": "Free", "Count": int(pm.get("fn", 0)), "Cell": "FN"},
        {"Actual": "Occupied", "Predicted": "Occupied", "Count": int(pm.get("tp", 0)), "Cell": "TP"},
    ])
    max_val = max(1, int(cm_df["Count"].max()))
    cm_df["Label"] = cm_df.apply(lambda r: f"{r['Cell']}: {r['Count']}", axis=1)
    cm_df["TextColor"] = cm_df["Count"].apply(lambda v: "#ffffff" if v > max_val * 0.5 else "#12233a")

    base = alt.Chart(cm_df).encode(
        x=alt.X("Predicted:N", sort=["Free", "Occupied"], title="Predicted"),
        y=alt.Y("Actual:N", sort=["Free", "Occupied"], title="Actual"),
    )
    rects = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color(
            "Count:Q",
            scale=alt.Scale(scheme="blues", domain=[0, max_val]),
            legend=None,
        ),
        tooltip=["Actual", "Predicted", "Cell", "Count"],
    )
    text = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="Label:N",
        color=alt.Color("TextColor:N", scale=None, legend=None),
    )
    return (rects + text).properties(title=title, height=220)


def render_model_comparison(root: Path) -> None:
    """Render the dedicated 3-model comparison page with tables, charts, and dataset splits."""
    data = load_comparison_data(str(root), _comparison_signature(root))
    summary = data["summary"]
    models_raw: dict = summary.get("models", {})
    models = {k: v for k, v in models_raw.items() if k in ACTIVE_MODELS}

    if not models:
        st.warning(
            "No comparison results found yet. Run `python scripts/04_evaluate.py` to evaluate "
            "the 3 active models on the independent test dataset."
        )
        return

    # Determine best model dynamically from actual test results (never hardcoded)
    best_name = max(
        models.keys(),
        key=lambda n: (
            round(float(models[n].get("patch", {}).get("f1_occ", -1.0)), 6),
            round(float(models[n].get("patch", {}).get("accuracy", -1.0)), 6),
            -float(models[n].get("count", {}).get("mae", 1e9)),
            -float(models[n].get("ms_per_space", 1e9)),
        ),
    )
    best_m = models[best_name]
    best_p = best_m.get("patch", {})
    best_label = get_model_label(best_name)

    st.success(
        f"**Best Model on Independent Test Set (computed dynamically from test metrics):** "
        f"{best_label} ({best_m.get('family', '—')}) — "
        f"F1 = **{best_p.get('f1_occ', 0):.4f}**, Accuracy = **{100 * best_p.get('accuracy', 0):.2f}%**, "
        f"Precision = **{best_p.get('precision_occ', 0):.4f}**, Recall = **{best_p.get('recall_occ', 0):.4f}**, "
        f"Avg inference = **{best_m.get('ms_per_space', 0):.3f} ms/space**."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi("Best Model", best_label, "#2563eb", f"Family: {best_m.get('family', '—')}"), unsafe_allow_html=True)
    k2.markdown(render_kpi("Best Test F1", f"{best_p.get('f1_occ', 0):.4f}", "#27AE60", "Raw predictions (unsmoothed)"), unsafe_allow_html=True)
    k3.markdown(render_kpi("Best Test Accuracy", f"{100 * best_p.get('accuracy', 0):.2f}%", "#8E44AD", f"{summary.get('n_test_spaces', '—')} test spaces"), unsafe_allow_html=True)
    k4.markdown(render_kpi("Best Latency", f"{best_m.get('ms_per_space', 0):.3f} ms", "#E67E22", f"Model size: {best_m.get('model_size_kb', 0):.1f} KB"), unsafe_allow_html=True)

    # Clear train / val / test split disclosure
    datasets = summary.get("datasets", {})
    test_info = summary.get("test_info", {})
    split_dates = datasets.get("index_split_dates", {})
    with st.expander("Train / Validation / Test Dataset Separation (No Data Leakage)", expanded=True):
        split_rows = []
        tr = datasets.get("train", {})
        va = datasets.get("val", {})
        if tr:
            split_rows.append({
                "Split": "Training",
                "Source": tr.get("file", "data/patches_train.npz"),
                "Images": tr.get("n_images", "—"),
                "Spaces / Patches": tr.get("n_patches", "—"),
                "Free (0)": tr.get("n_free", "—"),
                "Occupied (1)": tr.get("n_occupied", "—"),
                "% Occupied": tr.get("pct_occupied", "—"),
            })
        if va:
            split_rows.append({
                "Split": "Validation",
                "Source": va.get("file", "data/patches_val.npz"),
                "Images": va.get("n_images", "—"),
                "Spaces / Patches": va.get("n_patches", "—"),
                "Free (0)": va.get("n_free", "—"),
                "Occupied (1)": va.get("n_occupied", "—"),
                "% Occupied": va.get("pct_occupied", "—"),
            })
        if test_info:
            split_rows.append({
                "Split": "Testing (Held-Out)",
                "Source": test_info.get("source", "demo/"),
                "Images": test_info.get("n_images", summary.get("n_test_images", "—")),
                "Spaces / Patches": test_info.get("n_spaces", summary.get("n_test_spaces", "—")),
                "Free (0)": test_info.get("n_free", "—"),
                "Occupied (1)": test_info.get("n_occupied", "—"),
                "% Occupied": test_info.get("pct_occupied", "—"),
            })
        if split_rows:
            st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")

        pills = ["Raw predictions only (no smoothing)"]
        if split_dates:
            pills.append(
                f"Date overlaps — train/val: {split_dates.get('overlap_train_val', 0)}, "
                f"train/test: {split_dates.get('overlap_train_test', 0)}, "
                f"val/test: {split_dates.get('overlap_val_test', 0)}"
            )
        if test_info.get("weathers"):
            pills.append(f"Test weather: {', '.join(test_info['weathers'])}")
        if test_info.get("dates"):
            pills.append(f"Test dates: {test_info['dates'][0]} → {test_info['dates'][-1]}")
        render_meta_pills(pills)

    # Full comparison table
    st.markdown('<div class="panel-title">Test Set Comparison Table (All 3 Active Models)</div>', unsafe_allow_html=True)
    order = [m for m in ACTIVE_MODELS if m in models]
    rows = []
    for name in order:
        d = models[name]
        p = d.get("patch", {})
        c = d.get("count", {})
        rows.append({
            "Model": get_model_label(name),
            "Family": d.get("family", "—"),
            "Accuracy": p.get("accuracy"),
            "Precision": p.get("precision_occ"),
            "Recall": p.get("recall_occ"),
            "F1-score": p.get("f1_occ"),
            "ROC AUC": p.get("auc"),
            "Avg ms/space": d.get("ms_per_space"),
            "Avg ms/image": d.get("avg_image_ms"),
            "Size (KB)": d.get("model_size_kb"),
            "Train (s)": d.get("train_seconds"),
            "Threshold": d.get("threshold"),
            "Count MAE": c.get("mae"),
        })
    comp_df = pd.DataFrame(rows).set_index("Model")
    styled = (
        comp_df.style
        .format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-score": "{:.4f}",
            "ROC AUC": "{:.4f}",
            "Avg ms/space": "{:.3f}",
            "Avg ms/image": "{:.1f}",
            "Size (KB)": "{:.1f}",
            "Train (s)": "{:.1f}",
            "Threshold": "{:.2f}",
            "Count MAE": "{:.2f}",
        }, na_rep="—")
        .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"], color="#d4efdf")
        .highlight_min(subset=["Avg ms/space", "Avg ms/image", "Size (KB)", "Count MAE"], color="#d4efdf")
    )
    st.dataframe(styled, width="stretch")

    # Charts: Classification metrics
    st.markdown('<div class="panel-title">Classification Metrics Comparison</div>', unsafe_allow_html=True)
    zoom = st.checkbox("Zoom Y-axis to highlight small differences", value=True, key="cmp_zoom_metrics")
    metric_rows = []
    for name in order:
        p = models[name].get("patch", {})
        lbl = get_model_label(name)
        for m_label, m_key in [
            ("Accuracy", "accuracy"),
            ("Precision", "precision_occ"),
            ("Recall", "recall_occ"),
            ("F1-score", "f1_occ"),
        ]:
            if p.get(m_key) is not None:
                metric_rows.append({"Model": lbl, "Metric": m_label, "Score": float(p[m_key])})
    mdf = pd.DataFrame(metric_rows)
    y_min = max(0.0, float(mdf["Score"].min()) - 0.04) if (zoom and not mdf.empty) else 0.0
    cls_chart = (
        alt.Chart(mdf)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", sort=["Accuracy", "Precision", "Recall", "F1-score"], title=""),
            xOffset="Model:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[y_min, 1.0], clamp=True), title="Score"),
            color=alt.Color("Model:N", legend=alt.Legend(orient="top")),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=300)
    )
    st.altair_chart(cls_chart, width="stretch")

    # Efficiency charts: Inference time & Model size
    c_lat, c_sz = st.columns(2)
    eff_df = pd.DataFrame([
        {
            "Model": get_model_label(n),
            "ms/space": float(models[n].get("ms_per_space", 0.0)),
            "ms/image": float(models[n].get("avg_image_ms", 0.0)),
            "Size (KB)": float(models[n].get("model_size_kb", 0.0)),
            "F1-score": float(models[n].get("patch", {}).get("f1_occ", 0.0)),
        }
        for n in order
    ])

    with c_lat:
        st.markdown('<div class="panel-title">Average Inference Time (ms / space)</div>', unsafe_allow_html=True)
        lat_chart = (
            alt.Chart(eff_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", title="", axis=alt.Axis(labelAngle=-10)),
                y=alt.Y("ms/space:Q", title="ms / space (lower is faster)"),
                color=alt.Color("Model:N", legend=None),
                tooltip=[
                    "Model",
                    alt.Tooltip("ms/space:Q", format=".3f"),
                    alt.Tooltip("ms/image:Q", format=".1f"),
                ],
            )
            .properties(height=270)
        )
        st.altair_chart(lat_chart, width="stretch")

    with c_sz:
        st.markdown('<div class="panel-title">Model File Size (KB)</div>', unsafe_allow_html=True)
        sz_chart = (
            alt.Chart(eff_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", title="", axis=alt.Axis(labelAngle=-10)),
                y=alt.Y("Size (KB):Q", title="Checkpoint size in KB (lower is smaller)"),
                color=alt.Color("Model:N", legend=None),
                tooltip=["Model", alt.Tooltip("Size (KB):Q", format=".1f")],
            )
            .properties(height=270)
        )
        st.altair_chart(sz_chart, width="stretch")

    # Confusion matrices side by side
    st.markdown('<div class="panel-title">Confusion Matrices (Independent Test Set)</div>', unsafe_allow_html=True)
    cm_cols = st.columns(len(order))
    for col, name in zip(cm_cols, order):
        with col:
            pm = models[name].get("patch", {})
            chart = _build_confusion_matrix_chart(
                f"{get_model_label(name)} (F1={pm.get('f1_occ', 0):.4f})", pm
            )
            st.altair_chart(chart, width="stretch")

    # Additional diagnostic figures generated by scripts/04_evaluate.py & scripts/03_train_dl.py
    roc_path = root / "results" / "figures" / "roc.png"
    cnn_curve_path = root / "results" / "figures" / "curve_small_cnn.png"
    if roc_path.exists() or cnn_curve_path.exists():
        with st.expander("ROC Curves & Small CNN Training Curve", expanded=False):
            fc1, fc2 = st.columns(2)
            if roc_path.exists():
                fc1.image(str(roc_path), caption="ROC Curves (Independent Test Set)", width="stretch")
            if cnn_curve_path.exists():
                fc2.image(str(cnn_curve_path), caption="Small CNN Training & Validation Curves", width="stretch")

    st.caption(
        "Archived models (HOG + PCA + RBF SVM, Fusion + Gradient Boosting, MobileNetV2) are kept in "
        "`models/archive/` and `parking/archive_models.py` for reproducibility and are excluded from this application."
    )
