"""Feature 3: Model metrics (validation + test) and cross-model comparison."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.ui_theme import render_kpi, render_meta_pills
from parking.inference import ACTIVE_MODELS, SpaceClassifier, get_model_label


def _metrics_signature(root: Path) -> float:
    files = list((root / "models").glob("*.json")) + [root / "results" / "summary.json"]
    return max((p.stat().st_mtime for p in files if p.exists()), default=0.0)


@st.cache_data(show_spinner=False)
def load_all_metrics(root: str, signature: float) -> dict:
    root = Path(root)
    val: dict = {}
    for meta_path in sorted((root / "models").glob("*.json")):
        if meta_path.name == "best.json":
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "val" in data and meta_path.stem in ACTIVE_MODELS:
            val[meta_path.stem] = data

    test: dict = {}
    summary_path = root / "results" / "summary.json"
    if summary_path.exists():
        try:
            test = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            test = {}

    best = None
    best_path = root / "models" / "best.json"
    if best_path.exists():
        try:
            best = json.loads(best_path.read_text(encoding="utf-8")).get("best")
        except (OSError, json.JSONDecodeError):
            best = None

    return {"val": val, "test": test, "best": best}


def _fmt_value(v):
    if v is None:
        return None
    if isinstance(v, int):
        return v
    return round(float(v), 4)


def _val_table(m: dict) -> pd.DataFrame:
    keys = [
        ("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
        ("Precision (occupied)", "precision_occ"), ("Recall (occupied)", "recall_occ"),
        ("F1 (occupied)", "f1_occ"), ("Precision (free)", "precision_free"),
        ("Recall (free)", "recall_free"), ("F1 (free)", "f1_free"),
        ("ROC AUC", "auc"), ("Samples", "n"),
    ]
    rows = [(label, m.get(key)) for label, key in keys if m.get(key) is not None]
    df = pd.DataFrame(rows, columns=["Metric", "Value"])
    df["Value"] = df["Value"].map(_fmt_value)
    return df


def _test_table(patch: dict, count: dict) -> pd.DataFrame:
    rows = [
        ("Accuracy", patch.get("accuracy")),
        ("Precision (occupied)", patch.get("precision_occ")),
        ("Recall (occupied)", patch.get("recall_occ")),
        ("F1 (occupied)", patch.get("f1_occ")),
        ("ROC AUC", patch.get("auc")),
        ("Count MAE", count.get("mae")),
        ("Count RMSE", count.get("rmse")),
        ("Count bias", count.get("bias")),
        ("Exact match (%)", count.get("exact_pct")),
        ("Within ±1 (%)", count.get("within1_pct")),
        ("Within ±2 (%)", count.get("within2_pct")),
        ("R²", count.get("r2")),
    ]
    df = pd.DataFrame([(k, v) for k, v in rows if v is not None], columns=["Metric", "Value"])
    df["Value"] = df["Value"].map(_fmt_value)
    return df


def render_model_metrics(root: Path, clf: SpaceClassifier) -> None:
    metrics = load_all_metrics(str(root), _metrics_signature(root))
    meta = metrics["val"].get(clf.name, {})
    val_m = meta.get("val", {})
    test_m = metrics["test"].get("models", {}).get(clf.name, {})
    test_patch = test_m.get("patch", {})
    test_count = test_m.get("count", {})
    is_best = clf.name == metrics["best"]

    render_meta_pills([
        f"Model: {clf.display_name}",
        f"Family: {clf.family}",
        f"Default threshold: {clf.threshold:.2f}",
        f"Train samples: {meta.get('n_train', '—')}",
        f"Train time: {meta['train_seconds']:.1f} s" if meta.get("train_seconds") else "",
        f"Params: {meta['n_params']:,}" if meta.get("n_params") else "",
        "⭐ Best model" if is_best else "",
    ])

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi("Val F1 (occupied)", f"{val_m['f1_occ']:.4f}" if val_m else "—",
                           "#2980B9", "Validation split"), unsafe_allow_html=True)
    k2.markdown(render_kpi("Test F1 (occupied)", f"{test_patch['f1_occ']:.4f}" if test_patch else "—",
                           "#8E44AD", "Held-out test days"), unsafe_allow_html=True)
    k3.markdown(render_kpi("Accuracy", f"{100 * val_m['accuracy']:.2f}%" if val_m else "—",
                           "#27AE60", "Validation"), unsafe_allow_html=True)
    auc = test_patch.get("auc") or val_m.get("auc")
    k4.markdown(render_kpi("ROC AUC", f"{auc:.4f}" if auc else "—", "#E67E22", "Area under ROC"),
                unsafe_allow_html=True)

    c_val, c_test = st.columns(2)
    with c_val:
        st.markdown('<div class="panel-title">Validation Metrics</div>', unsafe_allow_html=True)
        if val_m:
            st.dataframe(_val_table(val_m), hide_index=True, width="stretch")
        else:
            st.info("No validation metrics found for this model.")
    with c_test:
        st.markdown('<div class="panel-title">Test Metrics</div>', unsafe_allow_html=True)
        if test_patch:
            st.dataframe(_test_table(test_patch, test_count), hide_index=True, width="stretch")
        else:
            st.info("Run `scripts/04_evaluate.py` to generate `results/summary.json`.")

    if all(k in val_m for k in ("tn", "fp", "fn", "tp")):
        st.markdown('<div class="panel-title">Validation Confusion Matrix</div>', unsafe_allow_html=True)
        cm = pd.DataFrame(
            [[val_m["tn"], val_m["fp"]], [val_m["fn"], val_m["tp"]]],
            index=["Actual: Free", "Actual: Occupied"],
            columns=["Predicted: Free", "Predicted: Occupied"],
        )
        st.dataframe(cm.style.background_gradient(cmap="Blues"), width="stretch")

    with st.expander("Compare all active models (test set)", expanded=False):
        test_all = {k: v for k, v in metrics["test"].get("models", {}).items() if k in ACTIVE_MODELS}
        if not test_all:
            st.info("No `results/summary.json` yet — run `scripts/04_evaluate.py`.")
        else:
            rows = []
            for name, data in test_all.items():
                p, c = data.get("patch", {}), data.get("count", {})
                rows.append({
                    "Model": get_model_label(name),
                    "Family": data.get("family", "—"),
                    "Accuracy": p.get("accuracy"),
                    "Precision": p.get("precision_occ"),
                    "Recall": p.get("recall_occ"),
                    "F1 (occ)": p.get("f1_occ"),
                    "AUC": p.get("auc"),
                    "MAE (free count)": c.get("mae"),
                    "ms/space": data.get("ms_per_space"),
                    "Size (KB)": data.get("model_size_kb"),
                })
            df = pd.DataFrame(rows).set_index("Model").sort_values("F1 (occ)", ascending=False)
            styled = df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 (occ)", "AUC"], color="#d4efdf"
            ).highlight_min(
                subset=["MAE (free count)", "ms/space", "Size (KB)"], color="#d4efdf"
            )
            st.dataframe(styled, width="stretch")