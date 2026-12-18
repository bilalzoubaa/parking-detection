"""Feature 1: Image Upload & Parking Occupancy Detection view."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from app.ui_theme import render_kpi, render_meta_pills
from parking import viz
from parking.inference import SpaceClassifier, align_ground_truth, analyze_image


def _decode_image_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _match_xml_for_image(image_name: str, xml_uploads: list) -> bytes | None:
    if not xml_uploads:
        return None
    stem = Path(image_name).stem
    for x in xml_uploads:
        if Path(x.name).stem == stem:
            return x.getvalue()
    if len(xml_uploads) == 1:
        return xml_uploads[0].getvalue()
    return None


def _build_space_table(spaces: list[dict], res: dict, truth: np.ndarray | None) -> pd.DataFrame:
    df = pd.DataFrame({
        "Space ID": [s["id"] for s in spaces],
        "Status": np.where(res["occupied"] == 1, "Occupied", "Free"),
        "P(Occupied)": np.round(res["prob_occupied"].astype(float), 4),
    })
    if truth is not None:
        gt_labels = np.where(truth == 1, "Occupied", np.where(truth == 0, "Free", "Unlabeled"))
        df["Ground Truth"] = gt_labels
        df["Match"] = [
            "N/A" if t not in (0, 1) else ("Correct" if int(t) == int(p) else "Mismatch")
            for t, p in zip(truth, res["occupied"])
        ]
    return df


def render_image_detection(
    root: Path,
    camera: str,
    cfg: dict,
    clf: SpaceClassifier,
    threshold: float,
    show_ids: bool,
    show_probs: bool,
    overlay_alpha: float,
) -> None:
    """Render the image upload / demo gallery parking occupancy detection workflow."""
    spaces = cfg["spaces"]
    ref_size = (int(cfg["image_width"]), int(cfg["image_height"]))

    demo_images = sorted((root / "demo").glob("*.jpg"))
    source_options = ["Upload Image(s)", "Demo Gallery"] if demo_images else ["Upload Image(s)"]
    source_mode = st.radio("Image Source", source_options, horizontal=True)

    items: list[dict] = []
    if source_mode == "Upload Image(s)":
        c_up1, c_up2 = st.columns([2, 1])
        img_uploads = c_up1.file_uploader(
            "Upload parking lot image(s) (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="Use images taken from the same fixed camera viewpoint as the selected parking configuration.",
        )
        xml_uploads = c_up2.file_uploader(
            "(Optional) PKLot .xml annotation(s)",
            type=["xml"],
            accept_multiple_files=True,
            help="Optional ground-truth XML file(s) matched by filename to compute space-level accuracy.",
        )
        for up in img_uploads or []:
            decoded = _decode_image_bytes(up.getvalue())
            if decoded is None:
                st.warning(f"Could not decode `{up.name}` as an image.")
                continue
            items.append({
                "name": up.name,
                "image": decoded,
                "xml_bytes": _match_xml_for_image(up.name, xml_uploads or []),
            })
    else:
        choice = st.selectbox("Select Demo Image", [d.name for d in demo_images])
        if choice:
            img_path = root / "demo" / choice
            decoded = cv2.imread(str(img_path))
            xml_path = img_path.with_suffix(".xml")
            if decoded is not None:
                items.append({
                    "name": choice,
                    "image": decoded,
                    "xml_bytes": xml_path.read_bytes() if xml_path.exists() else None,
                })
            else:
                st.error(f"Failed to read demo image `{choice}`.")

    if not items:
        st.info("Upload one or more parking lot images above, or switch to **Demo Gallery** to test immediately.")
        return

    # Run detection across all selected/uploaded images
    results_list: list[dict] = []
    with st.spinner(f"Analyzing {len(items)} image(s) across {len(spaces)} parking spaces..."):
        for item in items:
            res = analyze_image(item["image"], spaces, clf, ref_size=ref_size, threshold=threshold)
            truth, n_matched = (None, 0)
            if item["xml_bytes"]:
                try:
                    truth, n_matched = align_ground_truth(item["xml_bytes"], spaces)
                except Exception as exc:
                    st.warning(f"Could not parse XML for `{item['name']}`: {exc}")
            out_img = viz.draw_overlay(
                res["image"],
                spaces,
                res["occupied"],
                show_ids=show_ids,
                probs=res["prob_occupied"],
                truth=truth,
                alpha=overlay_alpha,
                show_probs=show_probs,
            )
            results_list.append({
                "name": item["name"],
                "res": res,
                "truth": truth,
                "n_matched": n_matched,
                "annotated": out_img,
            })

    # Active image selector when multiple images are uploaded
    active_idx = 0
    if len(results_list) > 1:
        active_name = st.selectbox(
            "Inspect Image",
            [r["name"] for r in results_list],
            index=0,
        )
        active_idx = next(i for i, r in enumerate(results_list) if r["name"] == active_name)

    current = results_list[active_idx]
    res = current["res"]
    truth = current["truth"]
    n_matched = current["n_matched"]
    out_img = current["annotated"]
    occ_pct = 100.0 * res["occupancy_rate"]

    # Persist latest image detection result in session state for downstream modules
    st.session_state["last_image_result"] = {
        "source_name": current["name"],
        "camera": camera,
        "model": clf.name,
        "model_label": clf.display_name,
        "threshold": res["threshold"],
        "n_free": res["n_free"],
        "n_occupied": res["n_occupied"],
        "n_total": res["n_total"],
        "occupancy_rate": res["occupancy_rate"],
        "elapsed_ms": res["elapsed_ms"],
        "ms_per_space": res["ms_per_space"],
        "prob_occupied": res["prob_occupied"],
        "occupied": res["occupied"],
    }

    # KPI summary row
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi("Free Spaces", res["n_free"], "#27AE60", "Available spots"), unsafe_allow_html=True)
    k2.markdown(render_kpi("Occupied Spaces", res["n_occupied"], "#E74C3C", "Vehicles detected"), unsafe_allow_html=True)
    k3.markdown(render_kpi("Total Spaces", res["n_total"], "#2980B9", f"Camera: {camera}"), unsafe_allow_html=True)
    if truth is not None and n_matched > 0:
        valid_mask = (truth == 0) | (truth == 1)
        acc = float((truth[valid_mask] == res["occupied"][valid_mask]).mean())
        k4.markdown(
            render_kpi(
                "Ground-Truth Accuracy",
                f"{100.0 * acc:.1f}%",
                "#8E44AD",
                f"{n_matched}/{res['n_total']} labeled spaces · {occ_pct:.0f}% occ.",
            ),
            unsafe_allow_html=True,
        )
    else:
        k4.markdown(
            render_kpi("Occupancy Rate", f"{occ_pct:.1f}%", "#8E44AD", f"Threshold: {res['threshold']:.2f}"),
            unsafe_allow_html=True,
        )

    resize_note = (
        f"Resized {res['resized_from'][0]}×{res['resized_from'][1]} → {ref_size[0]}×{ref_size[1]}"
        if res["resized_from"]
        else f"Native {ref_size[0]}×{ref_size[1]} px"
    )
    render_meta_pills([
        f"Model: {clf.display_name} ({clf.family})",
        f"Inference: {res['elapsed_ms']:.1f} ms ({res['ms_per_space']:.2f} ms/space)",
        resize_note,
        f"Threshold: {res['threshold']:.2f}",
    ])

    tab_names = ["🖼️ Visual Detection", "📋 Space Details"]
    if len(results_list) > 1:
        tab_names.append("📚 Batch Summary")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        legend_html = (
            '<span class="chip" style="background:#27AE60">Free</span>'
            '<span class="chip" style="background:#E74C3C">Occupied</span>'
        )
        if truth is not None and n_matched > 0:
            legend_html += '<span class="chip" style="background:#3498DB">Prediction Error (vs XML)</span>'
        st.markdown(legend_html, unsafe_allow_html=True)

        col_orig, col_ann = st.columns(2)
        col_orig.markdown('<div class="panel-title">Original Image</div>', unsafe_allow_html=True)
        col_orig.image(cv2.cvtColor(res["image"], cv2.COLOR_BGR2RGB), width="stretch")

        col_ann.markdown('<div class="panel-title">Detected Occupancy</div>', unsafe_allow_html=True)
        col_ann.image(cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB), width="stretch")

        ok, buf = cv2.imencode(".jpg", out_img)
        if ok:
            out_name = f"annotated_{Path(current['name']).stem}.jpg"
            st.download_button(
                "⬇️ Download Annotated Image (JPG)",
                data=buf.tobytes(),
                file_name=out_name,
                mime="image/jpeg",
            )

    with tabs[1]:
        df = _build_space_table(spaces, res, truth)
        filter_opts = ["All", "Free", "Occupied"]
        if truth is not None and n_matched > 0:
            filter_opts.append("Mismatches")
        flt = st.radio("Filter Spaces", filter_opts, horizontal=True)
        if flt == "Free":
            view_df = df[df["Status"] == "Free"]
        elif flt == "Occupied":
            view_df = df[df["Status"] == "Occupied"]
        elif flt == "Mismatches" and "Match" in df.columns:
            view_df = df[df["Match"] == "Mismatch"]
        else:
            view_df = df

        st.dataframe(
            view_df,
            width="stretch",
            hide_index=True,
            column_config={
                "P(Occupied)": st.column_config.ProgressColumn(
                    "P(Occupied)",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
            },
        )

    if len(results_list) > 1:
        with tabs[2]:
            batch_rows = []
            for r in results_list:
                rr = r["res"]
                row = {
                    "Image": r["name"],
                    "Free": rr["n_free"],
                    "Occupied": rr["n_occupied"],
                    "Total": rr["n_total"],
                    "Occupancy (%)": round(100.0 * rr["occupancy_rate"], 1),
                    "Inference (ms)": round(rr["elapsed_ms"], 1),
                }
                if r["truth"] is not None and r["n_matched"] > 0:
                    vm = (r["truth"] == 0) | (r["truth"] == 1)
                    row["GT Accuracy (%)"] = round(100.0 * float((r["truth"][vm] == rr["occupied"][vm]).mean()), 1)
                batch_rows.append(row)
            st.dataframe(pd.DataFrame(batch_rows), width="stretch", hide_index=True)
