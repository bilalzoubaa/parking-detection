"""Feature 2: Video Upload, Frame-by-Frame Analysis & Occupancy Timeline view."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.ui_theme import render_kpi, render_meta_pills
from parking.inference import SpaceClassifier
from parking.video import analyze_video, probe_video

_TEMP_DIR = Path(tempfile.gettempdir()) / "smart_parking_video"


def _save_temp_upload(name: str, data: bytes) -> Path:
    _TEMP_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(data[:65536] + str(len(data)).encode("utf-8")).hexdigest()[:12]
    ext = Path(name).suffix.lower() or ".mp4"
    path = _TEMP_DIR / f"upload_{digest}{ext}"
    if not path.exists() or path.stat().st_size != len(data):
        path.write_bytes(data)
    return path


def _cleanup_previous_output(prev_path: str | Path | None) -> None:
    if not prev_path:
        return
    try:
        p = Path(prev_path)
        if p.exists() and _TEMP_DIR in p.parents:
            p.unlink()
    except OSError:
        pass


def render_video_analysis(
    camera: str,
    cfg: dict,
    clf: SpaceClassifier,
    threshold: float,
    show_ids: bool,
    show_probs: bool,
    overlay_alpha: float,
) -> None:
    """Render the video upload, progressive processing, preview, timeline, and export view."""
    spaces = cfg["spaces"]
    ref_size = (int(cfg["image_width"]), int(cfg["image_height"]))

    st.caption(
        f"Active layout: **{camera}** ({len(spaces)} spaces, {ref_size[0]}×{ref_size[1]} px) · "
        f"Model: **{clf.display_name}** · Threshold: **{threshold:.2f}**"
    )

    video_up = st.file_uploader(
        "Upload a parking lot video (MP4 / AVI / MOV)",
        type=["mp4", "avi", "mov"],
        help="Frames are sampled at the configured stride and aligned to the parking camera reference size.",
    )

    c1, c2, c3 = st.columns([1, 1, 1.3])
    frame_stride = c1.number_input(
        "Frame stride (1 every N frames)",
        min_value=1,
        max_value=120,
        value=10,
        step=1,
        help="Higher stride skips intermediate frames for faster CPU processing.",
    )
    max_frames = c2.number_input(
        "Max processed frames",
        min_value=1,
        max_value=1000,
        value=60,
        step=10,
        help="Caps total analyzed frames to keep memory and runtime bounded.",
    )
    preserve_ar = c3.checkbox(
        "Letterbox if aspect ratio differs",
        value=False,
        help=(
            "Unchecked (default): resizes frames directly to the reference coordinates (recommended for fixed cameras). "
            "Checked: preserves source aspect ratio with padding."
        ),
    )

    if video_up is None:
        st.info("Upload an MP4, AVI, or MOV video above, then click **Start Video Analysis**.")
    else:
        raw_bytes = video_up.getvalue()
        try:
            input_path = _save_temp_upload(video_up.name, raw_bytes)
            meta = probe_video(input_path)
            render_meta_pills([
                f"File: {video_up.name}",
                f"Source: {meta['width']}×{meta['height']} px",
                f"Source FPS: {meta['fps']:.1f}",
                f"Total frames: {meta['frame_count']}" if meta["frame_count"] > 0 else "Frames: unknown",
                f"Duration: {meta['duration_s']:.1f} s" if meta["duration_s"] > 0 else "",
            ])
            src_ar = meta["width"] / max(1, meta["height"])
            ref_ar = ref_size[0] / max(1, ref_size[1])
            if abs(src_ar - ref_ar) > 0.03:
                st.warning(
                    f"Video aspect ratio ({meta['width']}×{meta['height']}) differs from reference layout "
                    f"({ref_size[0]}×{ref_size[1]}). Ensure the camera viewpoint matches `{camera}`."
                )

            if st.button("▶️ Start Video Analysis", type="primary"):
                prev = st.session_state.get("last_video_result")
                if prev:
                    _cleanup_previous_output(prev.get("output_path"))

                _TEMP_DIR.mkdir(parents=True, exist_ok=True)
                out_path = _TEMP_DIR / f"annotated_{input_path.stem}_{clf.name}.mp4"
                progress_bar = st.progress(0.0, text="Starting video analysis...")
                status_box = st.empty()

                def on_progress(done: int, total: int, row: dict) -> None:
                    frac = min(1.0, done / max(1, total))
                    progress_bar.progress(
                        frac,
                        text=f"Processed {done}/{total} sampled frames · Frame {row['frame_idx']} ({row['timestamp_s']:.1f}s)",
                    )
                    status_box.caption(
                        f"Latest frame: **{row['free_spaces']}** free / **{row['occupied_spaces']}** occupied "
                        f"({row['occupancy_pct']:.1f}%) · {row['inference_ms']:.1f} ms"
                    )

                try:
                    result = analyze_video(
                        video_path=input_path,
                        out_path=out_path,
                        spaces=spaces,
                        clf=clf,
                        ref_size=ref_size,
                        threshold=threshold,
                        frame_stride=int(frame_stride),
                        max_frames=int(max_frames),
                        show_ids=show_ids,
                        show_probs=show_probs,
                        alpha=overlay_alpha,
                        preserve_aspect_ratio=preserve_ar,
                        progress_callback=on_progress,
                    )
                    result["source_name"] = video_up.name
                    result["camera"] = camera
                    result["model"] = clf.name
                    result["model_label"] = clf.display_name
                    st.session_state["last_video_result"] = result
                    progress_bar.progress(1.0, text="Video analysis complete.")
                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Video analysis failed: {exc}")
        except Exception as exc:
            st.error(f"Invalid or unreadable video `{video_up.name}`: {exc}")

    # Render saved video analysis results (persists across widget reruns & downloads)
    result = st.session_state.get("last_video_result")
    if not result:
        return

    out_file = Path(result["output_path"])
    if not out_file.exists():
        return

    st.divider()
    st.subheader(f"Results: {result['source_name']}")

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(render_kpi("Total Spaces", result["total_spaces"], "#2980B9", f"Camera: {result['camera']}"), unsafe_allow_html=True)
    k2.markdown(render_kpi("Latest Free", result["latest_free"], "#27AE60", "Last analyzed frame"), unsafe_allow_html=True)
    k3.markdown(render_kpi("Latest Occupied", result["latest_occupied"], "#E74C3C", "Last analyzed frame"), unsafe_allow_html=True)
    k4.markdown(
        render_kpi("Avg Occupancy", f"{result['avg_occupancy_pct']:.1f}%", "#8E44AD", f"{result['processed_frames']} frames analyzed"),
        unsafe_allow_html=True,
    )

    render_meta_pills([
        f"Model: {result['model_label']}",
        f"Processed: {result['processed_frames']} frames (stride {result['frame_stride']})",
        f"Runtime: {result['total_elapsed_s']:.2f} s ({result['processing_fps']:.2f} FPS)",
        f"Avg inference: {result['avg_inference_ms']:.1f} ms/frame",
        f"Codec: {result['codec']}",
    ])

    if result.get("fallback_reason"):
        st.info(f"Codec fallback notice: {result['fallback_reason']}")

    col_vid, col_chart = st.columns([1.15, 1.0])
    with col_vid:
        st.markdown('<div class="panel-title">Annotated Output Video</div>', unsafe_allow_html=True)
        video_bytes = out_file.read_bytes()
        if result["browser_playable"]:
            st.video(video_bytes)
        else:
            st.warning(
                f"Output encoded with `{result['codec']}`, which may not play inline in all browsers. "
                "Use the download button below to open it locally."
            )

        d1, d2 = st.columns(2)
        mime_type = "video/mp4" if out_file.suffix.lower() == ".mp4" else "video/x-msvideo"
        d1.download_button(
            "⬇️ Download Annotated Video",
            data=video_bytes,
            file_name=f"annotated_{Path(result['source_name']).stem}{out_file.suffix}",
            mime=mime_type,
        )
        df: pd.DataFrame = result["timeline_df"]
        d2.download_button(
            "⬇️ Download Per-Frame CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"timeline_{Path(result['source_name']).stem}.csv",
            mime="text/csv",
        )

    with col_chart:
        st.markdown('<div class="panel-title">Occupancy Timeline (%)</div>', unsafe_allow_html=True)
        df = result["timeline_df"]
        chart = (
            alt.Chart(df)
            .mark_line(point=True, color="#1f5a86", strokeWidth=2.5)
            .encode(
                x=alt.X("timestamp_s:Q", title="Video Time (s)"),
                y=alt.Y("occupancy_pct:Q", title="Occupancy (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    alt.Tooltip("frame_idx:Q", title="Frame"),
                    alt.Tooltip("timestamp_s:Q", title="Time (s)", format=".2f"),
                    alt.Tooltip("free_spaces:Q", title="Free"),
                    alt.Tooltip("occupied_spaces:Q", title="Occupied"),
                    alt.Tooltip("occupancy_pct:Q", title="Occupancy %", format=".1f"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")

    with st.expander("Per-Frame Telemetry Table", expanded=False):
        st.dataframe(result["timeline_df"], width="stretch", hide_index=True)
