"""Frame-by-frame parking occupancy video analysis using the PKLot pipeline."""
from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import viz
from .inference import SpaceClassifier, analyze_image

SUPPORTED_VIDEO_EXTS = (".mp4", ".avi", ".mov")


def probe_video(video_path: str | Path) -> dict:
    """Inspect a video file and verify that at least one frame can be decoded."""
    path = Path(video_path)
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError("Video file does not exist or is empty.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video file `{path.name}`. Unsupported or corrupted format.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(f"No readable frames found in `{path.name}`.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        duration_s = (frame_count / fps) if frame_count > 0 else 0.0
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": duration_s,
        }
    finally:
        cap.release()


def _letterbox_frame(frame_bgr: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize preserving aspect ratio with centered black padding to match ``target_size``."""
    tw, th = target_size
    sh, sw = frame_bgr.shape[:2]
    scale = min(tw / max(1, sw), th / max(1, sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


class _StreamingVideoWriter:
    """Progressive video writer: prefers browser-compatible H.264 MP4 via PyAV, with OpenCV fallback."""

    def __init__(self, out_path: Path, fps: float, size: tuple[int, int]):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.width, self.height = int(size[0]), int(size[1])
        self.codec = ""
        self.browser_playable = False
        self.fallback_reason: str | None = None
        self._backend = None
        self._container = None
        self._stream = None
        self._cv_writer = None
        self._open_writer()

    def _open_writer(self) -> None:
        # Try PyAV libx264 (browser-native H.264 MP4) when dimensions are even
        if self.width % 2 == 0 and self.height % 2 == 0:
            try:
                import av

                container = av.open(str(self.out_path), mode="w", options={"movflags": "+faststart"})
                fps_frac = Fraction(self.fps).limit_denominator(1000)
                stream = container.add_stream("libx264", rate=fps_frac)
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.options = {"preset": "veryfast", "crf": "23"}
                self._container = container
                self._stream = stream
                self._backend = "pyav"
                self.codec = "libx264 (H.264 MP4)"
                self.browser_playable = True
                return
            except Exception as exc:
                self.fallback_reason = f"PyAV H.264 unavailable ({exc}); fell back to OpenCV writer."
                self._cleanup_pyav()
        else:
            self.fallback_reason = (
                f"Reference dimensions {self.width}x{self.height} are not divisible by 2 for yuv420p H.264; "
                "fell back to OpenCV writer."
            )

        # Fallback 1: OpenCV mp4v
        writer = cv2.VideoWriter(
            str(self.out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            (self.width, self.height),
        )
        if writer.isOpened():
            self._cv_writer = writer
            self._backend = "opencv"
            self.codec = "mp4v (MPEG-4)"
            self.browser_playable = False
            return
        writer.release()

        # Fallback 2: OpenCV MJPG AVI
        avi_path = self.out_path.with_suffix(".avi")
        writer = cv2.VideoWriter(
            str(avi_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            self.fps,
            (self.width, self.height),
        )
        if writer.isOpened():
            self.out_path = avi_path
            self._cv_writer = writer
            self._backend = "opencv"
            self.codec = "MJPG (AVI)"
            self.browser_playable = False
            if self.fallback_reason:
                self.fallback_reason += " Switched container to AVI (MJPG)."
            return
        writer.release()
        raise RuntimeError("Could not initialize any video encoder (PyAV libx264, OpenCV mp4v, or MJPG).")

    def _cleanup_pyav(self) -> None:
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if self._backend == "pyav":
            import av

            vf = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
            for pkt in self._stream.encode(vf):
                self._container.mux(pkt)
        elif self._backend == "opencv":
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self._backend == "pyav" and self._container is not None:
            try:
                for pkt in self._stream.encode():
                    self._container.mux(pkt)
            finally:
                self._cleanup_pyav()
        elif self._backend == "opencv" and self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def verify_output_video(video_path: str | Path) -> dict:
    """Confirm the generated output video exists, is non-empty, and can be decoded."""
    path = Path(video_path)
    if not path.exists() or path.stat().st_size == 0:
        return {"valid": False, "readable_frames": 0, "size_bytes": 0}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return {"valid": False, "readable_frames": 0, "size_bytes": int(path.stat().st_size)}
    readable = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            readable += 1
    finally:
        cap.release()
    return {
        "valid": readable > 0,
        "readable_frames": readable,
        "size_bytes": int(path.stat().st_size),
    }


def analyze_video(
    video_path: str | Path,
    out_path: str | Path,
    spaces: list[dict],
    clf: SpaceClassifier,
    ref_size: tuple[int, int],
    threshold: float | None = None,
    frame_stride: int = 10,
    max_frames: int = 120,
    show_ids: bool = False,
    show_probs: bool = False,
    alpha: float = 0.30,
    preserve_aspect_ratio: bool = False,
    progress_callback: Callable[[int, int, dict], None] | None = None,
) -> dict:
    """Process a video frame-by-frame with progressive writing and PKLot space classification."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1.")
    if max_frames < 1:
        raise ValueError("max_frames must be >= 1.")
    if not spaces:
        raise ValueError("Parking configuration contains zero spaces.")

    meta = probe_video(video_path)
    ref_w, ref_h = int(ref_size[0]), int(ref_size[1])
    src_ar = meta["width"] / max(1, meta["height"])
    ref_ar = ref_w / max(1, ref_h)
    aspect_ratio_mismatch = abs(src_ar - ref_ar) > 0.03

    est_total_sampled = (
        min(max_frames, max(1, (meta["frame_count"] + frame_stride - 1) // frame_stride))
        if meta["frame_count"] > 0
        else max_frames
    )
    out_fps = max(1.0, min(30.0, meta["fps"] / frame_stride))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open `{Path(video_path).name}` for processing.")

    writer = _StreamingVideoWriter(Path(out_path), fps=out_fps, size=(ref_w, ref_h))
    records: list[dict] = []
    space_ids = [s["id"] for s in spaces]
    frame_idx = 0
    processed = 0
    t_start = time.perf_counter()

    try:
        while processed < max_frames:
            if frame_idx % frame_stride != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            prepared = (
                _letterbox_frame(frame, (ref_w, ref_h))
                if (preserve_aspect_ratio and aspect_ratio_mismatch)
                else frame
            )
            res = analyze_image(prepared, spaces, clf, ref_size=(ref_w, ref_h), threshold=threshold)
            timestamp_s = frame_idx / meta["fps"]
            occ_pct = 100.0 * res["occupancy_rate"]

            annotated = viz.draw_overlay(
                res["image"],
                spaces,
                res["occupied"],
                show_ids=show_ids,
                probs=res["prob_occupied"],
                alpha=alpha,
                show_probs=show_probs,
                banner_extra=f"F{frame_idx} | {timestamp_s:.1f}s",
            )
            writer.write(annotated)

            row = {
                "processed_idx": processed,
                "frame_idx": frame_idx,
                "timestamp_s": round(timestamp_s, 3),
                "free_spaces": res["n_free"],
                "occupied_spaces": res["n_occupied"],
                "total_spaces": res["n_total"],
                "occupancy_pct": round(occ_pct, 2),
                "inference_ms": round(res["elapsed_ms"], 2),
            }
            records.append(row)
            processed += 1
            frame_idx += 1

            if progress_callback is not None:
                progress_callback(processed, est_total_sampled, row)
    finally:
        cap.release()
        writer.close()

    if processed == 0:
        raise ValueError("Video contained 0 processable frames.")

    total_elapsed_s = max(1e-6, time.perf_counter() - t_start)
    df = pd.DataFrame(records)
    verification = verify_output_video(writer.out_path)

    return {
        "output_path": writer.out_path,
        "codec": writer.codec,
        "browser_playable": writer.browser_playable and verification["valid"],
        "fallback_reason": writer.fallback_reason,
        "verification": verification,
        "video_meta": meta,
        "ref_size": (ref_w, ref_h),
        "aspect_ratio_mismatch": aspect_ratio_mismatch,
        "preserve_aspect_ratio": preserve_aspect_ratio,
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "processed_frames": processed,
        "total_elapsed_s": total_elapsed_s,
        "processing_fps": processed / total_elapsed_s,
        "avg_inference_ms": float(df["inference_ms"].mean()),
        "total_spaces": len(spaces),
        "space_ids": space_ids,
        "latest_free": int(df["free_spaces"].iloc[-1]),
        "latest_occupied": int(df["occupied_spaces"].iloc[-1]),
        "avg_occupancy_pct": float(df["occupancy_pct"].mean()),
        "timeline_df": df,
    }
