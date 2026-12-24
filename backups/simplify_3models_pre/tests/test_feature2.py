"""Comprehensive tests for Feature 2 (Video Analysis pipeline & edge cases)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parking import pklot  # noqa: E402
from parking.inference import SpaceClassifier  # noqa: E402
from parking.video import analyze_video, probe_video  # noqa: E402


def _write_test_video(path: Path, frames: list[np.ndarray], fps: float = 10.0, fourcc: str = "mp4v") -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    assert writer.isOpened(), f"Failed to open writer for {path}"
    try:
        for fr in frames:
            writer.write(fr)
    finally:
        writer.release()


class TestFeature2VideoAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = pklot.load_spaces_config(ROOT / "configs" / "spaces_PUCPR.json")
        cls.spaces = cls.cfg["spaces"]
        cls.ref_size = (int(cls.cfg["image_width"]), int(cls.cfg["image_height"]))
        # Use hog_linsvm for fast CPU test execution (~0.3s per frame)
        cls.clf = SpaceClassifier(ROOT / "models" / "hog_linsvm.joblib")
        cls.demo_imgs = [
            cv2.imread(str(p))
            for p in sorted((ROOT / "demo").glob("*.jpg"))[:4]
        ]
        assert all(im is not None for im in cls.demo_imgs)

    def test_valid_mp4_from_demo_frames(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_vid = td_path / "valid_parking.mp4"
            out_vid = td_path / "out_valid.mp4"
            # 12 frames cycling through 4 distinct PKLot states (occupancy varies over time)
            frames = [self.demo_imgs[i // 3] for i in range(12)]
            _write_test_video(in_vid, frames, fps=12.0)

            res = analyze_video(
                video_path=in_vid,
                out_path=out_vid,
                spaces=self.spaces,
                clf=self.clf,
                ref_size=self.ref_size,
                frame_stride=3,
                max_frames=10,
                show_ids=True,
            )
            self.assertEqual(res["processed_frames"], 4)
            self.assertTrue(res["verification"]["valid"])
            self.assertEqual(res["verification"]["readable_frames"], 4)
            self.assertTrue(res["browser_playable"])
            self.assertIn("libx264", res["codec"])
            self.assertEqual(res["space_ids"], [s["id"] for s in self.spaces])

            df = res["timeline_df"]
            self.assertEqual(list(df["frame_idx"]), [0, 3, 6, 9])
            self.assertEqual(list(df["timestamp_s"]), [0.0, 0.25, 0.5, 0.75])
            self.assertTrue((df["free_spaces"] + df["occupied_spaces"] == df["total_spaces"]).all())
            self.assertTrue((df["total_spaces"] == 100).all())
            # Distinct demo images produce distinct occupancy counts
            self.assertGreater(df["occupied_spaces"].nunique(), 1)

            # CSV roundtrip check
            csv_path = td_path / "timeline.csv"
            df.to_csv(csv_path, index=False)
            loaded = pd.read_csv(csv_path)
            self.assertEqual(len(loaded), 4)
            self.assertIn("timestamp_s", loaded.columns)
            self.assertIn("occupancy_pct", loaded.columns)

    def test_avi_format_support(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_avi = td_path / "sample.avi"
            out_vid = td_path / "out_avi.mp4"
            _write_test_video(in_avi, self.demo_imgs[:3], fps=5.0, fourcc="MJPG")

            res = analyze_video(
                video_path=in_avi,
                out_path=out_vid,
                spaces=self.spaces,
                clf=self.clf,
                ref_size=self.ref_size,
                frame_stride=1,
                max_frames=3,
            )
            self.assertEqual(res["processed_frames"], 3)
            self.assertTrue(res["verification"]["valid"])

    def test_invalid_or_corrupted_videos(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            empty_vid = td_path / "empty.mp4"
            empty_vid.write_bytes(b"")
            with self.assertRaises(ValueError):
                probe_video(empty_vid)

            corrupt_vid = td_path / "corrupt.mp4"
            corrupt_vid.write_bytes(b"not a real video file contents 12345")
            with self.assertRaises(ValueError):
                analyze_video(
                    corrupt_vid, td_path / "out.mp4", self.spaces, self.clf, self.ref_size
                )

            with self.assertRaises(ValueError):
                probe_video(td_path / "does_not_exist.mp4")

    def test_different_resolutions_and_aspect_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # 640x360 (same 16:9 ratio, smaller resolution)
            small_frames = [cv2.resize(im, (640, 360)) for im in self.demo_imgs[:2]]
            small_vid = td_path / "small_640x360.mp4"
            _write_test_video(small_vid, small_frames, fps=10.0)

            res_small = analyze_video(
                small_vid, td_path / "out_small.mp4", self.spaces, self.clf, self.ref_size,
                frame_stride=1, max_frames=5,
            )
            self.assertFalse(res_small["aspect_ratio_mismatch"])
            cap = cv2.VideoCapture(str(res_small["output_path"]))
            ok, fr = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual((fr.shape[1], fr.shape[0]), self.ref_size)

            # 800x600 (4:3 aspect ratio, different from 16:9 reference) with letterbox option
            ar_frames = [cv2.resize(im, (800, 600)) for im in self.demo_imgs[:2]]
            ar_vid = td_path / "box_800x600.mp4"
            _write_test_video(ar_vid, ar_frames, fps=10.0)

            res_ar = analyze_video(
                ar_vid, td_path / "out_ar.mp4", self.spaces, self.clf, self.ref_size,
                frame_stride=1, max_frames=5, preserve_aspect_ratio=True,
            )
            self.assertTrue(res_ar["aspect_ratio_mismatch"])
            cap = cv2.VideoCapture(str(res_ar["output_path"]))
            ok, fr = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual((fr.shape[1], fr.shape[0]), self.ref_size)

    def test_short_video_and_large_frame_count_capping(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Short 2-frame video with stride=5 -> only frame 0 sampled
            short_vid = td_path / "short.mp4"
            _write_test_video(short_vid, self.demo_imgs[:2], fps=10.0)
            res_short = analyze_video(
                short_vid, td_path / "out_short.mp4", self.spaces, self.clf, self.ref_size,
                frame_stride=5, max_frames=50,
            )
            self.assertEqual(res_short["processed_frames"], 1)
            self.assertTrue(res_short["verification"]["valid"])

            # Large 300-frame video (640x360 so creation & streaming stay fast)
            base_small = cv2.resize(self.demo_imgs[0], (640, 360))
            large_vid = td_path / "large_300f.mp4"
            writer = cv2.VideoWriter(str(large_vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
            for _ in range(300):
                writer.write(base_small)
            writer.release()

            res_large = analyze_video(
                large_vid, td_path / "out_large.mp4", self.spaces, self.clf, self.ref_size,
                frame_stride=25, max_frames=6,
            )
            self.assertEqual(res_large["video_meta"]["frame_count"], 300)
            self.assertEqual(res_large["processed_frames"], 6)
            self.assertEqual(list(res_large["timeline_df"]["frame_idx"]), [0, 25, 50, 75, 100, 125])
            self.assertTrue(res_large["verification"]["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
