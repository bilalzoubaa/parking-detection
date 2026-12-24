"""Unit and integration tests for Feature 1 (Image upload & parking occupancy detection)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parking import pklot, viz  # noqa: E402
from parking.inference import SpaceClassifier, align_ground_truth, analyze_image, list_models  # noqa: E402


class TestFeature1ImageDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = pklot.load_spaces_config(ROOT / "configs" / "spaces_PUCPR.json")
        cls.spaces = cls.cfg["spaces"]
        cls.ref_size = (int(cls.cfg["image_width"]), int(cls.cfg["image_height"]))
        cls.demo_full_img = ROOT / "demo" / "2012-11-08_06_15_24.jpg"
        cls.demo_full_xml = ROOT / "demo" / "2012-11-08_06_15_24.xml"
        cls.demo_partial_xml = ROOT / "demo" / "2012-11-06_12_33_28.xml"
        cls.models = list_models(ROOT / "models")

    def test_models_exist(self):
        names = {m.stem for m in self.models}
        self.assertTrue({"hog_linsvm", "hog_rbfsvm", "lbp_hsv_rf", "fusion_hgb"}.issubset(names))

    def test_parse_xml_bytes_matches_parse_xml(self):
        from_path = pklot.parse_xml(self.demo_full_xml)
        from_bytes = pklot.parse_xml_bytes(self.demo_full_xml.read_bytes())
        self.assertEqual(len(from_path), len(from_bytes))
        self.assertEqual(len(from_bytes), 100)
        self.assertEqual(from_path[0]["id"], from_bytes[0]["id"])
        self.assertEqual(from_path[0]["occupied"], from_bytes[0]["occupied"])

    def test_align_ground_truth_partial_and_full(self):
        truth_full, matched_full = align_ground_truth(self.demo_full_xml.read_bytes(), self.spaces)
        self.assertEqual(matched_full, 100)
        self.assertTrue(np.all((truth_full == 0) | (truth_full == 1)))

        truth_part, matched_part = align_ground_truth(self.demo_partial_xml.read_bytes(), self.spaces)
        self.assertEqual(matched_part, 1)
        self.assertEqual(int((truth_part == -1).sum()), 99)

    def test_analyze_all_ml_models_and_resize(self):
        img = cv2.imread(str(self.demo_full_img))
        self.assertIsNotNone(img)
        resized_input = cv2.resize(img, (640, 360))
        truth, _ = align_ground_truth(self.demo_full_xml.read_bytes(), self.spaces)

        for model_path in self.models:
            clf = SpaceClassifier(model_path)
            res = analyze_image(img, self.spaces, clf, ref_size=self.ref_size)
            self.assertEqual(res["n_total"], 100)
            self.assertEqual(res["n_free"] + res["n_occupied"], 100)
            self.assertIsNone(res["resized_from"])
            self.assertGreater(res["elapsed_ms"], 0.0)
            acc = float((res["occupied"] == truth).mean())
            self.assertGreaterEqual(acc, 0.95, f"Unexpectedly low accuracy for {clf.name}: {acc}")

            # Verify automatic resize to reference coordinate frame
            res_r = analyze_image(resized_input, self.spaces, clf, ref_size=self.ref_size)
            self.assertEqual(res_r["resized_from"], (640, 360))
            self.assertEqual(res_r["image"].shape[:2], (self.ref_size[1], self.ref_size[0]))

    def test_draw_overlay_with_partial_truth_and_probs(self):
        img = cv2.imread(str(self.demo_full_img))
        occ = np.zeros(len(self.spaces), dtype=int)
        occ[0] = 1
        probs = np.linspace(0.0, 1.0, len(self.spaces))
        truth = np.full(len(self.spaces), -1, dtype=int)
        truth[0] = 0  # mismatch on space 0 only
        out = viz.draw_overlay(img, self.spaces, occ, show_ids=True, probs=probs, truth=truth, show_probs=True)
        self.assertEqual(out.shape, img.shape)

    def test_predict_cli_preserved(self):
        out_file = ROOT / "results" / "_test_feature1_predict.jpg"
        try:
            subprocess.run(
                [sys.executable, "scripts/predict.py", str(self.demo_full_img), "--camera", "PUCPR", "--out", str(out_file)],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(out_file.exists())
        finally:
            if out_file.exists():
                out_file.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
