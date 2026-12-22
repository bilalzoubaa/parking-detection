"""Test de bout en bout sur un mini-jeu SYNTHÉTIQUE au format PKLot (ML uniquement, sans PyTorch).
    pytest -q tests
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cwd, *args):
    subprocess.run([sys.executable, *map(str, args)], cwd=cwd, check=True)


def test_pipeline(tmp_path):
    run(tmp_path, ROOT / "scripts/make_synthetic_pklot.py", "--out", tmp_path / "PKLot")
    run(tmp_path, ROOT / "scripts/01_prepare_data.py", "--root", tmp_path / "PKLot", "--camera", "SYNTH", "--step", 1)
    run(tmp_path, ROOT / "scripts/02_train_ml.py", "--models", "hog_linsvm", "lbp_hsv_rf")
    run(tmp_path, ROOT / "scripts/04_evaluate.py")
    summary = json.loads((tmp_path / "results/summary.json").read_text())
    assert summary["best"] in {"hog_linsvm", "lbp_hsv_rf"}
    assert (tmp_path / "results/tables/count_metrics.tex").exists()
    demo = sorted((tmp_path / "demo").glob("*.jpg"))[0]
    run(tmp_path, ROOT / "scripts/predict.py", demo, "--camera", "SYNTH", "--out", tmp_path / "out.jpg")
    assert (tmp_path / "out.jpg").exists()
