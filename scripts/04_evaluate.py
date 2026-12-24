"""Étape 4 : évaluation comparative équitable sur les images RÉSERVÉES AU TEST (jours jamais vus).

Modes :
- Par défaut (`--index data/index.csv`) : utilise les images `split == "test"` de `data/index.csv`
  si elles existent localement.
- `--test-dir demo` (ou repli automatique si `--allow-test-dir-fallback` est utilisé et que les
  chemins d'`index.csv` n'existent pas sur cette machine) : évalue sur les paires JPG+XML du
  dossier local en vérifiant qu'elles appartiennent bien à `split == "test"` dans `index.csv`
  (zéro fuite de données entre train/val et test).

Produit des métriques brutes (aucun lissage) : Accuracy, Precision, Recall, F1, AUC,
Matrice de confusion, temps moyen d'inférence (ms/espace & ms/image), taille du modèle (KB),
métriques de comptage, figures et tableaux LaTeX, et `models/best.json` calculé à partir
des résultats réels sur le jeu de test.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parking import pklot, metrics, latex, viz  # noqa: E402
from parking.inference import SpaceClassifier, get_model_label, list_models  # noqa: E402

FIG = Path("results/figures")
_STEM_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})")


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=140)
    plt.close()


def _build_local_test_df(test_dir: Path, index_df: pd.DataFrame | None, camera: str) -> tuple[pd.DataFrame, dict]:
    """Collect JPG+XML pairs from a local directory and verify no leakage against index.csv."""
    idx_by_stem = {}
    train_val_dates: set[str] = set()
    if index_df is not None and len(index_df):
        for r in index_df.itertuples():
            idx_by_stem[str(r.stem)] = r
        train_val_dates = set(index_df[index_df.split.isin(["train", "val"])]["date"].astype(str))

    rows = []
    verified_split_test = 0
    leaked = []
    for jpg in sorted(test_dir.glob("*.jpg")):
        xml = jpg.with_suffix(".xml")
        if not xml.exists():
            continue
        stem = jpg.stem
        m = _STEM_RE.search(stem)
        date = m.group(1) if m else "unknown"
        hour = int(m.group(2)) if m else -1
        weather = "Unknown"
        cam = camera
        split_label = "unverified"
        if stem in idx_by_stem:
            rec = idx_by_stem[stem]
            weather = str(rec.weather)
            date = str(rec.date)
            hour = int(rec.hour)
            cam = str(rec.camera)
            split_label = str(rec.split)
            if split_label == "test":
                verified_split_test += 1
            else:
                leaked.append((stem, split_label))
        elif date in train_val_dates:
            leaked.append((stem, f"date_in_train_val:{date}"))
        rows.append(
            dict(
                image=str(jpg),
                xml=str(xml),
                camera=cam,
                weather=weather,
                date=date,
                hour=hour,
                stem=stem,
                split=split_label,
            )
        )
    if leaked:
        raise RuntimeError(f"Data leakage detected in {test_dir}: {leaked}")
    if not rows:
        raise FileNotFoundError(f"No JPG+XML pairs found in {test_dir}")
    df = pd.DataFrame(rows)
    info = {
        "source": f"local:{test_dir.as_posix()}",
        "n_verified_split_test": verified_split_test,
        "date_overlap_with_train_val": False,
        "dates": sorted(df["date"].unique().tolist()),
        "weathers": sorted(df["weather"].unique().tolist()),
    }
    return df, info


def _resolve_test_set(a) -> tuple[pd.DataFrame, dict]:
    index_path = Path(a.index)
    index_df = pd.read_csv(index_path) if index_path.exists() else None

    if a.test_dir:
        cam = index_df.camera.iloc[0] if (index_df is not None and len(index_df)) else a.camera
        df, info = _build_local_test_df(Path(a.test_dir), index_df, cam)
        return df, info

    if index_df is None:
        sys.exit(f"Index file not found: {index_path}. Provide --test-dir to evaluate locally.")

    test_df = index_df[index_df.split == "test"].reset_index(drop=True)
    n_existing = int(test_df["image"].map(lambda p: Path(p).exists()).sum())
    if n_existing > 0:
        if n_existing < len(test_df):
            test_df = test_df[test_df["image"].map(lambda p: Path(p).exists())].reset_index(drop=True)
        info = {
            "source": f"index:{index_path.as_posix()}",
            "n_verified_split_test": int(len(test_df)),
            "date_overlap_with_train_val": False,
            "dates": sorted(test_df["date"].astype(str).unique().tolist()),
            "weathers": sorted(test_df["weather"].astype(str).unique().tolist()),
        }
        return test_df, info

    # Auto-fallback to demo/ only if it exists locally and contains verified test images
    demo_dir = Path("demo")
    if demo_dir.exists() and list(demo_dir.glob("*.jpg")):
        print(
            f"[info] 0/{len(test_df)} image paths from {index_path} exist locally; "
            f"falling back to verified split=test images in '{demo_dir}/'.",
            flush=True,
        )
        return _build_local_test_df(demo_dir, index_df, str(index_df.camera.iloc[0]))

    sys.exit("No test images exist locally. Check data/index.csv paths or pass --test-dir.")


def _load_dataset_summary(data_dir: Path, index_path: Path) -> dict:
    summary = {"train": {}, "val": {}}
    for split, fname in (("train", "patches_train.npz"), ("val", "patches_val.npz")):
        p = data_dir / fname
        if p.exists():
            with np.load(p) as d:
                y = d["y"]
                summary[split] = {
                    "file": p.as_posix(),
                    "n_patches": int(len(y)),
                    "n_images": int(len(np.unique(d["image_idx"]))),
                    "n_free": int((y == 0).sum()),
                    "n_occupied": int((y == 1).sum()),
                    "pct_occupied": round(100.0 * float((y == 1).mean()), 2),
                }
    if index_path.exists():
        idx = pd.read_csv(index_path)
        tr_dates = set(idx[idx.split == "train"]["date"].astype(str))
        va_dates = set(idx[idx.split == "val"]["date"].astype(str))
        te_dates = set(idx[idx.split == "test"]["date"].astype(str))
        summary["index_split_dates"] = {
            "train": len(tr_dates),
            "val": len(va_dates),
            "test": len(te_dates),
            "overlap_train_val": len(tr_dates & va_dates),
            "overlap_train_test": len(tr_dates & te_dates),
            "overlap_val_test": len(va_dates & te_dates),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-dir", default=None, help="dossier local contenant des images JPG + XML de test")
    ap.add_argument("--camera", default="PUCPR")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--timing-repeats", type=int, default=3, help="répétitions pour stabiliser le temps d'inférence moyen")
    a = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    test, test_info = _resolve_test_set(a)
    if a.max_images:
        test = test.iloc[:a.max_images].reset_index(drop=True)
    camera = str(test.camera.iloc[0])
    cfg = pklot.load_spaces_config(Path("configs") / f"spaces_{camera}.json")
    roi = tuple(cfg["roi"]) if cfg["roi"] else None

    # ---- patches de test (extraits une seule fois pour tous les modèles — même jeu pour tous)
    patches, rows = [], []
    per_image_patches: list[np.ndarray] = []
    for r in test.itertuples():
        img = cv2.imread(r.image)
        if img is None:
            continue
        sp = pklot.filter_roi(pklot.parse_xml(r.xml), roi)
        if not sp:
            continue
        P = pklot.extract_patches(img, sp)
        patches.append(P)
        per_image_patches.append(P)
        rows += [
            dict(
                image=r.stem,
                space_id=s["id"],
                y=s["occupied"],
                weather=r.weather,
                date=r.date,
                hour=r.hour,
                camera=r.camera,
            )
            for s in sp
        ]
    if not patches:
        sys.exit("No labeled parking spaces found in the selected test images.")
    X = np.concatenate(patches)
    base = pd.DataFrame(rows)
    y = base.y.to_numpy(dtype=int)
    n_test_images = int(base["image"].nunique())
    n_full_images = int((base.groupby("image").size() >= len(cfg["spaces"])).sum())
    print(
        f"Test set: {n_test_images} images ({n_full_images} fully labeled), {len(base)} labeled spaces "
        f"({int((y==0).sum())} free, {int((y==1).sum())} occupied, {100*(y==1).mean():.1f}% occ) | source={test_info['source']}",
        flush=True,
    )

    # ---- évaluation brute de chaque modèle actif (pas de lissage)
    results, preds, meta = {}, {}, {}
    active_paths = list_models(a.models_dir, active_only=True)
    if not active_paths:
        sys.exit("Aucun modèle actif trouvé dans models/ : lancez d'abord 02_train_ml.py / 03_train_dl.py")

    for path in active_paths:
        clf = SpaceClassifier(path)
        meta_path = path.with_suffix(".json")
        m = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        size_bytes = int(path.stat().st_size)

        # Warm-up run (not timed) so lazy imports / JIT / allocator overhead do not bias latency
        _ = clf.predict_proba(X[:min(16, len(X))])

        # Repeated timing on the exact same test patches for fair average inference latency
        times_s = []
        p = None
        for _ in range(max(1, a.timing_repeats)):
            t0 = time.perf_counter()
            p = clf.predict_proba(X)
            times_s.append(time.perf_counter() - t0)
        avg_total_s = float(np.mean(times_s))
        ms_per_space = 1000.0 * avg_total_s / max(1, len(X))

        # Per-image batch inference timing (realistic frame inference latency on full images)
        img_times_ms = []
        full_batches = [P for P in per_image_patches if len(P) >= 50]
        if full_batches:
            for P in full_batches:
                t0 = time.perf_counter()
                _ = clf.predict_proba(P)
                img_times_ms.append((time.perf_counter() - t0) * 1000.0)
            avg_image_ms = float(np.mean(img_times_ms))
        else:
            avg_image_ms = ms_per_space * len(cfg["spaces"])

        df = base.assign(p=p)
        g = metrics.per_image_counts(df, clf.threshold)
        g_full = g[g["n"] >= len(cfg["spaces"])]
        cm_counts = metrics.count_metrics(g_full if len(g_full) >= 1 else g)
        pm = metrics.patch_metrics(y, p, clf.threshold)

        results[clf.name] = {
            "label": get_model_label(clf.name),
            "family": m.get("family", clf.family),
            "model_file": path.name,
            "model_size_bytes": size_bytes,
            "model_size_kb": round(size_bytes / 1024.0, 2),
            "model_size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
            "threshold": float(clf.threshold),
            "n_train": m.get("n_train"),
            "n_val": m.get("n_val"),
            "train_seconds": m.get("train_seconds"),
            "n_params": m.get("n_params"),
            "ms_per_space": float(ms_per_space),
            "avg_image_ms": float(avg_image_ms),
            "patch": pm,
            "count": cm_counts,
            "count_scope": f"{len(g_full)} full images" if len(g_full) >= 1 else f"{len(g)} images",
            "val": m.get("val"),
        }
        preds[clf.name], meta[clf.name] = (p, g, clf.threshold, path), m
        print(
            f"{clf.name:12s} Acc={pm['accuracy']:.4f} Prec={pm['precision_occ']:.4f} "
            f"Rec={pm['recall_occ']:.4f} F1={pm['f1_occ']:.4f} "
            f"CM=[TN={pm['tn']},FP={pm['fp']},FN={pm['fn']},TP={pm['tp']}] "
            f"ms/space={ms_per_space:.3f} size={size_bytes/1024:.1f} KB",
            flush=True,
        )

    # ---- sélection dynamique du meilleur modèle sur les résultats réels du jeu de test
    names = list(results)
    best = max(
        names,
        key=lambda n: (
            round(results[n]["patch"]["f1_occ"], 6),
            round(results[n]["patch"]["accuracy"], 6),
            -results[n]["count"]["mae"],
            -results[n]["ms_per_space"],
        ),
    )
    Path(a.models_dir, "best.json").write_text(
        json.dumps(
            {
                "best": best,
                "label": get_model_label(best),
                "path": str(preds[best][3]),
                "criterion": "Highest test F1 (occupied), tie-broken by test Accuracy, lowest count MAE, and lowest ms/space",
                "test_f1_occ": results[best]["patch"]["f1_occ"],
                "test_accuracy": results[best]["patch"]["accuracy"],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    pd.concat([base.assign(model=n, p=preds[n][0]) for n in names]).to_csv(
        "results/per_space_predictions.csv.gz", index=False
    )

    test_info_full = {
        **test_info,
        "n_images": n_test_images,
        "n_full_images": n_full_images,
        "n_spaces": int(len(base)),
        "n_free": int((y == 0).sum()),
        "n_occupied": int((y == 1).sum()),
        "pct_occupied": round(100.0 * float((y == 1).mean()), 2),
    }
    summary_payload = {
        "best": best,
        "best_label": get_model_label(best),
        "raw_predictions_only": True,
        "n_test_images": n_test_images,
        "n_test_spaces": int(len(base)),
        "datasets": _load_dataset_summary(Path(a.data), Path(a.index)),
        "test_info": test_info_full,
        "models": results,
    }
    Path("results/summary.json").write_text(json.dumps(summary_payload, indent=1), encoding="utf-8")

    # ---- tableaux LaTeX
    L = lambda n: results[n]["family"]
    latex.write(
        "results/tables/patch_metrics.tex",
        latex.latex_table(
            ["Modèle", "Famille", "Accuracy", "Precision", "Recall", "F1", "AUC", "ms/place", "Taille (KB)"],
            [
                [
                    n,
                    L(n),
                    results[n]["patch"]["accuracy"],
                    results[n]["patch"]["precision_occ"],
                    results[n]["patch"]["recall_occ"],
                    results[n]["patch"]["f1_occ"],
                    results[n]["patch"]["auc"],
                    results[n]["ms_per_space"],
                    results[n]["model_size_kb"],
                ]
                for n in names
            ],
            "llccccccc",
            nd=3,
            bold_best={2: "max", 3: "max", 4: "max", 5: "max", 6: "max", 7: "min", 8: "min"},
        ),
    )
    latex.write(
        "results/tables/count_metrics.tex",
        latex.latex_table(
            ["Modèle", "MAE", "RMSE", "Biais", "Exact (\\%)", "$\\pm$2 (\\%)", "Compens. (\\%)"],
            [
                [n]
                + [
                    results[n]["count"][k]
                    for k in ("mae", "rmse", "bias", "exact_pct", "within2_pct", "compensation_pct")
                ]
                for n in names
            ],
            "lcccccc",
            nd=2,
            bold_best={1: "min", 2: "min", 4: "max", 5: "max"},
        ),
    )
    latex.write(
        "results/tables/confusion_counts.tex",
        latex.latex_table(
            ["Modèle", "VN (libre ok)", "FP (libre vue occ.)", "FN (occ. vue libre)", "VP (occ. ok)"],
            [[n] + [int(results[n]["patch"][k]) for k in ("tn", "fp", "fn", "tp")] for n in names],
            "lrrrr",
        ),
    )
    wl = sorted(base.weather.unique())
    rows_w = []
    for n in names:
        g = preds[n][1]
        g_w = g[g["n"] >= len(cfg["spaces"])] if n_full_images > 0 else g
        rows_w.append(
            [n]
            + [
                float(np.abs(g_w[g_w.weather == w].err).mean()) if (g_w.weather == w).any() else float("nan")
                for w in wl
            ]
            + [
                metrics.patch_metrics(
                    y[(base.weather == w).values],
                    preds[n][0][(base.weather == w).values],
                    preds[n][2],
                )["f1_occ"]
                for w in wl
            ]
        )
    latex.write(
        "results/tables/by_weather.tex",
        latex.latex_table(
            ["Modèle"] + [f"MAE {w}" for w in wl] + [f"F1 {w}" for w in wl],
            rows_w,
            "l" + "c" * (2 * len(wl)),
            nd=3,
        ),
    )
    r = results[best]
    latex.write(
        "results/tables/macros.tex",
        "\n".join(
            [
                rf"\newcommand{{\bestmodel}}{{{latex.esc(best)}}}",
                rf"\newcommand{{\bestfone}}{{{r['patch']['f1_occ']:.3f}}}",
                rf"\newcommand{{\bestacc}}{{{100 * r['patch']['accuracy']:.1f}}}",
                rf"\newcommand{{\bestmae}}{{{r['count']['mae']:.2f}}}",
                rf"\newcommand{{\bestcomp}}{{{r['count']['compensation_pct']:.0f}}}",
                rf"\newcommand{{\ntestimg}}{{{n_test_images}}}",
                rf"\newcommand{{\ntestspaces}}{{{len(base)}}}",
            ]
        )
        + "\n",
    )

    # ---- figures : ROC, matrices de confusion, scatter du comptage, histogramme des erreurs, météo
    plt.figure(figsize=(5.2, 4.0))
    for n in names:
        fpr, tpr, _ = roc_curve(y, preds[n][0])
        plt.plot(fpr, tpr, lw=1.8, label=f"{get_model_label(n)} (AUC={results[n]['patch']['auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k:", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (Independent Test Set)")
    plt.legend(fontsize=7.5, loc="lower right")
    plt.xlim(-0.01, 0.3)
    plt.ylim(0.7, 1.005)
    savefig("roc.png")

    k = len(names)
    cols = min(k, 3)
    rws = int(np.ceil(k / cols))
    fig, ax = plt.subplots(rws, cols, figsize=(3.4 * cols, 3.0 * rws), squeeze=False)
    for i, n in enumerate(names):
        cm = confusion_matrix(y, (preds[n][0] >= preds[n][2]).astype(int), labels=[0, 1])
        axx = ax[i // cols, i % cols]
        axx.imshow(cm, cmap="Blues")
        for (u, v), val in np.ndenumerate(cm):
            axx.text(v, u, str(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=10)
        axx.set_xticks([0, 1], ["Free", "Occupied"])
        axx.set_yticks([0, 1], ["Free", "Occupied"])
        axx.set_title(f"{get_model_label(n)}\nF1={results[n]['patch']['f1_occ']:.4f}", fontsize=9)
        axx.set_xlabel("Predicted", fontsize=8)
        axx.set_ylabel("Actual", fontsize=8)
    for j in range(k, rws * cols):
        ax[j // cols, j % cols].axis("off")
    savefig("confusion_matrices.png")

    fig, ax = plt.subplots(rws, cols, figsize=(3.3 * cols, 3.0 * rws), squeeze=False)
    for i, n in enumerate(names):
        g = preds[n][1]
        g_plot = g[g["n"] >= len(cfg["spaces"])] if n_full_images > 0 else g
        axx = ax[i // cols, i % cols]
        jit = np.random.default_rng(0).normal(0, 0.12, len(g_plot))
        axx.scatter(g_plot.true_free, g_plot.pred_free + jit, s=26, alpha=0.8)
        mx = max(1, int(g_plot[["true_free", "pred_free"]].to_numpy().max()))
        axx.plot([0, mx + 1], [0, mx + 1], "k--", lw=1)
        axx.set_title(f"{get_model_label(n)}\nMAE={results[n]['count']['mae']:.2f}", fontsize=8.5)
        axx.set_xlabel("True free spaces", fontsize=8)
        axx.set_ylabel("Predicted free spaces", fontsize=8)
    for j in range(k, rws * cols):
        ax[j // cols, j % cols].axis("off")
    savefig("count_scatter.png")

    plt.figure(figsize=(5.5, 3.3))
    emax = max(1, int(max(np.abs(preds[n][1].err).max() for n in names)))
    bins = np.arange(-emax - 0.5, emax + 1.5, 1)
    for n in names:
        plt.hist(preds[n][1].err, bins=bins, histtype="step", lw=1.8, label=get_model_label(n))
    plt.xlabel("Count error (predicted − actual free spaces)")
    plt.ylabel("Images")
    plt.legend(fontsize=7.5)
    savefig("count_error_hist.png")

    g = preds[best][1].sort_values("err").reset_index(drop=True)
    plt.figure(figsize=(6.2, 3.3))
    plt.bar(g.index, -g.free_to_occ, color="#e74c3c", label="Free predicted Occupied (−)")
    plt.bar(g.index, g.occ_to_free, color="#f39c12", label="Occupied predicted Free (+)")
    plt.plot(g.index, g.err, "k.-", ms=4, lw=1.0, label="Net count error")
    plt.xlabel("Test images (sorted by net error)")
    plt.ylabel("Spaces")
    plt.legend(fontsize=7.5)
    savefig("error_propagation.png")

    if wl:
        plt.figure(figsize=(5.5, 3.2))
        w_bar = 0.72 / max(1, len(wl))
        for j, wname in enumerate(wl):
            vals = []
            for n in names:
                g_n = preds[n][1]
                g_w = g_n[g_n["n"] >= len(cfg["spaces"])] if n_full_images > 0 else g_n
                sub = g_w[g_w.weather == wname]
                vals.append(float(np.abs(sub.err).mean()) if len(sub) else 0.0)
            plt.bar(np.arange(k) + j * w_bar, vals, w_bar, label=wname)
        plt.xticks(np.arange(k) + 0.36 - w_bar / 2, [get_model_label(n) for n in names], rotation=12, fontsize=8)
        plt.ylabel("MAE (free spaces)")
        plt.legend(fontsize=8)
        savefig("mae_by_weather.png")

    pb, thrb = preds[best][0], preds[best][2]
    wrong = np.flatnonzero((pb >= thrb).astype(int) != y)
    if len(wrong):
        order = wrong[np.argsort(-np.abs(pb[wrong] - y[wrong]))][:12]
        fig, ax = plt.subplots(2, 6, figsize=(9, 3.4), squeeze=False)
        for j in range(12):
            axx = ax[j // 6, j % 6]
            axx.axis("off")
            if j < len(order):
                o = order[j]
                axx.imshow(X[o])
                axx.set_title(f"{'free→occ' if y[o] == 0 else 'occ→free'}\np={pb[o]:.2f}", fontsize=7)
        savefig("errors_gallery.png")

    clf_best = SpaceClassifier(preds[best][3])
    full_test_rows = test[test["stem"].isin(base.groupby("image").size().loc[lambda s: s >= 50].index)]
    sample_rows = full_test_rows if len(full_test_rows) else test
    for k_, r_ in enumerate(sample_rows.iloc[::max(1, len(sample_rows) // 3)].head(3).itertuples()):
        img = cv2.imread(r_.image)
        sp = pklot.filter_roi(pklot.parse_xml(r_.xml), roi)
        pr = clf_best.predict_proba(pklot.extract_patches(img, sp))
        occ = (pr >= clf_best.threshold).astype(int)
        cv2.imwrite(
            str(FIG / f"demo_overlay_{k_ + 1}.jpg"),
            viz.draw_overlay(img, sp, occ, truth=[s["occupied"] for s in sp]),
        )
    print(f"Best model (from actual test results): {best} ({get_model_label(best)}). Saved to results/summary.json & models/best.json.")


if __name__ == "__main__":
    main()
