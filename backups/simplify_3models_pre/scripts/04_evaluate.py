"""Étape 4 : évaluation sur les images RÉSERVÉES AU TEST (jours jamais vus à l'entraînement).

Produit : métriques par place, métriques de comptage, analyse des erreurs, figures et tableaux LaTeX
(results/), et désigne le meilleur modèle pour l'application (models/best.json).
"""
import argparse
import json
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
from parking.inference import SpaceClassifier, list_models  # noqa: E402

FIG = Path("results/figures")


def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=140); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); Path("results/tables").mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(a.index)
    test = idx[idx.split == "test"].reset_index(drop=True)
    if a.max_images:
        test = test.iloc[:a.max_images]
    camera = test.camera.iloc[0]
    cfg = pklot.load_spaces_config(Path("configs") / f"spaces_{camera}.json")
    roi = tuple(cfg["roi"]) if cfg["roi"] else None

    # ---- patches de test (extraits une seule fois pour tous les modèles)
    patches, rows = [], []
    for r in test.itertuples():
        img = cv2.imread(r.image)
        sp = pklot.filter_roi(pklot.parse_xml(r.xml), roi)
        patches.append(pklot.extract_patches(img, sp))
        rows += [dict(image=r.stem, space_id=s["id"], y=s["occupied"], weather=r.weather, date=r.date,
                      hour=r.hour, camera=r.camera) for s in sp]
    X = np.concatenate(patches)
    base = pd.DataFrame(rows)
    y = base.y.to_numpy()
    print(f"{len(test)} images de test, {len(base)} places.")

    # ---- prédictions de chaque modèle
    results, preds, meta = {}, {}, {}
    for path in list_models(a.models_dir):
        clf = SpaceClassifier(path)
        m = json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) if path.with_suffix(".json").exists() else {}
        t0 = time.time(); p = clf.predict_proba(X); dt = time.time() - t0
        df = base.assign(p=p)
        g = metrics.per_image_counts(df, clf.threshold)
        results[clf.name] = {"family": m.get("family", "?"), "patch": metrics.patch_metrics(y, p, clf.threshold),
                             "count": metrics.count_metrics(g), "ms_per_space": 1000 * dt / len(X),
                             "train_seconds": m.get("train_seconds"), "n_params": m.get("n_params")}
        preds[clf.name], meta[clf.name] = (p, g, clf.threshold, path), m
        print(f"{clf.name:14s} F1={results[clf.name]['patch']['f1_occ']:.4f}  MAE comptage={results[clf.name]['count']['mae']:.3f}")
    if not results:
        sys.exit("Aucun modèle trouvé dans models/ : lancez d'abord 02_train_ml.py / 03_train_dl.py")
    names = list(results)
    best = max(names, key=lambda n: (round(results[n]["patch"]["f1_occ"], 4), -results[n]["count"]["mae"]))
    Path(a.models_dir, "best.json").write_text(json.dumps({"best": best, "path": str(preds[best][3])}), encoding="utf-8")
    pd.concat([base.assign(model=n, p=preds[n][0]) for n in names]).to_csv("results/per_space_predictions.csv.gz", index=False)
    Path("results/summary.json").write_text(json.dumps({"best": best, "n_test_images": len(test),
                                                        "n_test_spaces": int(len(base)), "models": results}, indent=1))

    # ---- tableaux LaTeX
    L = lambda n: results[n]["family"]
    latex.write("results/tables/patch_metrics.tex", latex.latex_table(
        ["Modèle", "Famille", "Précision", "Rappel", "F1", "AUC", "ms/place"],
        [[n, L(n), results[n]["patch"]["accuracy"], results[n]["patch"]["recall_occ"], results[n]["patch"]["f1_occ"],
          results[n]["patch"]["auc"], results[n]["ms_per_space"]] for n in names], "llccccc",
        bold_best={2: "max", 3: "max", 4: "max", 5: "max", 6: "min"}).replace("Précision", "Accuracy"))
    latex.write("results/tables/count_metrics.tex", latex.latex_table(
        ["Modèle", "MAE", "RMSE", "Biais", "Exact (\\%)", "$\\pm$2 (\\%)", "Compens. (\\%)"],
        [[n] + [results[n]["count"][k] for k in ("mae", "rmse", "bias", "exact_pct", "within2_pct", "compensation_pct")]
         for n in names], "lcccccc", nd=2, bold_best={1: "min", 2: "min", 4: "max", 5: "max"}))
    latex.write("results/tables/confusion_counts.tex", latex.latex_table(
        ["Modèle", "VN (libre ok)", "FP (libre vue occ.)", "FN (occ. vue libre)", "VP (occ. ok)"],
        [[n] + [int(results[n]["patch"][k]) for k in ("tn", "fp", "fn", "tp")] for n in names], "lrrrr"))
    wl = sorted(base.weather.unique())
    rows_w = []
    for n in names:
        g = preds[n][1]
        rows_w.append([n] + [float(np.abs(g[g.weather == w].err).mean()) for w in wl] +
                      [metrics.patch_metrics(y[(base.weather == w).values], preds[n][0][(base.weather == w).values],
                                             preds[n][2])["f1_occ"] for w in wl])
    latex.write("results/tables/by_weather.tex", latex.latex_table(
        ["Modèle"] + [f"MAE {w}" for w in wl] + [f"F1 {w}" for w in wl], rows_w, "l" + "c" * (2 * len(wl)), nd=3))
    r = results[best]
    latex.write("results/tables/macros.tex", "\n".join([
        rf"\newcommand{{\bestmodel}}{{{latex.esc(best)}}}", rf"\newcommand{{\bestfone}}{{{r['patch']['f1_occ']:.3f}}}",
        rf"\newcommand{{\bestacc}}{{{100 * r['patch']['accuracy']:.1f}}}", rf"\newcommand{{\bestmae}}{{{r['count']['mae']:.2f}}}",
        rf"\newcommand{{\bestcomp}}{{{r['count']['compensation_pct']:.0f}}}",
        rf"\newcommand{{\ntestimg}}{{{len(test)}}}", rf"\newcommand{{\ntestspaces}}{{{len(base)}}}"]) + "\n")

    # ---- figures : ROC, matrices de confusion, scatter du comptage, histogramme des erreurs
    plt.figure(figsize=(5, 4))
    for n in names:
        fpr, tpr, _ = roc_curve(y, preds[n][0]); plt.plot(fpr, tpr, label=f"{n} (AUC={results[n]['patch']['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k:", lw=1); plt.xlabel("Taux de faux positifs"); plt.ylabel("Taux de vrais positifs")
    plt.legend(fontsize=7, loc="lower right"); plt.xlim(0, .3); plt.ylim(.7, 1.002); savefig("roc.png")

    k = len(names); cols = min(k, 3); rws = int(np.ceil(k / cols))
    fig, ax = plt.subplots(rws, cols, figsize=(3.1 * cols, 2.9 * rws), squeeze=False)
    for i, n in enumerate(names):
        cm = confusion_matrix(y, (preds[n][0] >= preds[n][2]).astype(int), labels=[0, 1])
        axx = ax[i // cols, i % cols]; axx.imshow(cm, cmap="Blues")
        for (u, v), val in np.ndenumerate(cm):
            axx.text(v, u, str(val), ha="center", va="center", color="white" if val > cm.max() / 2 else "black", fontsize=9)
        axx.set_xticks([0, 1], ["libre", "occupée"]); axx.set_yticks([0, 1], ["libre", "occupée"])
        axx.set_title(n, fontsize=9); axx.set_xlabel("prédit", fontsize=8); axx.set_ylabel("réel", fontsize=8)
    for j in range(k, rws * cols):
        ax[j // cols, j % cols].axis("off")
    savefig("confusion_matrices.png")

    fig, ax = plt.subplots(rws, cols, figsize=(3.1 * cols, 3.0 * rws), squeeze=False)
    for i, n in enumerate(names):
        g = preds[n][1]; axx = ax[i // cols, i % cols]
        jit = np.random.default_rng(0).normal(0, .12, len(g))
        axx.scatter(g.true_free, g.pred_free + jit, s=10, alpha=.6)
        lim = [0, g[["true_free", "pred_free"]].to_numpy().max() + 1]; axx.plot(lim, lim, "k--", lw=1)
        axx.set_title(f"{n} (MAE={results[n]['count']['mae']:.2f})", fontsize=8)
        axx.set_xlabel("places libres (vérité)", fontsize=8); axx.set_ylabel("places libres (prédit)", fontsize=8)
    for j in range(k, rws * cols):
        ax[j // cols, j % cols].axis("off")
    savefig("count_scatter.png")

    plt.figure(figsize=(5.5, 3.4))
    emax = max(1, int(max(np.abs(preds[n][1].err).max() for n in names)))
    bins = np.arange(-emax - .5, emax + 1.5, 1)
    for n in names:
        plt.hist(preds[n][1].err, bins=bins, histtype="step", lw=1.6, label=n)
    plt.xlabel("erreur sur le nombre de places libres (prédit − réel)"); plt.ylabel("images"); plt.legend(fontsize=7)
    savefig("count_error_hist.png")

    # ---- propagation des erreurs (meilleur modèle) : FN_libres vs FP_libres et erreur nette
    g = preds[best][1].sort_values("err").reset_index(drop=True)
    plt.figure(figsize=(6.5, 3.4))
    plt.bar(g.index, -g.free_to_occ, color="#e74c3c", label="libres vues occupées (−)")
    plt.bar(g.index, g.occ_to_free, color="#f39c12", label="occupées vues libres (+)")
    plt.plot(g.index, g.err, "k.-", ms=3, lw=.8, label="erreur nette sur le total")
    plt.xlabel("images de test (triées par erreur nette)"); plt.ylabel("nombre de places"); plt.legend(fontsize=7)
    savefig("error_propagation.png")

    plt.figure(figsize=(5.5, 3.2)); w = .8 / len(wl)
    for j, wname in enumerate(wl):
        plt.bar(np.arange(k) + j * w, [float(np.abs(preds[n][1][preds[n][1].weather == wname].err).mean()) for n in names],
                w, label=wname)
    plt.xticks(np.arange(k) + .4 - w / 2, names, rotation=20, fontsize=7); plt.ylabel("MAE (places libres)"); plt.legend(fontsize=7)
    savefig("mae_by_weather.png")

    # ---- galerie des erreurs les plus « confiantes » du meilleur modèle
    pb, thrb = preds[best][0], preds[best][2]
    wrong = np.flatnonzero((pb >= thrb).astype(int) != y)
    if len(wrong):
        order = wrong[np.argsort(-np.abs(pb[wrong] - y[wrong]))][:12]
        fig, ax = plt.subplots(2, 6, figsize=(9, 3.4), squeeze=False)
        for j in range(12):
            axx = ax[j // 6, j % 6]; axx.axis("off")
            if j < len(order):
                o = order[j]; axx.imshow(X[o])
                axx.set_title(f"{'libre→occ.' if y[o] == 0 else 'occ.→libre'}\np={pb[o]:.2f}", fontsize=7)
        savefig("errors_gallery.png")

    # ---- exemples de sortie de l'application (meilleur modèle) avec erreurs entourées en bleu
    clf = SpaceClassifier(preds[best][3])
    for k_, r_ in enumerate(test.iloc[::max(1, len(test) // 3)].head(3).itertuples()):
        img = cv2.imread(r_.image); sp = pklot.filter_roi(pklot.parse_xml(r_.xml), roi)
        pr = clf.predict_proba(pklot.extract_patches(img, sp)); occ = (pr >= clf.threshold).astype(int)
        cv2.imwrite(str(FIG / f"demo_overlay_{k_ + 1}.jpg"), viz.draw_overlay(img, sp, occ, truth=[s["occupied"] for s in sp]))
    print(f"Meilleur modèle : {best}. Résultats dans results/.")


if __name__ == "__main__":
    main()
