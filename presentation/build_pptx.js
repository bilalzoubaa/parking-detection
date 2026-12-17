/* Génère presentation/Projet11_Presentation.pptx
 *   npm install && node build_pptx.js
 * Si results/summary.json et results/figures/*.png existent (après scripts 01 à 04), les diapositives de
 * résultats sont remplies automatiquement ; sinon des cadres « À insérer » indiquent ce qui manque. */
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const RES = path.join(ROOT, "results");
const K = { dk: "14304D", ink: "1B2A3A", blue: "3498DB", lt: "EAF3FB", green: "27AE60", red: "E74C3C",
            amber: "F39C12", purple: "8E44AD", gray: "6B7C8F", white: "FFFFFF", line: "C9D8E6" };
const HEAD = "Cambria", BODY = "Calibri";
const have = (p) => fs.existsSync(p);
const fig = (n) => path.join(RES, "figures", n);
let S = null;
try { S = JSON.parse(fs.readFileSync(path.join(RES, "summary.json"), "utf8")); } catch (e) { S = null; }

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                       // 10 x 5.625 in
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };
pres.title = "Projet 11 - Repérage des places libres dans un parking";
pres.author = "AIT TALEB Ibrahim";

const FOOT = "Projet 11 · Repérage des places libres · AIT TALEB Ibrahim · IDSI S5";
pres.defineSlideMaster({ title: "TITLE", background: { color: K.dk }, objects: [] });
pres.defineSlideMaster({
  title: "CONTENT", background: { color: K.white },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.8, fontFace: HEAD,
        fontSize: 32, bold: true, color: K.dk, margin: 0, valign: "middle", align: "left" }, text: "" } },
    { text: { text: FOOT, options: { x: 0.5, y: 5.22, w: 7, h: 0.25, fontSize: 10, color: K.gray, fontFace: BODY, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.22, w: 0.5, h: 0.25, fontSize: 10, color: K.gray, fontFace: BODY },
});
pres.defineSlideMaster({
  title: "DARK", background: { color: K.dk },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.8, fontFace: HEAD,
        fontSize: 32, bold: true, color: K.white, margin: 0, valign: "middle", align: "left" }, text: "" } }],
});

// ---------------------------------------------------------------- aides
const txt = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: BODY, color: K.ink, margin: 0, valign: "top" }, o));
function card(s, x, y, w, h, fill) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill || K.lt }, line: { color: fill || K.lt, width: 0 } });
}
function dot(s, x, y, d, color, label) {         // pastille colorée (motif : « place » verte / rouge)
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 } });
  if (label !== undefined) txt(s, String(label), { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: 14, color: K.white });
}
function titled(title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function slot(s, x, y, w, h, label) {              // cadre « à insérer » quand le résultat n'existe pas encore
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: "F7F9FB" }, line: { color: K.gray, width: 1, dashType: "dash" } });
  txt(s, "À insérer après exécution :\n" + label, { x: x + 0.2, y, w: w - 0.4, h, align: "center", valign: "middle", fontSize: 14, color: K.gray, italic: true });
}
function imgOrSlot(s, file, x, y, w, h, label) {
  if (have(file)) s.addImage({ path: file, x, y, w, h, sizing: { type: "contain", w, h } });
  else slot(s, x, y, w, h, label);
}
const fmt = (v, n = 3) => (typeof v === "number" ? v.toFixed(n).replace(".", ",") : "–");

// ================================================================= 1. Titre
{
  const s = pres.addSlide({ masterName: "TITLE" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 0.5, w: 2.4, h: 1.2, rectRadius: 0.1, fill: { color: K.white }, line: { color: K.white, width: 0 } });
  s.addImage({ path: path.join(__dirname, "logo_fstm.png"), x: 0.6, y: 0.55, w: 2.2, h: 1.1, sizing: { type: "contain", w: 2.2, h: 1.1 } });
  txt(s, "Repérage des places libres\ndans un parking", { x: 0.5, y: 2.0, w: 9, h: 1.4, fontFace: HEAD, fontSize: 40, bold: true, color: K.white, valign: "middle" });
  txt(s, "Classification des places par ML et Deep Learning sur le jeu PKLot", { x: 0.5, y: 3.45, w: 9, h: 0.4, fontSize: 18, color: "BFD9EF" });
  txt(s, "Projet 11 · ML pour le traitement d'images · IDSI3 (S5)", { x: 0.5, y: 4.3, w: 6.8, h: 0.3, fontSize: 14, color: "BFD9EF" });
  txt(s, "AIT TALEB Ibrahim  ·  Encadrant : Pr. Adil CHAKHTOUNA", { x: 0.5, y: 4.7, w: 6.8, h: 0.3, fontSize: 14, bold: true, color: K.white });
  dot(s, 8.4, 4.2, 0.55, K.green); dot(s, 9.05, 4.2, 0.55, K.red);
  s.addNotes("Présenter le sujet en une phrase : à partir d'une photo prise d'un point de vue fixe, indiquer l'état de chaque place et le nombre de places libres.");
}

// ================================================================= 2. Contexte
{
  const s = titled("Pourquoi compter par vision ?", "Deux familles de solutions : un capteur par place (fiable mais coûteux, le coût croît avec le nombre de places) ou une caméra qui observe de nombreuses places. Le défi de la vision : ombres, pluie, occlusions.");
  card(s, 0.5, 1.3, 4.3, 2.6);
  dot(s, 0.75, 1.5, 0.5, K.gray, "1");
  txt(s, "Un capteur par place", { x: 1.4, y: 1.5, w: 3.2, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
  txt(s, "Boucle magnétique, ultrason…\nFiable, mais installation et entretien pour chaque place.", { x: 0.75, y: 2.2, w: 3.8, h: 1.5, fontSize: 16 });
  card(s, 5.2, 1.3, 4.3, 2.6);
  dot(s, 5.45, 1.5, 0.5, K.blue, "2");
  txt(s, "Une caméra fixe", { x: 6.1, y: 1.5, w: 3.2, h: 0.5, fontSize: 20, bold: true, valign: "middle" });
  txt(s, "Une seule caméra en hauteur couvre des dizaines de places. Un algorithme déduit l'état de chacune.", { x: 5.45, y: 2.2, w: 3.8, h: 1.5, fontSize: 16 });
  card(s, 0.5, 4.15, 9, 0.8, K.dk);
  txt(s, "Défi : ombres, pluie, reflets, véhicules masqués par leurs voisins", { x: 0.8, y: 4.15, w: 8.4, h: 0.8, fontSize: 18, bold: true, color: K.white, valign: "middle" });
}

// ================================================================= 3. Cahier des charges
{
  const s = titled("Ce que demande le sujet", "Reprendre les quatre exigences du sujet : jeu PKLot + zone, comparaison ML/DL avec analyse d'erreurs, démonstration, livrables.");
  const items = [
    ["PKLot et zone d'analyse", "Choisir un point de vue fixe et délimiter la zone à analyser.", K.blue],
    ["Comparer ML et DL", "Photos réservées au test ; erreurs par place et effet sur le total.", K.green],
    ["Démonstration", "L'utilisateur charge une photo et repère les places libres.", K.amber],
    ["Livrables", "Rapport (30 pages), présentation orale, code documenté.", K.purple],
  ];
  items.forEach((it, i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.3 + Math.floor(i / 2) * 1.9;
    card(s, x, y, 4.4, 1.7);
    dot(s, x + 0.25, y + 0.25, 0.55, it[2], i + 1);
    txt(s, it[0], { x: x + 1.0, y: y + 0.25, w: 3.2, h: 0.55, fontSize: 18, bold: true, valign: "middle" });
    txt(s, it[1], { x: x + 0.25, y: y + 0.95, w: 3.95, h: 0.7, fontSize: 14 });
  });
}

// ================================================================= 4. Données
{
  const s = titled("Le jeu de données PKLot", "Chiffres de la publication d'origine : 12 417 images, 695 899 places annotées. Trois caméras (PUCPR, UFPR04, UFPR05) et trois conditions météo. Point de vue retenu par défaut : PUCPR.");
  const stats = [["12 417", "images"], ["695 899", "places annotées"], ["3 × 3", "caméras × météos"]];
  stats.forEach((st, i) => {
    const y = 1.3 + i * 1.2;
    card(s, 0.5, y, 3.6, 1.05);
    txt(s, st[0], { x: 0.7, y, w: 3.2, h: 0.6, fontFace: HEAD, fontSize: 30, bold: true, color: K.blue, valign: "middle" });
    txt(s, st[1], { x: 0.7, y: y + 0.62, w: 3.2, h: 0.35, fontSize: 14, color: K.gray });
  });
  imgOrSlot(s, fig("parking_layout.png"), 4.4, 1.3, 5.1, 2.95, "results/figures/parking_layout.png\n(lancer scripts/01_prepare_data.py)");
  txt(s, "Point de vue retenu : PUCPR, avec contours de places (jaune)", { x: 4.4, y: 4.4, w: 5.1, h: 0.5, fontSize: 14, color: K.gray });
}

// ================================================================= 5. Protocole
{
  const s = titled("Découpage sans fuite de données", "Deux images prises à quelques secondes d'écart sont quasi identiques. On découpe donc par journées entières, séparément pour chaque météo : le test porte sur des jours jamais vus.");
  const cols = [K.blue, K.blue, K.blue, K.blue, K.blue, K.blue, K.amber, K.amber, K.purple, K.purple];
  cols.forEach((c, i) => {
    const x = 0.56 + i * 0.9;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 0.78, h: 0.7, rectRadius: 0.08, fill: { color: c }, line: { color: c, width: 0 } });
    txt(s, "J" + (i + 1), { x, y: 1.35, w: 0.78, h: 0.7, align: "center", valign: "middle", bold: true, fontSize: 14, color: K.white });
  });
  [["Apprentissage · 60 %", K.blue], ["Validation 20 %", K.amber], ["Test 20 %", K.purple]].forEach((l, i) => {
    const x = [0.56, 5.96, 7.76][i];
    dot(s, x, 2.2, 0.22, l[1]);
    txt(s, l[0], { x: x + 0.3, y: 2.17, w: i === 0 ? 3.0 : 1.35, h: 0.28, fontSize: 14, valign: "middle" });
  });
  const c = [["1 image sur 10", "Sous-échantillonnage par jour : les images voisines sont très corrélées."],
             ["Jours entiers", "Jours triés dans le temps, par météo : on teste sur le futur."],
             ["Seuil sur validation", "Le seuil de décision n'est jamais réglé sur le test."]];
  c.forEach((it, i) => {
    const x = 0.5 + i * 3.1;
    card(s, x, 2.85, 2.8, 2.1);
    txt(s, it[0], { x: x + 0.2, y: 3.0, w: 2.4, h: 0.4, fontSize: 18, bold: true, color: K.dk });
    txt(s, it[1], { x: x + 0.2, y: 3.5, w: 2.4, h: 1.35, fontSize: 14 });
  });
}

// ================================================================= 6. Pipeline
{
  const s = titled("Chaîne de traitement", "Le point de vue est fixe : les contours de places sont connus, donc pas de détection. On redresse chaque place, on la classe, on compte.");
  const steps = ["Photo\n(point de vue fixe)", "Zone d'analyse\n(contours)", "Vignettes\nredressées 64×64", "Classifieur\nML ou DL", "Décompte et\naffichage"];
  steps.forEach((t, i) => {
    const x = 0.5 + i * 1.85;
    card(s, x, 1.5, 1.6, 1.4, i === 3 ? K.blue : K.lt);
    txt(s, t, { x: x + 0.05, y: 1.5, w: 1.5, h: 1.4, align: "center", valign: "middle", fontSize: 14, bold: true, color: i === 3 ? K.white : K.dk });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: x + 1.62, y: 2.2, w: 0.21, h: 0, line: { color: K.gray, width: 2, endArrowType: "triangle" } });
  });
  card(s, 0.5, 3.3, 4.4, 1.6); card(s, 5.1, 3.3, 4.4, 1.6);
  txt(s, "Modèle léger", { x: 0.75, y: 3.45, w: 3.9, h: 0.4, fontSize: 18, bold: true, color: K.dk });
  txt(s, "Classer une petite vignette coûte peu.", { x: 0.75, y: 3.95, w: 3.9, h: 0.8, fontSize: 14 });
  txt(s, "Erreur locale", { x: 5.35, y: 3.45, w: 3.9, h: 0.4, fontSize: 18, bold: true, color: K.dk });
  txt(s, "Une erreur reste limitée à une seule place.", { x: 5.35, y: 3.95, w: 3.9, h: 0.8, fontSize: 14 });
}

// ================================================================= 7. Vignettes
{
  const s = titled("Redresser chaque place", "Transformation de perspective : les 4 sommets du contour sont envoyés sur les coins d'un carré 64×64. Cela normalise l'orientation et l'échelle.");
  [["Contour à 4 sommets", "lu dans le XML PKLot"], ["Homographie", "vers un carré 64 × 64 px"], ["Vignette RGB", "entrée des classifieurs"]].forEach((it, i) => {
    const y = 1.3 + i * 1.2;
    dot(s, 0.5, y + 0.1, 0.55, K.blue, i + 1);
    txt(s, it[0], { x: 1.25, y, w: 3.0, h: 0.4, fontSize: 18, bold: true, color: K.dk });
    txt(s, it[1], { x: 1.25, y: y + 0.45, w: 3.0, h: 0.5, fontSize: 14, color: K.gray });
  });
  imgOrSlot(s, fig("dataset_samples.png"), 4.5, 1.3, 5.0, 1.5, "results/figures/dataset_samples.png");
  dot(s, 4.5, 3.25, 0.28, K.green); txt(s, "libre (ligne du haut)", { x: 4.9, y: 3.22, w: 2.5, h: 0.34, fontSize: 14, valign: "middle" });
  dot(s, 4.5, 3.75, 0.28, K.red);   txt(s, "occupée (ligne du bas)", { x: 4.9, y: 3.72, w: 2.8, h: 0.34, fontSize: 14, valign: "middle" });
}

// ================================================================= 8. ML
{
  const s = titled("Approches de ML classique", "Quatre chaînes : HOG+SVM linéaire, HOG+PCA+SVM RBF, LBP+HSV+forêt aléatoire, fusion HOG+LBP+HSV+gradient boosting.");
  const m = [["hog_linsvm", "HOG + SVM linéaire calibré", K.blue], ["hog_rbfsvm", "HOG + PCA + SVM à noyau RBF", K.blue],
             ["lbp_hsv_rf", "LBP + HSV + forêt aléatoire", K.green], ["fusion_hgb", "HOG + LBP + HSV + gradient boosting", K.amber]];
  m.forEach((it, i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.3 + Math.floor(i / 2) * 1.85;
    card(s, x, y, 4.4, 1.65);
    dot(s, x + 0.25, y + 0.3, 0.5, it[2]);
    txt(s, it[0], { x: x + 1.0, y: y + 0.3, w: 3.2, h: 0.5, fontFace: "Courier New", fontSize: 16, bold: true, valign: "middle" });
    txt(s, it[1], { x: x + 0.25, y: y + 0.95, w: 3.95, h: 0.6, fontSize: 15 });
  });
}

// ================================================================= 9. DL
{
  const s = titled("Approches de Deep Learning", "CNN léger de 4 blocs (~98 mille paramètres) entraîné de zéro ; MobileNetV2 pré-entraîné ImageNet en deux phases (tête puis dégel). Entraînement commun : perte pondérée, AdamW, augmentation, arrêt anticipé.");
  card(s, 0.5, 1.3, 4.4, 2.5); card(s, 5.1, 1.3, 4.4, 2.5);
  txt(s, "CNN léger", { x: 0.75, y: 1.45, w: 3.9, h: 0.45, fontSize: 20, bold: true, color: K.dk });
  txt(s, "4 blocs conv–BN–ReLU–pool\n≈ 98 000 paramètres\nEntraîné de zéro", { x: 0.75, y: 2.05, w: 3.9, h: 1.6, fontSize: 16 });
  txt(s, "MobileNetV2", { x: 5.35, y: 1.45, w: 3.9, h: 0.45, fontSize: 20, bold: true, color: K.dk });
  txt(s, "Pré-entraîné sur ImageNet\n2 phases : tête, puis dégel\nEntrée 96 × 96 px", { x: 5.35, y: 2.05, w: 3.9, h: 1.6, fontSize: 16 });
  card(s, 0.5, 4.05, 9, 0.9, K.dk);
  txt(s, "Perte pondérée · AdamW · augmentation · arrêt anticipé sur le F1 de validation", { x: 0.8, y: 4.05, w: 8.4, h: 0.9, fontSize: 16, bold: true, color: K.white, valign: "middle" });
}

// ================================================================= 10. Erreurs -> total
{
  const s = titled("Des erreurs par place au total", "Le total affiché est F_prédit = F - a + b. Les deux types d'erreur se compensent partiellement. Le biais est nul si N_o r_o = N_f r_f. L'écart-type croît en racine de N.");
  card(s, 0.5, 1.3, 4.4, 1.9);
  txt(s, "e = b − a", { x: 0.5, y: 1.4, w: 4.4, h: 0.9, align: "center", valign: "middle", fontFace: HEAD, fontSize: 40, bold: true, color: K.dk });
  txt(s, "erreur sur le total, avec |e| ≤ a + b", { x: 0.5, y: 2.4, w: 4.4, h: 0.5, align: "center", fontSize: 16, color: K.gray });
  dot(s, 5.2, 1.4, 0.4, K.red);   txt(s, "a : places libres vues occupées (total −)", { x: 5.75, y: 1.35, w: 3.8, h: 0.5, fontSize: 14, valign: "middle" });
  dot(s, 5.2, 2.15, 0.4, K.amber); txt(s, "b : places occupées vues libres (total +)", { x: 5.75, y: 2.1, w: 3.8, h: 0.5, fontSize: 14, valign: "middle" });
  card(s, 0.5, 3.45, 9, 1.5);
  txt(s, "Biais attendu :  E[e] = N_o·r_o − N_f·r_f", { x: 0.8, y: 3.55, w: 8.4, h: 0.5, fontSize: 18, bold: true, color: K.dk });
  txt(s, "Compensation κ = 1 − Σ|e| / Σ(a + b) : 0 si rien ne se compense, 1 si tout se compense. Les ombres et la pluie touchent plusieurs places à la fois (erreurs corrélées).", { x: 0.8, y: 4.1, w: 8.4, h: 0.8, fontSize: 14 });
}

// ================================================================= 11. Résultats par place
{
  const s = titled("Résultats : classification par place", "Lire le tableau : comparer les familles ML et DL en F1 et AUC, et le coût en ms par place.");
  if (S) {
    const names = Object.keys(S.models);
    const hdr = ["Modèle", "Famille", "Accuracy", "F1", "AUC", "ms/place"].map((t) => ({ text: t, options: { bold: true, color: K.white, fill: { color: K.dk }, align: "center", fontSize: 14 } }));
    const rows = [hdr].concat(names.map((n) => {
      const r = S.models[n], p = r.patch, best = n === S.best;
      const o = (a) => ({ align: a, fontSize: 14, bold: best, color: K.ink, fill: { color: best ? K.lt : K.white } });
      return [{ text: n, options: o("left") }, { text: r.family, options: o("center") }, { text: fmt(p.accuracy), options: o("center") },
              { text: fmt(p.f1_occ), options: o("center") }, { text: fmt(p.auc), options: o("center") }, { text: fmt(r.ms_per_space, 2), options: o("center") }];
    }));
    s.addTable(rows, { x: 0.5, y: 1.3, w: 9, colW: [2.4, 1.2, 1.4, 1.4, 1.3, 1.3], rowH: 0.42, border: { type: "solid", color: K.line, pt: 1 }, fontFace: BODY });
    txt(s, `Meilleur modèle : ${S.best} (ligne en surbrillance) · ${S.n_test_images} images de test, ${S.n_test_spaces} places`, { x: 0.5, y: 4.6, w: 9, h: 0.35, fontSize: 14, color: K.gray });
  } else slot(s, 0.5, 1.3, 9, 3.6, "tableau des métriques par place\n(scripts 01 à 04, puis node build_pptx.js)");
}

// ================================================================= 12. Comptage
{
  const s = titled("Résultats : nombre de places libres", "Erreur absolue moyenne (MAE) sur le total par image, par modèle. Comparer à la MAE du nombre d'erreurs par place pour illustrer la compensation.");
  if (S) {
    const names = Object.keys(S.models);
    s.addChart(pres.charts.BAR, [{ name: "MAE (places libres)", labels: names, values: names.map((n) => +S.models[n].count.mae.toFixed(3)) }], {
      x: 0.5, y: 1.3, w: 5.6, h: 3.6, barDir: "col", chartColors: [K.blue], showTitle: true, title: "MAE sur le total (places)", titleFontSize: 14, titleColor: K.ink,
      showValue: true, dataLabelFontSize: 12, dataLabelColor: K.ink, dataLabelFormatCode: "0.00", showLegend: false,
      catAxisLabelColor: K.ink, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisLabelColor: K.gray, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
      valGridLine: { color: K.line, size: 0.5 }, catGridLine: { style: "none" } });
    const b = S.models[S.best].count;
    card(s, 6.4, 1.3, 3.1, 3.6);
    txt(s, "Meilleur modèle", { x: 6.6, y: 1.45, w: 2.7, h: 0.35, fontSize: 14, color: K.gray });
    txt(s, S.best, { x: 6.6, y: 1.8, w: 2.7, h: 0.4, fontFace: "Courier New", fontSize: 16, bold: true, color: K.dk });
    [["Exact", fmt(b.exact_pct, 0) + " %"], ["± 2 places", fmt(b.within2_pct, 0) + " %"], ["Compensation", fmt(b.compensation_pct, 0) + " %"]].forEach((r, i) => {
      txt(s, r[1], { x: 6.6, y: 2.35 + i * 0.85, w: 2.7, h: 0.5, fontFace: HEAD, fontSize: 28, bold: true, color: K.blue, valign: "middle" });
      txt(s, r[0], { x: 6.6, y: 2.83 + i * 0.85, w: 2.7, h: 0.3, fontSize: 14, color: K.gray });
    });
  } else slot(s, 0.5, 1.3, 9, 3.6, "diagramme de l'erreur de comptage par modèle\n(scripts 01 à 04, puis node build_pptx.js)");
}

// ================================================================= 13. Analyse d'erreurs
{
  const s = titled("Analyse des erreurs", "Montrer les erreurs les plus confiantes du meilleur modèle et les classer : ombres, occlusions, pluie, véhicule mal garé, erreur d'annotation. Puis la propagation vers le total.");
  imgOrSlot(s, fig("errors_gallery.png"), 0.5, 1.3, 4.4, 2.6, "results/figures/errors_gallery.png");
  imgOrSlot(s, fig("error_propagation.png"), 5.1, 1.3, 4.4, 2.6, "results/figures/error_propagation.png");
  txt(s, "Erreurs les plus confiantes", { x: 0.5, y: 4.0, w: 4.4, h: 0.35, fontSize: 14, bold: true, color: K.dk });
  txt(s, "Erreurs par place et erreur nette sur le total", { x: 5.1, y: 4.0, w: 4.4, h: 0.35, fontSize: 14, bold: true, color: K.dk });
  txt(s, "Causes à identifier : ombres · occlusions · pluie · véhicule mal garé · annotation", { x: 0.5, y: 4.45, w: 9, h: 0.4, fontSize: 14, color: K.gray });
}

// ================================================================= 14. Démo
{
  const s = titled("Démonstration de l'application", "Lancer streamlit run app/streamlit_app.py. Charger une photo, choisir le modèle, observer l'image annotée, le décompte et le détail par place. Avec le XML, les erreurs sont entourées en bleu.");
  ["Charger une photo", "Choisir le modèle et le seuil", "Lire le décompte et l'image annotée", "Comparer à la vérité terrain"].forEach((t, i) => {
    const y = 1.3 + i * 0.9;
    dot(s, 0.5, y, 0.5, K.blue, i + 1);
    txt(s, t, { x: 1.2, y, w: 3.3, h: 0.7, fontSize: 16, bold: true, valign: "middle" });
  });
  const f = have(fig("app_capture.png")) ? fig("app_capture.png") : fig("demo_overlay_1.jpg");
  imgOrSlot(s, f, 4.7, 1.3, 4.8, 2.7, "results/figures/app_capture.png\n(capture d'écran de l'application)");
  txt(s, "vert = libre · rouge = occupée · bleu = erreur", { x: 4.7, y: 4.2, w: 4.8, h: 0.4, fontSize: 14, color: K.gray });
}

// ================================================================= 15. Conclusion
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Conclusion et perspectives", { placeholder: "title" });
  s.addNotes("Reprendre : pipeline complet, protocole sans fuite, analyse de la propagation des erreurs, application. Perspectives : inter-parkings, lissage temporel, contexte spatial, détection directe, déploiement embarqué.");
  const c = [["Pipeline complet", "Redressement, 6 classifieurs, évaluation, application", K.blue],
             ["Erreurs vs total", "Les erreurs se compensent : le biais compte", K.green],
             ["Suite", "Autre parking, lissage temporel, déploiement embarqué", K.amber]];
  c.forEach((it, i) => {
    const x = 0.5 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 2.8, h: 2.8, rectRadius: 0.12, fill: { color: "1D4468" }, line: { color: "1D4468", width: 0 } });
    dot(s, x + 0.25, 1.75, 0.55, it[2]);
    txt(s, it[0], { x: x + 0.25, y: 2.5, w: 2.35, h: 0.5, fontSize: 18, bold: true, color: K.white });
    txt(s, it[1], { x: x + 0.25, y: 3.05, w: 2.35, h: 1.1, fontSize: 14, color: "D5E6F5" });
  });
  txt(s, "Merci pour votre attention. Questions ?", { x: 0.5, y: 4.6, w: 9, h: 0.5, fontFace: HEAD, fontSize: 24, bold: true, color: K.white });
}

pres.writeFile({ fileName: path.join(__dirname, "Projet11_Presentation.pptx") }).then((f) => console.log("Écrit :", f));
