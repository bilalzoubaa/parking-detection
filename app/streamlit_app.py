""" Application de démonstration : l'utilisateur charge une photo, l'application repère les places libres.

Lancer :  streamlit run app/streamlit_app.py
###
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parking import pklot, viz  # noqa: E402
from parking.inference import SpaceClassifier, analyze_image, list_models  # noqa: E402

st.set_page_config(page_title="Places libres - Parking", page_icon="🅿️", layout="wide")


@st.cache_resource
def get_classifier(path: str) -> SpaceClassifier:
    return SpaceClassifier(path)


@st.cache_data
def get_config(path: str) -> dict:
    return pklot.load_spaces_config(path)


def decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ barre latérale
st.sidebar.title("Paramètres")
cams = sorted(p.stem.replace("spaces_", "") for p in (ROOT / "configs").glob("spaces_*.json"))
models = list_models(ROOT / "models")
if not cams or not models:
    st.error("Configuration ou modèle introuvable : exécutez d'abord les scripts 01 à 04 (voir README).")
    st.stop()
camera = st.sidebar.selectbox("Point de vue (caméra)", cams)
best = None
if (ROOT / "models" / "best.json").exists():
    best = Path(json.loads((ROOT / "models" / "best.json").read_text())["path"]).name
names = [m.name for m in models]
model_name = st.sidebar.selectbox("Modèle", names, index=names.index(best) if best in names else 0)
clf = get_classifier(str(ROOT / "models" / model_name))
threshold = st.sidebar.slider("Seuil « occupée »", 0.05, 0.95, float(clf.threshold), 0.05,
                              help="Une place est déclarée occupée si P(occupée) ≥ seuil.")
show_ids = st.sidebar.checkbox("Afficher les numéros de places", False)
cfg = get_config(str(ROOT / "configs" / f"spaces_{camera}.json"))
spaces = cfg["spaces"]
st.sidebar.caption(f"{len(spaces)} places dans la zone d'analyse · image de référence "
                   f"{cfg['image_width']}×{cfg['image_height']} px")

# ------------------------------------------------------------------ source de l'image
st.title("🅿️ Repérage des places libres dans un parking")
st.write("Chargez une photo prise **depuis le même point de vue fixe** que la caméra choisie : "
         "chaque place est classée *libre* (vert) ou *occupée* (rouge) et le nombre de places libres est affiché.")
demo = sorted((ROOT / "demo").glob("*.jpg"))
src = st.radio("Source", ["Charger une photo", "Image de démonstration"], horizontal=True)
img, xml_bytes, label = None, None, ""
if src == "Charger une photo":
    up = st.file_uploader("Photo du parking (JPG/PNG)", type=["jpg", "jpeg", "png"])
    xml_up = st.file_uploader("(Optionnel) annotation PKLot .xml pour comparer à la vérité terrain", type=["xml"])
    if up:
        img, label = decode(up.getvalue()), up.name
        xml_bytes = xml_up.getvalue() if xml_up else None
elif demo:
    choice = st.selectbox("Image", [d.name for d in demo])
    img, label = cv2.imread(str(ROOT / "demo" / choice)), choice
    x = (ROOT / "demo" / choice).with_suffix(".xml")
    xml_bytes = x.read_bytes() if x.exists() else None
else:
    st.info("Aucune image de démonstration dans demo/.")

# ------------------------------------------------------------------ analyse
if img is not None:
    with st.spinner("Analyse des places…"):
        res = analyze_image(img, spaces, clf, (cfg["image_width"], cfg["image_height"]), threshold)
    truth = None
    if xml_bytes:
        tmp = ROOT / "results" / "_tmp.xml"
        tmp.write_bytes(xml_bytes)
        gt = {s["id"]: s["occupied"] for s in pklot.parse_xml(tmp)}
        if all(s["id"] in gt for s in spaces):
            truth = np.array([gt[s["id"]] for s in spaces])
    out = viz.draw_overlay(res["image"], spaces, res["occupied"], show_ids, truth=truth)

    c1, c2 = st.columns(2)
    c1.subheader("Photo chargée"); c1.image(cv2.cvtColor(res["image"], cv2.COLOR_BGR2RGB), width="stretch")
    c2.subheader("Places repérées"); c2.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Places libres", res["n_free"]); m2.metric("Places occupées", res["n_occupied"])
    m3.metric("Total (zone analysée)", res["n_total"])
    if truth is not None:
        true_free = int((truth == 0).sum())
        m4.metric("Libres (vérité terrain)", true_free, delta=res["n_free"] - true_free, delta_color="inverse")
        acc = float((truth == res["occupied"]).mean())
        st.caption(f"Précision par place : {100 * acc:.1f} % — les places mal classées sont entourées en **bleu**.")
    else:
        m4.metric("Taux d'occupation", f"{100 * res['n_occupied'] / max(1, res['n_total']):.0f} %")

    table = pd.DataFrame({"place": [s["id"] for s in spaces],
                          "état": np.where(res["occupied"] == 1, "occupée", "libre"),
                          "P(occupée)": res["prob_occupied"].round(3)})
    if truth is not None:
        table["vérité"] = np.where(truth == 1, "occupée", "libre")
    with st.expander("Détail par place", expanded=False):
        st.dataframe(table, width="stretch", hide_index=True)
    ok, buf = cv2.imencode(".jpg", out)
    st.download_button("Télécharger l'image annotée", buf.tobytes(), file_name=f"annote_{label}.jpg", mime="image/jpeg")
 """
"""Application de démonstration : l'utilisateur charge une photo, l'application repère les places libres.

Lancer :  streamlit run app/streamlit_app.py
"""


import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import base64
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parking import pklot, viz  # noqa: E402
from parking.inference import SpaceClassifier, analyze_image, list_models  # noqa: E402

st.set_page_config(page_title="Places libres - Parking", page_icon="🅿️", layout="wide")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.stApp {background: #f4f7fb; color: #1d2c3b;}
.block-container {padding: 2rem 2.5rem 3rem; max-width: 1440px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {
    display: grid;
    grid-template-columns: 190px minmax(0, 1fr);
    align-items: center;
    gap: 30px;
    padding: 25px 32px;
    margin-bottom: 26px;
    color: #fff;
    background: linear-gradient(115deg, #102b46 0%, #173d61 62%, #205982 100%);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 20px;
    box-shadow: 0 12px 30px rgba(16,43,70,.14);
}
.hero-brand {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 190px;
    min-height: 104px;
    padding: 10px 13px;
    background: #fff;
    border: 1px solid rgba(255,255,255,.55);
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(0,0,0,.12);
}
.hero .logo {display: block; width: 100%; max-height: 82px; object-fit: contain;}
.hero-copy .eyebrow {
    margin-bottom: 7px;
    color: #b9d8f1;
    font-size: .73rem;
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
}
.hero h1 {margin: 0; color: #fff; font-size: clamp(1.7rem, 3vw, 2.35rem); font-weight: 750;}
.hero p {max-width: 780px; margin: 9px 0 0; color: #d7e6f3; font-size: 1rem; line-height: 1.6;}
.kpi {
    position: relative;
    min-height: 106px;
    padding: 18px 20px 18px 24px;
    background: #fff;
    border: 1px solid #e5ebf2;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(24,49,75,.05);
}
.kpi::before {
    position: absolute;
    top: 17px;
    bottom: 17px;
    left: 0;
    width: 4px;
    background: var(--c);
    border-radius: 0 4px 4px 0;
    content: "";
}
.kpi .v {font-size: 2rem; font-weight: 750; color: var(--c); line-height: 1.15;}
.kpi .l {margin-top: 5px; color: #68798b; font-size: .9rem;}
.chip {display: inline-block; margin: 0 7px 10px 0; padding: 5px 12px; border-radius: 999px;
       color: #fff; font-size: .82rem; font-weight: 650;}
.panel-title {margin: 7px 0 10px; color: #23384d; font-size: 1rem; font-weight: 700;}
div[data-testid="stImage"] img {
    border: 1px solid #e5ebf2;
    border-radius: 14px;
    box-shadow: 0 5px 18px rgba(24,49,75,.08);
}
div[data-testid="stFileUploader"] {
    padding: 12px;
    background: #fff;
    border: 1px dashed #c9d5e2;
    border-radius: 12px;
}
div[data-testid="stRadio"] {
    padding: 10px 14px;
    background: #fff;
    border: 1px solid #e5ebf2;
    border-radius: 12px;
}
section[data-testid="stSidebar"] {
    background: #eef3f8;
    border-right: 1px solid #e1e8f0;
}
section[data-testid="stSidebar"] h2 {color: #183550; font-size: 1.1rem;}
[data-testid="stTabs"] button {font-weight: 650;}
@media (max-width: 700px) {
    .block-container {padding: 1.2rem 1rem 2rem;}
    .hero {grid-template-columns: 1fr; gap: 17px; padding: 20px;}
    .hero-brand {width: 160px; min-height: 84px;}
    .hero .logo {max-height: 66px;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

def logo_html() -> str:
    f = ROOT / "assests" / "logo_fstm.png"
    if not f.exists():
        return ""
    return f'<img class="logo" alt="Logo FSTM" src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}">'

def kpi(label: str, value, color: str) -> str:
    return f'<div class="kpi" style="--c:{color}"><div class="v">{value}</div><div class="l">{label}</div></div>'


@st.cache_resource
def get_classifier(path: str) -> SpaceClassifier:
    return SpaceClassifier(path)


@st.cache_data
def get_config(path: str) -> dict:
    return pklot.load_spaces_config(path)


def decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ barre latérale
st.sidebar.markdown("## ⚙️ Paramètres")
cams = sorted(p.stem.replace("spaces_", "") for p in (ROOT / "configs").glob("spaces_*.json"))
models = list_models(ROOT / "models")
if not cams or not models:
    st.error("Configuration ou modèle introuvable : exécutez d'abord les scripts 01 à 04 (voir README).")
    st.stop()
camera = st.sidebar.selectbox("Point de vue (caméra)", cams)
best = None
if (ROOT / "models" / "best.json").exists():
    best = Path(json.loads((ROOT / "models" / "best.json").read_text())["path"]).name
names = [m.name for m in models]
model_name = st.sidebar.selectbox("Modèle", names, index=names.index(best) if best in names else 0)
clf = get_classifier(str(ROOT / "models" / model_name))
threshold = st.sidebar.slider("Seuil « occupée »", 0.05, 0.95, float(clf.threshold), 0.05,
                              help="Une place est déclarée occupée si P(occupée) ≥ seuil.")
show_ids = st.sidebar.checkbox("Afficher les numéros de places", False)
cfg = get_config(str(ROOT / "configs" / f"spaces_{camera}.json"))
spaces = cfg["spaces"]
st.sidebar.caption(f"{len(spaces)} places dans la zone d'analyse · image de référence "
                   f"{cfg['image_width']}×{cfg['image_height']} px")

# ------------------------------------------------------------------ en-tête
st.markdown(
    f'<header class="hero"><div class="hero-brand">{logo_html()}</div><div class="hero-copy">'
    '<div class="eyebrow">FSTM · Projet 11</div><h1>Repérage des places libres</h1>'
    "<p>Chargez une photo prise depuis le même point de vue fixe que la caméra : chaque place est classée "
    "libre ou occupée et le nombre de places libres est calculé.</p></div></header>", unsafe_allow_html=True)

# ------------------------------------------------------------------ source de l'image
demo = sorted((ROOT / "demo").glob("*.jpg"))
src = st.radio("Source de l'image", ["Charger une photo", "Image de démonstration"], horizontal=True)
img, xml_bytes, label = None, None, ""
if src == "Charger une photo":
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Photo du parking (JPG/PNG)", type=["jpg", "jpeg", "png"])
    xml_up = c2.file_uploader("(Optionnel) annotation PKLot .xml", type=["xml"],
                              help="Permet de comparer le résultat à la vérité terrain.")
    if up:
        img, label = decode(up.getvalue()), up.name
        xml_bytes = xml_up.getvalue() if xml_up else None
elif demo:
    choice = st.selectbox("Image de démonstration", [d.name for d in demo])
    img, label = cv2.imread(str(ROOT / "demo" / choice)), choice
    x = (ROOT / "demo" / choice).with_suffix(".xml")
    xml_bytes = x.read_bytes() if x.exists() else None
else:
    st.info("Aucune image de démonstration dans demo/.")

# ------------------------------------------------------------------ analyse
if img is not None:
    with st.spinner("Analyse des places…"):
        res = analyze_image(img, spaces, clf, (cfg["image_width"], cfg["image_height"]), threshold)
    truth = None
    if xml_bytes:
        tmp = ROOT / "results" / "_tmp.xml"
        tmp.write_bytes(xml_bytes)
        gt = {s["id"]: s["occupied"] for s in pklot.parse_xml(tmp)}
        if all(s["id"] in gt for s in spaces):
            truth = np.array([gt[s["id"]] for s in spaces])
    out = viz.draw_overlay(res["image"], spaces, res["occupied"], show_ids, truth=truth)

    st.markdown("&nbsp;")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Places libres", res["n_free"], "#27AE60"), unsafe_allow_html=True)
    k2.markdown(kpi("Places occupées", res["n_occupied"], "#E74C3C"), unsafe_allow_html=True)
    k3.markdown(kpi("Total (zone analysée)", res["n_total"], "#3498DB"), unsafe_allow_html=True)
    if truth is not None:
        true_free = int((truth == 0).sum())
        k4.markdown(kpi(f"Libres réelles (écart : {res['n_free'] - true_free:+d})", true_free, "#8E44AD"),
                    unsafe_allow_html=True)
    else:
        k4.markdown(kpi("Taux d'occupation", f"{100 * res['n_occupied'] / max(1, res['n_total']):.0f} %", "#8E44AD"),
                    unsafe_allow_html=True)

    st.markdown("&nbsp;")
    tab1, tab2 = st.tabs(["🖼️ Analyse", "📋 Détail par place"])
    with tab1:
        st.markdown('<span class="chip" style="background:#27AE60">libre</span>'
                    '<span class="chip" style="background:#E74C3C">occupée</span>'
                    + ('<span class="chip" style="background:#3498DB">erreur du modèle</span>' if truth is not None else ""),
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.markdown('<div class="panel-title">Photo chargée</div>', unsafe_allow_html=True)
        a.image(cv2.cvtColor(res["image"], cv2.COLOR_BGR2RGB), width="stretch")
        b.markdown('<div class="panel-title">Places repérées</div>', unsafe_allow_html=True)
        b.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), width="stretch")
        if truth is not None:
            acc = float((truth == res["occupied"]).mean())
            st.caption(f"Précision par place : {100 * acc:.1f} % — les places mal classées sont entourées en bleu.")
        ok, buf = cv2.imencode(".jpg", out)
        st.download_button("⬇️ Télécharger l'image annotée", buf.tobytes(), file_name=f"annote_{label}.jpg", mime="image/jpeg")
    with tab2:
        table = pd.DataFrame({"place": [s["id"] for s in spaces],
                              "état": np.where(res["occupied"] == 1, "occupée", "libre"),
                              "P(occupée)": res["prob_occupied"].round(3)})
        if truth is not None:
            table["vérité"] = np.where(truth == 1, "occupée", "libre")
        st.dataframe(table, width="stretch", hide_index=True)