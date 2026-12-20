"""Clean, modern UI theme and reusable components for the Smart Parking app."""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

_TOKENS = {
    "light": {
        "--bg": "#f4f7fb",
        "--surface": "#ffffff",
        "--surface-2": "#edf3f8",
        "--line": "#dce5ef",
        "--ink": "#12233a",
        "--muted": "#60728a",
        "--brand": "#0f2942",
        "--brand-2": "#2563eb",
        "--shadow": "0 12px 30px rgba(15, 41, 66, .10)",
        "--shadow-soft": "0 4px 14px rgba(15, 41, 66, .06)",
        "--hero-start": "#0f2942",
        "--hero-end": "#1f5a86",
    },
    "dark": {
        "--bg": "#08111f",
        "--surface": "#111d2d",
        "--surface-2": "#1a2a40",
        "--line": "#2b3c55",
        "--ink": "#edf4ff",
        "--muted": "#a7b7cc",
        "--brand": "#10263f",
        "--brand-2": "#60a5fa",
        "--shadow": "0 12px 30px rgba(0, 5, 12, .48)",
        "--shadow-soft": "0 4px 14px rgba(0, 5, 12, .34)",
        "--hero-start": "#10263f",
        "--hero-end": "#225d82",
    },
}

CSS = """
#MainMenu {visibility: visible;}
footer {visibility: hidden;}
html, body {background: var(--bg);}
html {color-scheme: light;}
.stApp {background: var(--bg); color: var(--ink);}
.block-container {padding: 1rem 2rem 2.8rem; max-width: 1440px;}
header[data-testid="stHeader"] {background: transparent;}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {
    color: var(--ink) !important; fill: var(--ink) !important;
}

/* ---- Navbar (logo FSTM à gauche + bouton thème à droite) ---- */
.st-key-topnav {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 10px 14px !important;
    margin-bottom: 18px;
    box-shadow: var(--shadow-soft);
}
.st-key-topnav [data-testid="stHorizontalBlock"] {align-items: center; gap: 12px;}
.nav-brand {display: flex; align-items: center; gap: 14px;}
.brand-badge {
    display: flex; align-items: center; justify-content: center;
    height: 40px; padding: 5px 12px;
    background: #ffffff; border: 1px solid var(--line); border-radius: 12px;
    box-shadow: var(--shadow-soft);
}
.brand-badge .logo {display: block; height: 25px; width: auto; max-width: 190px; object-fit: contain;}
.brand-copy {display: flex; flex-direction: column; line-height: 1.2;}
.brand-name {color: var(--ink); font-size: 1.05rem; font-weight: 750;}
.brand-sub {color: var(--muted); font-size: .82rem; font-weight: 500; letter-spacing: .02em;}

div.st-key-theme_toggle button {
    width: 100%;
    height: 40px !important;
    min-height: 40px !important;
    justify-content: center;
    border-radius: 999px !important;
    background: var(--surface-2) !important;
    border: 1px solid var(--line) !important;
    color: var(--ink) !important;
    font-weight: 650 !important;
    padding: 0 .9rem !important;
    transition: background .15s ease, border-color .15s ease, color .15s ease;
}
div.st-key-theme_toggle button p {color: inherit !important;}
div.st-key-theme_toggle button:hover {
    background: var(--brand-2) !important;
    border-color: var(--brand-2) !important;
    color: #ffffff !important;
}

/* ---- Hero ---- */
.hero {
    padding: 24px 28px; margin-bottom: 20px; color: #ffffff;
    background: linear-gradient(115deg, var(--hero-start) 0%, #173d61 58%, var(--hero-end) 100%);
    border: 1px solid rgba(255, 255, 255, .12);
    border-radius: 18px;
    box-shadow: 0 10px 28px rgba(10, 25, 45, .18);
}
.hero .eyebrow {
    margin-bottom: 6px; color: #b9d8f1; font-size: .74rem; font-weight: 700;
    letter-spacing: .12em; text-transform: uppercase;
}
.hero h1 {margin: 0; color: #ffffff !important; font-size: clamp(1.5rem, 2.6vw, 2.05rem); font-weight: 750;}
.hero p {max-width: 860px; margin: 7px 0 0; color: #d7e6f3 !important; font-size: .95rem; line-height: 1.55;}

/* ---- KPI cards ---- */
.kpi {
    position: relative; min-height: 102px;
    padding: 16px 18px 16px 22px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    box-shadow: var(--shadow-soft);
    transition: transform .15s ease, box-shadow .15s ease;
}
.kpi:hover {transform: translateY(-1px); box-shadow: var(--shadow);}
.kpi::before {
    position: absolute; top: 15px; bottom: 15px; left: 0; width: 4px;
    background: var(--c); border-radius: 0 4px 4px 0; content: "";
}
.kpi .v {font-size: 1.9rem; font-weight: 750; color: var(--c); line-height: 1.15;}
.kpi .l {margin-top: 4px; color: var(--muted); font-size: .88rem; font-weight: 500;}
.kpi .s {margin-top: 3px; color: var(--muted); font-size: .78rem; opacity: .85;}

/* ---- Chips & pills ---- */
.chip {
    display: inline-block; margin: 0 8px 10px 0; padding: 4px 12px;
    border-radius: 999px; color: #ffffff; font-size: .8rem; font-weight: 650;
}
.meta-bar {display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0 14px;}
.meta-pill {
    display: inline-block; padding: 4px 11px;
    background: var(--surface-2); color: var(--ink);
    border: 1px solid var(--line); border-radius: 999px;
    font-size: .8rem; font-weight: 600;
}
.panel-title {margin: 8px 0 8px; color: var(--ink); font-size: 1rem; font-weight: 700;}

/* ---- Markdown text ---- */
.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
.stMarkdown strong, .stMarkdown em {color: var(--ink);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: var(--muted) !important;}

/* ---- Streamlit widgets ---- */
section[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] h2 {
    margin-bottom: .35rem; color: var(--muted);
    font-size: .85rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg {fill: var(--ink) !important;}

label, label p, div[data-testid="stWidgetLabel"] p, div[data-testid="stWidgetLabel"] label {
    color: var(--ink) !important;
}
div[data-baseweb="select"] > div {
    background: var(--surface) !important; border-color: var(--line) !important;
    color: var(--ink) !important; border-radius: 10px;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] input {color: var(--ink) !important;}
div[data-baseweb="select"] svg {fill: var(--muted) !important;}
div[data-baseweb="popover"] ul {background: var(--surface) !important;}
div[data-baseweb="popover"] li {color: var(--ink) !important;}
div[data-baseweb="popover"] li:hover {background: var(--surface-2) !important;}
div[data-baseweb="input"], div[data-baseweb="base-input"] {background: var(--surface) !important;}
div[data-baseweb="input"] input {color: var(--ink) !important;}
div[data-baseweb="input"] button {background: var(--surface-2) !important; color: var(--ink) !important;}
div[data-testid="stSlider"] {color: var(--ink);}
div[data-testid="stSlider"] [role="slider"] {
    background: var(--brand-2) !important; border-color: var(--surface) !important;
}
div[data-testid="stRadio"] label, div[data-testid="stCheckbox"] label {color: var(--ink) !important;}

.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid var(--line);}
.stTabs [data-baseweb="tab"] {
    padding: 8px 14px; color: var(--muted); font-weight: 650; border-radius: 10px 10px 0 0;
}
.stTabs [aria-selected="true"] {
    color: var(--ink); background: var(--surface);
    border: 1px solid var(--line); border-bottom-color: var(--surface);
}
div.stButton > button, div.stDownloadButton > button {
    border-radius: 10px; border: 1px solid var(--line);
    background: var(--surface); color: var(--ink); font-weight: 600;
}
div.stButton > button p, div.stDownloadButton > button p {color: inherit !important;}
div.stButton > button[kind="primary"] {
    background: var(--brand-2); border-color: var(--brand-2); color: #ffffff;
}
div[data-testid="stFileUploader"] {
    padding: 10px 12px; background: var(--surface);
    border: 1px dashed var(--line); border-radius: 12px;
}
div[data-testid="stFileUploader"] * {color: var(--ink);}
div[data-testid="stFileUploader"] section {
    background: var(--surface-2) !important; border-color: var(--line) !important;
}
div[data-testid="stExpander"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary p {
    color: var(--ink) !important;
}
div[data-testid="stExpander"] summary svg {fill: var(--ink) !important;}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
}
div[data-testid="stImage"] img {
    border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow-soft);
}

@media (max-width: 700px) {
    .block-container {padding: 0.75rem 1rem 2rem;}
    .st-key-topnav {padding: 8px 10px !important;}
    .brand-badge {height: 52px; padding: 4px 8px;}
    .brand-badge .logo {height: 40px; max-width: 150px;}
    div.st-key-theme_toggle button {height: 52px !important; min-height: 52px !important;}
    .brand-name {font-size: .95rem;}
    .brand-sub {font-size: .72rem;}
    .hero {padding: 20px; border-radius: 15px;}
}
"""

_DARK_CSS = """
html {color-scheme: dark;}
.stApp div[data-testid="stDataFrame"] canvas {filter: invert(0.92) hue-rotate(180deg);}
.stApp div[data-testid="stArrowVegaLiteChart"] canvas,
.stApp div[data-testid="stVegaLiteChart"] canvas {filter: invert(0.92) hue-rotate(180deg);}
"""


def get_theme_mode() -> str:
    mode = st.session_state.get("theme_mode")
    return "dark" if mode == "dark" else "light"


def _tokens_css(theme: str) -> str:
    palette = _TOKENS.get(theme, _TOKENS["light"])
    body = ";".join(f"{key}:{value}" for key, value in palette.items())
    return f":root{{{body};}}"


def inject_theme() -> None:
    theme = get_theme_mode()
    extra = _DARK_CSS if theme == "dark" else ""
    st.markdown(f"<style>{_tokens_css(theme)}{CSS}{extra}</style>", unsafe_allow_html=True)


def _logo_html(root: Path) -> str:
    for candidate in (root / "assests" / "logo_fstm.png", root / "assets" / "logo_fstm.png"):
        if candidate.exists():
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f'<img class="logo" alt="FSTM" src="data:image/png;base64,{b64}">'
    return '<span class="brand-name">FSTM</span>'


def render_navbar(root: Path) -> None:
    dark = get_theme_mode() == "dark"
    label = "☀️ Mode clair" if dark else "🌙 Mode sombre"
    with st.container(key="topnav"):
        left, right = st.columns([1, 0.26], vertical_alignment="center")
        left.markdown(
            f'<div class="nav-brand">'
            f'<div class="brand-badge">{_logo_html(root)}</div>'
            f'<div class="brand-copy">'
            f'<span class="brand-name">Smart Parking</span>'
            f'<span class="brand-sub">PKLot AI · FSTM</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        with right:
            if st.button(
                label,
                key="theme_toggle",
                width="stretch",
                help="Basculer entre le thème clair et le thème sombre",
            ):
                st.session_state["theme_mode"] = "light" if dark else "dark"
                st.rerun()


def render_brand_header(root: Path) -> None:
    render_navbar(root)


def render_hero(root: Path, title: str, subtitle: str, eyebrow: str = "Smart Parking · PKLot ML/DL") -> None:
    st.markdown(
        f'<header class="hero">'
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</header>',
        unsafe_allow_html=True,
    )


def render_kpi(label: str, value: str | int, color: str, sublabel: str = "") -> str:
    sub_html = f'<div class="s">{sublabel}</div>' if sublabel else ""
    return (
        f'<div class="kpi" style="--c:{color}">'
        f'<div class="v">{value}</div>'
        f'<div class="l">{label}</div>'
        f'{sub_html}</div>'
    )


def render_meta_pills(items: list[str]) -> None:
    pills = "".join(f'<span class="meta-pill">{text}</span>' for text in items if text)
    if pills:
        st.markdown(f'<div class="meta-bar">{pills}</div>', unsafe_allow_html=True)
