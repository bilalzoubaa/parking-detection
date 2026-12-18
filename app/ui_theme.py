"""Clean, modern UI theme and reusable components for the Smart Parking app."""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.stApp {background: #f4f7fb; color: #1d2c3b;}
.block-container {padding: 1.6rem 2.2rem 2.8rem; max-width: 1440px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {
    display: grid;
    grid-template-columns: 168px minmax(0, 1fr);
    align-items: center;
    gap: 24px;
    padding: 20px 28px;
    margin-bottom: 20px;
    color: #fff;
    background: linear-gradient(115deg, #0f2942 0%, #173d61 60%, #1f5a86 100%);
    border: 1px solid rgba(255,255,255,.14);
    border-radius: 18px;
    box-shadow: 0 10px 28px rgba(16,43,70,.14);
}
.hero-brand {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 168px;
    min-height: 92px;
    padding: 10px 12px;
    background: #fff;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,.12);
}
.hero .logo {display: block; width: 100%; max-height: 72px; object-fit: contain;}
.hero-copy .eyebrow {
    margin-bottom: 6px;
    color: #b9d8f1;
    font-size: .74rem;
    font-weight: 700;
    letter-spacing: .12em;
    text-transform: uppercase;
}
.hero h1 {margin: 0; color: #fff; font-size: clamp(1.55rem, 2.7vw, 2.15rem); font-weight: 750;}
.hero p {max-width: 820px; margin: 7px 0 0; color: #d7e6f3; font-size: .96rem; line-height: 1.55;}
.kpi {
    position: relative;
    min-height: 102px;
    padding: 16px 18px 16px 22px;
    background: #fff;
    border: 1px solid #e5ebf2;
    border-radius: 14px;
    box-shadow: 0 4px 14px rgba(24,49,75,.05);
}
.kpi::before {
    position: absolute;
    top: 15px;
    bottom: 15px;
    left: 0;
    width: 4px;
    background: var(--c);
    border-radius: 0 4px 4px 0;
    content: "";
}
.kpi .v {font-size: 1.9rem; font-weight: 750; color: var(--c); line-height: 1.15;}
.kpi .l {margin-top: 4px; color: #5c6f82; font-size: .88rem; font-weight: 500;}
.kpi .s {margin-top: 3px; color: #8394a5; font-size: .78rem;}
.chip {
    display: inline-block;
    margin: 0 8px 10px 0;
    padding: 4px 12px;
    border-radius: 999px;
    color: #fff;
    font-size: .8rem;
    font-weight: 650;
}
.meta-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 8px 0 14px;
}
.meta-pill {
    display: inline-block;
    padding: 4px 11px;
    background: #e9f0f7;
    color: #1f3b57;
    border: 1px solid #d5e1ed;
    border-radius: 999px;
    font-size: .8rem;
    font-weight: 600;
}
.panel-title {margin: 6px 0 8px; color: #23384d; font-size: 1rem; font-weight: 700;}
div[data-testid="stImage"] img {
    border: 1px solid #e5ebf2;
    border-radius: 14px;
    box-shadow: 0 5px 18px rgba(24,49,75,.08);
}
div[data-testid="stFileUploader"] {
    padding: 10px 12px;
    background: #fff;
    border: 1px dashed #c2d0df;
    border-radius: 12px;
}
section[data-testid="stSidebar"] {
    background: #eef3f8;
    border-right: 1px solid #e1e8f0;
}
@media (max-width: 720px) {
    .block-container {padding: 1rem 1rem 2rem;}
    .hero {grid-template-columns: 1fr; gap: 14px; padding: 18px;}
    .hero-brand {width: 150px; min-height: 76px;}
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _logo_html(root: Path) -> str:
    for candidate in (root / "assests" / "logo_fstm.png", root / "assets" / "logo_fstm.png"):
        if candidate.exists():
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f'<img class="logo" alt="Logo" src="data:image/png;base64,{b64}">'
    return '<span style="color:#102b46;font-weight:800;font-size:1.15rem;">PKLot AI</span>'


def render_hero(root: Path, title: str, subtitle: str, eyebrow: str = "Smart Parking · PKLot ML/DL") -> None:
    st.markdown(
        f'<header class="hero">'
        f'<div class="hero-brand">{_logo_html(root)}</div>'
        f'<div class="hero-copy">'
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div></header>',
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
