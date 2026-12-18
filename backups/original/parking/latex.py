"""Petits utilitaires pour exporter des tableaux au format LaTeX (booktabs) vers le rapport."""
from __future__ import annotations

from pathlib import Path


def esc(s) -> str:
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def fmt(v, nd=3) -> str:
    if isinstance(v, float):
        return "--" if v != v else f"{v:.{nd}f}".replace(".", "{,}")
    return esc(v)


def latex_table(header: list[str], rows: list[list], colfmt: str | None = None, nd: int = 3,
                bold_best: dict[int, str] | None = None) -> str:
    """bold_best : {index_colonne: 'max'|'min'} -> met en gras la meilleure valeur de la colonne."""
    colfmt = colfmt or "l" + "c" * (len(header) - 1)
    best = {}
    for j, mode in (bold_best or {}).items():
        vals = [r[j] for r in rows if isinstance(r[j], (int, float))]
        if vals:
            best[j] = max(vals) if mode == "max" else min(vals)
    lines = [r"\begin{center}\small", r"\begin{tabular}{" + colfmt + "}", r"\toprule",
             " & ".join(r"\textbf{" + (h if "\\" in h else esc(h)) + "}" for h in header) + r" \\ \midrule"]
    for r in rows:
        cells = []
        for j, v in enumerate(r):
            c = fmt(v, nd)
            if j in best and isinstance(v, (int, float)) and v == best[j]:
                c = r"\textbf{" + c + "}"
            cells.append(c)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    return "\n".join(lines) + "\n"


def write(path: str | Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
