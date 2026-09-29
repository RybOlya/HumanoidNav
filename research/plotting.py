"""Thesis figure helpers: the shared style and PDF + PNG export.

    import sys; sys.path.insert(0, "research")
    from plotting import thesis_style, figsize, save_figure

    thesis_style()
    fig, ax = plt.subplots(figsize=figsize("single"))
    ...
    save_figure(fig, "research/warehouse/figures/success_vs_iteration")
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt

STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thesis.mplstyle")

# page widths in inches: single column of a two-column paper, full text width
WIDTHS = {"single": 3.5, "double": 7.16, "thesis": 6.3}


_EXTRA_FONT_DIRS = ("/usr/share/texmf/fonts/opentype/public/tex-gyre", "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre")


def thesis_style() -> None:
    from matplotlib import font_manager

    for d in _EXTRA_FONT_DIRS:
        if os.path.isdir(d):
            for f in font_manager.findSystemFonts(fontpaths=[d], fontext="otf"):
                if "texgyretermes" in os.path.basename(f):
                    font_manager.fontManager.addfont(f)
    plt.style.use(STYLE)


def figsize(width: str | float = "thesis", aspect: float = 0.62) -> tuple[float, float]:
    """(width, height) for a named or numeric width, height = width * aspect."""
    w = WIDTHS[width] if isinstance(width, str) else float(width)
    return w, w * aspect


def save_figure(fig, path_without_ext: str, formats: tuple[str, ...] = ("pdf", "png")) -> None:
    os.makedirs(os.path.dirname(path_without_ext) or ".", exist_ok=True)
    for ext in formats:
        fig.savefig(f"{path_without_ext}.{ext}")
