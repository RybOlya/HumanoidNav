"""Render formula markup (``x_{i}``, ``\\frac{a}{b}``, ``\\sum_{lo}^{hi}{body}``) to a PNG at 14 pt."""

import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})
DPI = 600
CACHE = Path(__file__).resolve().parent / "formulas" / "auto"

_SYM = {"·": r"\cdot ", "−": "-", "…": r"\ldots ", "‖": r"\Vert ", "×": r"\times ", "≤": r"\leq ", "≥": r"\geq ",
        "%": r"\%", "θ": r"\theta ", "γ": r"\gamma ", "ρ": r"\rho ", "ε": r"\varepsilon ", "π": r"\pi ",
        "ψ": r"\psi ", "φ": r"\varphi ", "κ": r"\kappa ", "Δ": r"\Delta ", "ω": r"\omega ", "λ": r"\lambda ",
        "—": r"\ \mathrm{—}\ ", "⁻": "^-", "³": "^3", "∑": r"\sum "}
_L = r"[^\W\d_α-ωΑ-Ω]"
_TOKEN = re.compile(r"\\(?:frac|sum)|" + _L + "{2,}(?: " + _L + "{2,})*|\d[\d  ]*(?:,\d+)?|.", re.S)


def to_mathtext(s):
    out = []
    for m in _TOKEN.finditer(s):
        t = m.group()
        nxt = s[m.end():m.end() + 1]
        if t == "\\frac":
            out.append(r"\dfrac")
        elif t == "\\sum":
            out.append(r"\sum")
        elif t == "ij":
            out.append("ij")
        elif re.fullmatch(_L + "{2,}(?: " + _L + "{2,})*", t) and nxt not in ("_", "^"):
            out.append(r"\mathrm{" + t.replace(" ", r"\ ") + "}")
        elif re.fullmatch(_L + "{2,}", t):
            out.append(t[:-1] + "{" + t[-1] + "}")
        elif t[0].isdigit():
            num = t.rstrip(" ")
            out.append(num.replace(" ", r"\,").replace(" ", r"\,").replace(",", "{,}"))
            rest = s[m.start() + len(num):].lstrip(" ")
            if len(t) > len(num) and rest[:1].isalpha():
                out.append(r"\ ")
        elif t == "ij":
            out.append("ij")
        elif len(t) == 1 and "а" <= t <= "я" or t in "іїєґ" and len(t) == 1:
            out.append(r"\mathrm{" + t + "}")
        elif t == " ":
            prev = s[m.start() - 1:m.start()]
            if prev.isalnum() and (nxt.isalnum() or nxt in "(\\"):
                out.append(r"\ ")
        elif t in (",", ";"):
            out.append(t + r"\ ")
        elif t in _SYM:
            out.append(_SYM[t])
        else:
            out.append(t)
    return "".join(out)


def render(markup):
    """Return the PNG path and its width in inches at 14 pt."""
    tex = "$" + to_mathtext(markup) + "$"
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.md5(tex.encode()).hexdigest()[:16] + ".png")
    if not path.exists():
        fig = plt.figure()
        fig.text(0, 0, tex, fontsize=14)
        fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.01, transparent=False)
        plt.close(fig)
    from PIL import Image
    with Image.open(path) as im:
        return path, im.width / DPI
