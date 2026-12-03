"""Small formula markup to Office Math (OMML).

Markup: ``x_{i}`` / ``x^{2}`` / ``x_{i}^{0}`` (a single character or a ``{group}`` as base),
``\\frac{a}{b}``, ``\\sum_{lo}^{hi}{body}``, ``{...}`` grouping. Words of two or more letters
(function names, subscripts like ``сп``, units) are upright; single letters are italic.
"""

import re
from xml.sax.saxutils import escape

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_FONT = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="28"/></w:rPr>'


def _run(text, upright):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    return f'<m:r>{sty}{_FONT}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def _group(s, i):
    """Return (content, next index) of the {...} group starting at s[i] == '{'."""
    depth, j = 0, i
    while True:
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def _arg(s, i):
    if i < len(s) and s[i] == "{":
        return _group(s, i)
    return s[i], i + 1


_WORD = re.compile(r"[^\W\d_]{2,}(?: [^\W\d_]{2,})*")
_NUM = re.compile(r"\d[\d  ]*(?:,\d+)?")


def _atoms(s):
    """Split markup into (omml, can_take_scripts) atoms."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if s.startswith("\\frac", i):
            a, i = _group(s, i + 5)
            b, i = _group(s, i)
            out.append((f"<m:f><m:num>{conv(a)}</m:num><m:den>{conv(b)}</m:den></m:f>", False))
        elif s.startswith("\\sum", i):
            i += 4
            lo = hi = ""
            while i < len(s) and s[i] in "_^":
                k = s[i]
                v, i = _arg(s, i + 1)
                lo, hi = (v, hi) if k == "_" else (lo, v)
            body, i = _group(s, i)
            out.append(('<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
                        f"<m:sub>{conv(lo)}</m:sub><m:sup>{conv(hi)}</m:sup><m:e>{conv(body)}</m:e></m:nary>", False))
        elif c == "{":
            g, i = _group(s, i)
            out.append((conv(g), True))
        elif c in "_^" and out:
            base, _ = out.pop()
            sub = sup = None
            while i < len(s) and s[i] in "_^":
                k = s[i]
                v, i = _arg(s, i + 1)
                if k == "_":
                    sub = v
                else:
                    sup = v
            if sub is not None and sup is not None:
                out.append((f"<m:sSubSup><m:e>{base}</m:e><m:sub>{conv(sub)}</m:sub>"
                            f"<m:sup>{conv(sup)}</m:sup></m:sSubSup>", False))
            elif sub is not None:
                out.append((f"<m:sSub><m:e>{base}</m:e><m:sub>{conv(sub)}</m:sub></m:sSub>", False))
            else:
                out.append((f"<m:sSup><m:e>{base}</m:e><m:sup>{conv(sup)}</m:sup></m:sSup>", False))
        else:
            m = _WORD.match(s, i)
            if m and not (m.end() < len(s) and s[m.end()] in "_^"):
                out.append((_run(m.group(), True), True))
                i = m.end()
                continue
            m = _NUM.match(s, i)
            if m:
                num = m.group().rstrip(" ").replace(" ", "\u2009")
                out.append((_run(num, True), True))
                i += len(m.group().rstrip(" "))
                continue
            if c == " ":
                i += 1
                prev_ok = out and not out[-1][0].endswith(">" + "</m:r>") and re.search(r"[\w)]</m:t></m:r>$", out[-1][0])
                if prev_ok and i < len(s) and (s[i].isalnum() or s[i] in "(\\"):
                    out.append((_run("\u00a0", True), False))
                continue
            if c in "=+−·≤≥<>" and i > 0 and s[i - 1] == " ":
                out.append((_run("\u2005" + c + "\u2005", True), False))
            else:
                out.append((_run(c, not (c.isalpha())), True))
            i += 1
    return out


def conv(s):
    return "".join(a for a, _ in _atoms(s))


def omath(s):
    return f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{conv(s)}</m:oMath>'
