"""Subscript / superscript markup: ``К_{1}``, ``x^{2}`` become real sub/superscript runs in python-docx."""

import copy
import re

_TOK = re.compile(r"_\{([^}]*)\}|\^\{([^}]*)\}")


def parse(text: str):
    out, pos = [], 0
    for m in _TOK.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], None))
        out.append((m.group(1), "sub") if m.group(1) is not None else (m.group(2), "sup"))
        pos = m.end()
    if pos < len(text) or not out:
        out.append((text[pos:], None))
    return out


def _mode(run, mode):
    if mode == "sub":
        run.font.subscript = True
    elif mode == "sup":
        run.font.superscript = True
    else:
        run.font.subscript = None


def fill_runs(base, text):
    """Put ``text`` into ``base`` (a run) and extra copies of it after it; returns the runs."""
    import docx.text.run

    segs = parse(text)
    base.text = segs[0][0]
    _mode(base, segs[0][1])
    runs, prev = [base], base._r
    for txt, mode in segs[1:]:
        el = copy.deepcopy(base._r)
        prev.addnext(el)
        r = docx.text.run.Run(el, base._parent)
        r.text = txt
        _mode(r, mode)
        runs.append(r)
        prev = el
    return runs
