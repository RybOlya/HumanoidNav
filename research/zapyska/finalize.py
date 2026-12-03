"""Formatting required by the department guidelines (section 5 of «Методичні вказівки»).

prepare(d) runs inside build_zapyska.py before saving; layout.py then fills page-dependent parts.
"""

import copy
import re

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph

DROPPED_REF = 35
# Duplicate source merged into an earlier entry (numbers before renumbering).
MERGED_REFS = {46: 10}
TERMS = [
    (r"Допоміжна голова передбачає", "Допоміжний вихід передбачає"),
    (r"але ця голова є", "але цей вихід є"),
    (r"голову небезпек", "допоміжне передбачення зайнятості"),
    (r"бар’єрний член", "бар’єрну складову"),
    (r"читається і політикою, і фільтром", "читається і стратегією, і обмеженням швидкості"),
    (r"кадра\b", "кадру"),
    (r"у системі курса", "у системі координат курсу"),
    (r"(?<!оптимізація )(?<!оптимізації )(?<!оптимізацію )([Пп])олітик(а|и|у|ою|і|ами|ах|ам|)\b",
     lambda m: ("С" if m.group(1) == "П" else "с") + "тратегі"
     + {"а": "я", "и": "ї", "у": "ю", "ою": "єю", "і": "ї", "ами": "ями", "ах": "ях", "ам": "ям", "": "й"}[m.group(2)]),
    (r"\b([Хх])од(а|и|у|ою|і)\b", lambda m: m.group(1) + "одьб" + {"а": "а", "и": "и", "у": "у", "ою": "ою", "і": "і"}[m.group(2)]),
]
TOC_PLACEHOLDER = "000"
CONT_PREFIX = "Продовження табл. "
# Letters the guidelines forbid for appendices: Г, Є, І, Ї, Й, О, Ч, Ь.
APPENDIX_LETTERS = {"Г": "Д"}


def _sub_runs(paragraphs, pattern, repl):
    for p in paragraphs:
        for r in p.runs:
            if r.text and re.search(pattern, r.text):
                r.text = re.sub(pattern, repl, r.text)


def _all_paragraphs(d, start_el=None):
    """Body paragraphs (and table-cell paragraphs) from start_el onward."""
    body = d.element.body
    started = start_el is None
    for el in body.iterchildren():
        if el is start_el:
            started = True
        if not started:
            continue
        if el.tag == qn("w:p"):
            yield Paragraph(el, d._body)
        elif el.tag == qn("w:tbl"):
            for p_el in el.iter(qn("w:p")):
                yield Paragraph(p_el, d._body)


def _heading(d, text):
    return next(p for p in d.paragraphs if p.style.name == "Heading 1" and p.text.strip() == text)


def _renumber_refs(d, body_start):
    """Drop the uncited source and shift later numbers; the annotation keeps its own list."""
    listed = [p for p in _all_paragraphs(d, body_start._p) if re.match(r"\[\d+\] ", p.text)]
    last = max(int(re.match(r"\[(\d+)\]", p.text).group(1)) for p in listed)
    gone = {DROPPED_REF, *MERGED_REFS}
    for ref in [p for p in listed if int(re.match(r"\[(\d+)\]", p.text).group(1)) in gone]:
        ref._p.getparent().remove(ref._p)

    def new(k):
        k = MERGED_REFS.get(k, k)
        return k - sum(g < k for g in gone)

    def shift(m):
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if not nums or max(nums) > last:
            return m.group(0)
        if re.search(r"[–-]", m.group(1)):
            return "[" + re.sub(r"\d+", lambda n: str(new(int(n.group()))), m.group(1)) + "]"
        out = list(dict.fromkeys(new(k) for k in nums))
        return "[" + "; ".join(map(str, out)) + "]"

    pat = r"\[(\d+(?:\s*[;,–-]\s*\d+)*)\]"
    for p in _all_paragraphs(d, body_start._p):
        for r in p.runs:
            if "[" in r.text:
                r.text = re.sub(pat, shift, r.text)
    _sub_runs(_all_paragraphs(d, body_start._p), r"посиланнями \[1\]–\[\d+\]", f"посиланнями [1]–[{new(last)}]")


def _links(d, body_start):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    url_re = re.compile(r"https?://[^\s)]+[^\s).,;]")
    for p in _all_paragraphs(d, body_start._p):
        if not re.match(r"\[\d+\] ", p.text):
            continue
        for r in list(p.runs):
            m = url_re.search(r.text or "")
            if not m:
                continue
            before, url, after = r.text[:m.start()], m.group(), r.text[m.end():]
            r.text = before
            tail = copy.deepcopy(r._r)
            r._r.addnext(tail)
            tail.find(qn("w:t")).text = after
            tail.find(qn("w:t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
            u = copy.deepcopy(r._r)
            u.find(qn("w:t")).text = url
            from docx.shared import RGBColor
            from docx.text.run import Run
            ur = Run(u, p)
            ur.font.underline = True
            ur.font.color.rgb = RGBColor(0, 0, 0)
            link.append(u)
            r._r.addnext(link)


def _terms(d):
    paras = [p for p in _all_paragraphs(d) if not re.match(r"\[\d+\] ", p.text)]
    for pat, repl in TERMS:
        _sub_runs(paras, pat, repl)


def _renumber_tables(d):
    """Sequential table numbers within each chapter (no letter suffixes)."""
    mapping, per_chapter = {}, {}
    for p in d.paragraphs:
        m = re.fullmatch(r"Таблиця (\d+)\.(\d+[а-я]?)", p.text.strip())
        if m:
            ch = m.group(1)
            per_chapter[ch] = per_chapter.get(ch, 0) + 1
            mapping[f"{ch}.{m.group(2)}"] = f"{ch}.{per_chapter[ch]}"
    pat = r"(Таблиця |табл\. )(\d+\.\d+[а-я]?)(?![\d])"
    _sub_runs(_all_paragraphs(d), pat, lambda m: m.group(1) + mapping.get(m.group(2), m.group(2)))
    return mapping


def _appendix_letters(d):
    for old, new in APPENDIX_LETTERS.items():
        _sub_runs(_all_paragraphs(d), rf"(ДОДАТОК |[Дд]одат[а-яі]* |Таблиця |табл\. ){old}(?=[\s.,)]|$)",
                  lambda m: m.group(1) + new)


def _split_heading(p, first, second):
    r = p.runs[0]
    for extra in p.runs[1:]:
        extra._r.getparent().remove(extra._r)
    r.text = first
    r.add_break()
    r.add_text(second)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _headings(d):
    """«РОЗДІЛ 1» and «Додаток А» on their own line above the title. Returns TOC entries."""
    entries = []
    toc_start = False
    for p in d.paragraphs:
        name, text = p.style.name, p.text.strip()
        if name == "Heading 1" and text == "ЗМІСТ":
            toc_start = True
            continue
        if not toc_start or name not in ("Heading 1", "Heading 2") or not text:
            continue
        m = re.fullmatch(r"РОЗДІЛ (\d+)\. (.+)", text)
        a = re.fullmatch(r"ДОДАТОК ([А-Я])\. (.+)", text)
        if m:
            _split_heading(p, f"РОЗДІЛ {m.group(1)}", m.group(2))
        elif a:
            _split_heading(p, f"Додаток {a.group(1)}", a.group(2))
            text = f"Додаток {a.group(1)}. {a.group(2)}"
        entries.append((name, text, p))
    return entries


def _fld(kind):
    el = OxmlElement("w:fldChar")
    el.set(qn("w:fldCharType"), kind)
    r = OxmlElement("w:r")
    r.append(el)
    return r


def _instr(text):
    r = OxmlElement("w:r")
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    return r


def _toc(d, entries, t_h1, t_h2):
    """Word TOC field whose cached result layout.py fills with page numbers."""
    head = _heading(d, "ЗМІСТ")
    intro = _heading(d, "ВСТУП")
    el = head._p.getnext()
    while el is not intro._p:
        nxt = el.getnext()
        el.getparent().remove(el)
        el = nxt
    made = []
    for name, text, _ in entries:
        tpl = t_h1 if name == "Heading 1" else t_h2
        p_el = copy.deepcopy(tpl)
        intro._p.addprevious(p_el)
        p = Paragraph(p_el, intro._parent)
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
        p.runs[0].text = f"{text}\t{TOC_PLACEHOLDER}"
        made.append(p)
    made[0]._p.insert(1 if made[0]._p.pPr is not None else 0, _fld("begin"))
    made[0]._p.insert(2 if made[0]._p.pPr is not None else 1, _instr(' TOC \\o "1-2" \\h \\z \\u '))
    made[0]._p.insert(3 if made[0]._p.pPr is not None else 2, _fld("separate"))
    made[-1]._p.append(_fld("end"))
    made[-1].paragraph_format.page_break_before = False
    intro.paragraph_format.page_break_before = True


def _tables(d):
    for tbl in d.tables:
        for i, row in enumerate(tbl.rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(OxmlElement("w:cantSplit"))
            if i == 0 and trPr.find(qn("w:tblHeader")) is None:
                trPr.append(OxmlElement("w:tblHeader"))
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.line_spacing = 1.0
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
                    for r in p.runs:
                        if r.font.name != "Courier New":
                            r.font.size = Pt(13)


def _page_numbers(d):
    """Arabic page number at the bottom right; none on the title page."""
    sec = d.sections[0]
    sec.different_first_page_header_footer = True
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.first_line_indent = Pt(0)
    for el in (_fld("begin"), _instr(" PAGE "), _fld("separate")):
        p._p.append(el)
    r = p.add_run("1")
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    p._p.append(_fld("end"))


def prepare(d, t_toc_h1, t_toc_h2):
    body_start = _heading(d, "ВСТУП")
    _renumber_refs(d, body_start)
    _terms(d)
    _links(d, body_start)
    mapping = _renumber_tables(d)
    _appendix_letters(d)
    entries = _headings(d)
    _toc(d, entries, t_toc_h1, t_toc_h2)
    _tables(d)
    _page_numbers(d)
    return {k: v for k, v in mapping.items() if k != v}
