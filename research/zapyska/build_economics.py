import os
"""Stand-alone economic part (docx) for the economics consultant.

Run: research/zapyska/.venv/bin/python research/zapyska/build_economics.py
"""

from pathlib import Path

import docx
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Cm, Pt

from content_econ import build_econ
from scripts_util import fill_runs

OUT = Path(__file__).resolve().parent / "ekonomichna_chastyna_rybenchuk.docx"
FONT = "Times New Roman"

d = docx.Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(1), Cm(2), Cm(2)

st = d.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(14)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def _png_w(path):
    import struct
    return struct.unpack('>I', open(path, 'rb').read(24)[16:20])[0]


def para(text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, indent=True, size=14, space=0, keep=False, spacing=1.5):
    p = d.add_paragraph()
    f = p.paragraph_format
    f.alignment = align
    f.line_spacing = spacing
    f.space_after = Pt(space)
    f.space_before = Pt(0)
    f.first_line_indent = Cm(1.25) if indent else Cm(0)
    f.keep_with_next = keep
    r = p.add_run("")
    r.bold, r.font.size, r.font.name = bold, Pt(size), FONT
    fill_runs(r, text)
    return p


def shade_borders(table):
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}")
        x.set(qn("w:val"), "single")
        x.set(qn("w:sz"), "4")
        x.set(qn("w:color"), "000000")
        b.append(x)
    pr.append(b)


def add_table(no, title, header, rows):
    para(f"Таблиця {no}", WD_ALIGN_PARAGRAPH.RIGHT, indent=False, keep=True, spacing=1.0)
    para(title, WD_ALIGN_PARAGRAPH.CENTER, indent=False, keep=True, spacing=1.0, space=4)
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    shade_borders(t)
    for r_i, row in enumerate([header] + rows):
        for c_i, val in enumerate(row):
            c = t.cell(r_i, c_i)
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if (r_i == 0 or c_i > 0 and len(str(val)) < 14) else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run("")
            r.font.size, r.font.name = Pt(12), FONT
            r.bold = r_i == 0 or str(row[0]).startswith("Разом")
            fill_runs(r, str(val))
    n = len(header)
    first = {2: 11.0, 3: 6.0, 4: 7.0}.get(n, 4.6)
    widths = [first] + [(17.0 - first) / (n - 1)] * (n - 1)
    if header[0].startswith("№"):
        w0 = 1.2 if n > 3 else 1.0
        rest = 17.0 - w0
        second = {3: 11.0, 4: 6.5, 5: 5.5, 6: 5.5}.get(n, 5.0)
        other = (rest - second) / (n - 2)
        widths = [w0, second] + [other] * (n - 2)
    t.autofit = False
    for col, w in zip(t.columns, widths):
        col.width = Cm(w)
    for row in t.rows:
        for c, w in zip(row.cells, widths):
            c.width = Cm(w)
    d.add_paragraph().paragraph_format.space_after = Pt(0)


def formula(text, no):
    p = d.add_paragraph()
    f = p.paragraph_format
    f.line_spacing = 1.5
    f.first_line_indent = Cm(0)
    f.alignment = WD_ALIGN_PARAGRAPH.LEFT
    f.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
    f.tab_stops.add_tab_stop(Cm(17), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("")
    r.font.size, r.font.name = Pt(14), FONT
    fill_runs(r, f"\t{text}\t({no})" if no else f"\t{text}")


def formula_img(fname, no):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "formulas", fname)
    w = _png_w(path)
    p = d.add_paragraph()
    f = p.paragraph_format
    f.line_spacing = 1.0
    f.space_before = f.space_after = Pt(4)
    f.first_line_indent = Cm(0)
    f.alignment = WD_ALIGN_PARAGRAPH.LEFT
    f.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
    f.tab_stops.add_tab_stop(Cm(17), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("\t")
    r.add_picture(path, width=Emu(w * 5200))
    r2 = p.add_run(f"\t({no})" if no else "")
    r2.font.size, r2.font.name = Pt(14), FONT


content, _ = build_econ(1, 2)
for item in content:
    kind, args = item[0], item[1:]
    if kind == "h1":
        para(args[0].upper(), WD_ALIGN_PARAGRAPH.CENTER, bold=True, indent=False, keep=True, space=8)
    elif kind == "h2":
        para(args[0], WD_ALIGN_PARAGRAPH.LEFT, bold=True, indent=True, keep=True, space=4)
    elif kind == "p":
        para(args[0])
    elif kind == "formula":
        formula(*args)
    elif kind == "formula_img":
        formula_img(*args)
    elif kind == "table":
        add_table(*args)

para("ЛІТЕРАТУРА", WD_ALIGN_PARAGRAPH.CENTER, bold=True, indent=False, keep=True, space=8)
REFS = [
    "[1] Macenski S., Martín F., White R., Ginés Clavero J. The Marathon 2: A Navigation System. IEEE/RSJ "
    "International Conference on Intelligent Robots and Systems (IROS). 2020. P. 2718–2725. "
    "DOI: 10.1109/IROS45743.2020.9341207.",
    "[2] Менеджмент організацій: Методичні вказівки до виконання економічної частини дипломних робіт з розробки "
    "програмного забезпечення для студентів інститутів ІКТА, ІТРЕ / Укл.: Ю. В. Войцеховська, Н. П. Любомудрова, "
    "А. А. Сергатюк. Львів: Видавництво НУ «Львівська політехніка», 2010. 17 с.",
]
for r in REFS:
    para(r, indent=False)

# page numbers
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), tag)
    else:
        e = OxmlElement("w:instrText")
        e.text = txt
    run._r.append(e)

d.save(OUT)
print(OUT)
