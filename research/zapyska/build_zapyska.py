"""Build the thesis explanatory note (.docx) from the draft plus chapters 2-5.

Run: /tmp/dv/bin/python research/zapyska/build_zapyska.py
"""

import copy
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from finalize import prepare
from scripts_util import fill_runs
from content import APPENDICES, BODY, CALENDAR, CH1_INSERTS, NEW_REFS, REMOVED, UPDATES
from content_ch4 import INTRO_EXTRA

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SRC = ROOT / "magisterska_pochatok_oglyad.docx"
OUT = ROOT / "zapyska" / "poyasnyuvalna_zapyska_rybenchuk.docx"

d = docx.Document(SRC)
P = list(d.paragraphs)

T_BODY = P[119]
T_H1 = P[146]
T_H2 = P[147]
T_TAB_NO = P[183]
T_TAB_TITLE = P[184]
T_TOC = P[92]
T_TOC_H1 = P[91]
T_REF = P[199]
T_BOLD = P[139]
TABLE_STYLE = d.tables[-1].style
TOC_TPL = (copy.deepcopy(T_TOC_H1._p), copy.deepcopy(T_TOC._p))


def _png_w(path):
    import struct
    return struct.unpack('>I', open(path, 'rb').read(24)[16:20])[0]


def set_text(p, text):
    runs = p.runs
    if not runs:
        p.add_run("")
        runs = p.runs
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    fill_runs(runs[0], text)


def clone_before(template, anchor, text):
    el = copy.deepcopy(template._p)
    anchor._p.addprevious(el)
    p = docx.text.paragraph.Paragraph(el, anchor._parent)
    set_text(p, text)
    return p


def make_table(anchor, header, rows, widths=None):
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.style = TABLE_STYLE
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_i, row in enumerate([header] + rows):
        for c_i, val in enumerate(row):
            cell = t.rows[r_i].cells[c_i]
            cell.text = ""
            cell.paragraphs[0].paragraph_format.line_spacing = 1.0
            cell.paragraphs[0].paragraph_format.first_line_indent = 0
            run = cell.paragraphs[0].add_run("")
            run.font.size = Pt(12)
            run.font.name = "Times New Roman"
            run.bold = r_i == 0
            fill_runs(run, str(val))
    anchor._p.addprevious(t._tbl)


FORMULA_IMG = {
    "f_5_2.png": "З = \\sum_{i=1}^{N}{\\sum_{j=1}^{M}{n_{ij} t_{ij} C_{ij}}}",
    "f_5_3.png": "C_{ij} = \\frac{C_{ij}^{0} (1 + h)}{p}",
    "f_5_9.png": "П_{як} = \\sum_{i=1}^{n}{q_{i} a_{i}}",
    "f_5_14.png": "Е_{1п} = \\sum_{l=1}^{L}{n_{1} t_{1} c_{1}}",
    "f_5_20.png": "В_{еnpv} = \\sum_{t=0}^{T}{\\frac{В_{е}}{{(1 + R)}^{t}}}",
    "f_5_24.png": "ΔЕ_{екс} = \\sum_{t=1}^{T}{Е_{кс} {(1 + R)}^{T − t}}",
}


def emit(items, anchor):
    for kind, *args in items:
        if kind == "h1":
            p = clone_before(T_H1, anchor, args[0])
            p.paragraph_format.page_break_before = True
        elif kind == "h2":
            clone_before(T_H2, anchor, args[0])
        elif kind == "p":
            clone_before(T_BODY, anchor, args[0])
        elif kind == "list":
            for item in args[0]:
                clone_before(T_BODY, anchor, "– " + item)
        elif kind == "olist":
            for i, item in enumerate(args[0], 1):
                clone_before(T_BODY, anchor, f"{i}. {item}")
        elif kind in ("formula", "formula_img"):
            from docx.shared import Inches
            from mathimg import render
            p = clone_before(T_BODY, anchor, "\t")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = 0
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(6)
            sec0 = d.sections[0]
            tw = sec0.page_width - sec0.left_margin - sec0.right_margin
            p.paragraph_format.tab_stops.add_tab_stop(tw // 2, WD_TAB_ALIGNMENT.CENTER)
            p.paragraph_format.tab_stops.add_tab_stop(tw, WD_TAB_ALIGNMENT.RIGHT)
            path, w_in = render(FORMULA_IMG.get(args[0], args[0]))
            p.runs[0].add_picture(str(path), width=Inches(min(w_in, tw / 914400 - 0.7)))
            if args[1]:
                p.add_run(f"\t({args[1]})")
        elif kind == "table":
            no, title, header, rows = args
            p = clone_before(T_TAB_NO, anchor, f"Таблиця {no}")
            for r in p.runs:
                r.italic = True
            p.paragraph_format.keep_with_next = True
            clone_before(T_TAB_TITLE, anchor, title).paragraph_format.keep_with_next = True
            make_table(anchor, header, rows)
            clone_before(T_BODY, anchor, "")
        elif kind == "bold":
            clone_before(T_BOLD, anchor, args[0])
        elif kind == "lead":
            p = clone_before(T_BODY, anchor, args[1])
            lead = copy.deepcopy(p.runs[0]._r)
            p.runs[0]._r.addprevious(lead)
            p.runs[0].text = args[0] + " "
            p.runs[0].bold = True
        elif kind == "fig":
            no, title, src = args
            path = REPO / src
            if path.is_file():
                p = clone_before(T_BODY, anchor, "")
                p.runs[0].add_picture(str(path), width=Cm(16))
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = True
            else:
                p = clone_before(T_BODY, anchor, f"[Місце для рисунка {no}. Файл: {src}]")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = 0
            p = clone_before(T_BODY, anchor, f"Рис. {no}. {title}")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = 0
        elif kind == "code":
            for line in args[0].splitlines():
                p = clone_before(T_BODY, anchor, line)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.first_line_indent = 0
                p.paragraph_format.line_spacing = 1.0
                for r in p.runs:
                    r.font.name = "Courier New"
                    r.font.size = Pt(10)
        else:
            raise ValueError(kind)


# 1. Paragraphs of the draft that described the state before the BEV memory.
for idx, text in UPDATES.items():
    set_text(P[idx], text)
# Task sheet: filled-in values underlined, as in the form of appendix B of the guidelines.
TASK_LABELS = {
    32: "Завідувачка кафедри КСА ",
    35: "на магістерську кваліфікаційну роботу студентки групи ",
    36: "",
    37: "1. Тема роботи: ",
    38: "2. Термін здачі студентом закінченої роботи ",
    39: "3. Вихідні відомості роботи. ",
    40: "4. Зміст розрахунково-пояснювальної записки. ",
    41: "5. Перелік графічного матеріалу. ",
    42: "6. Консультанти із розділів роботи. Економічна частина — ",
    43: "7. Дата видачі завдання ",
}
for idx, label in TASK_LABELS.items():
    p = P[idx]
    text = p.text
    assert text.startswith(label), (idx, text[:60])
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    p.runs[0].text = label
    v = p.add_run(text[len(label):])
    v.font.name, v.font.size = p.runs[0].font.name, p.runs[0].font.size
    v.underline = True

for idx in (31, 32, 33):
    P[idx].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    P[idx].paragraph_format.first_line_indent = 0

# Title page signature block: label, underlined name up to a tab stop, signature line.
TITLE_SIGN = {
    16: ("Студентки групи", "КНУО-21 Рибенчук О. М.", None),
    17: ("Керівник роботи", "д.т.н., проф. Наконечний А. Й.", "/_____________/"),
    18: ("Консультант", "к.е.н., доц. Грибик І. І.", "/_____________/"),
    19: ("Завідувачка кафедри", "КСА к.т.н. Лагун І. І.", "/_____________/"),
}
for idx, (label, name, sign) in TITLE_SIGN.items():
    p = P[idx]
    for r in p.runs:
        r._r.getparent().remove(r._r)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = 0
    pf.tab_stops.add_tab_stop(Cm(3.75))
    pf.tab_stops.add_tab_stop(Cm(12.5))
    p.add_run(label + ("\t" if len(label) < 17 else " "))
    v = p.add_run(name + ("\t" if sign else "___"))
    v.underline = True
    v.italic = idx == 16
    if sign:
        p.add_run(sign)
for idx in (16, 18):
    P[idx]._p.addnext(copy.deepcopy(P[15]._p))
for r in P[14].runs:
    r.italic = True
    r.underline = True
    r.bold = False
plan = d.tables[0]
plan.add_column(Cm(3))
for row, text in zip(plan.rows, ["Термін виконання етапів роботи"] + CALENDAR):
    row.cells[2].text = text
plan.rows[0].cells[3].text = "Примітки"
plan.autofit = False
for col, w in zip(plan.columns, (1.5, 7.0, 5.0, 3.5)):
    for c in col.cells:
        c.width = Cm(w)
for gc, w in zip(plan._tbl.tblGrid.findall(qn("w:gridCol")), (1.5, 7.0, 5.0, 3.5)):
    gc.set(qn("w:w"), str(int(w * 567)))
for c in plan.rows[0].cells[2:]:
    for r in c.paragraphs[0].runs:
        r.bold = True
for row in plan.rows:
    for c in row.cells[2:]:
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraphs[0].paragraph_format.first_line_indent = 0
for idx, items in CH1_INSERTS.items():
    emit(items, P[idx + 1])
last_row = d.tables[-1].rows[-1].cells
last_row[3].paragraphs[0].runs[0].text = (
    "нагорода за прохідний маршрут; вставлені перешкоди; явна пам’ять BEV і допоміжне передбачення зайнятості"
)
for r in last_row[3].paragraphs[0].runs[1:]:
    r.text = ""

# 2. Table of contents (manual, page numbers after layout).
toc = [
    ("h1", "ВСТУП"),
    ("h1", "РОЗДІЛ 1. Аналітичний огляд літературних та інших джерел"),
    ("h2", "1.1. Навігація крокуючого робота у приміщенні"),
    ("h2", "1.2. Навчання з підкріпленням та ієрархія керування"),
    ("h2", "1.3. Цифрові двійники на основі гауссового сплатингу"),
    ("h2", "1.4. Зображення, карти зайнятості та сліпа зона камери"),
    ("h2", "1.5. Навігація гуманоїда та обмеження безпеки"),
    ("h2", "1.6. Висновки"),
] + [(k, t) for k, t in ((it[0], it[1]) for it in BODY) if k in ("h1", "h2")] + [
    ("h1", "СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ"),
] + [(k, t) for k, t in ((it[0], it[1]) for it in APPENDICES) if k == "h1"]
ABBR = [
    ("AMR", "Autonomous Mobile Robot", "автономна мобільна платформа"),
    ("BEV", "Bird’s-Eye View", "вигляд зверху; карта пам’яті сліпої зони, вирівняна за рухом робота"),
    ("DINO", "self-DIstillation with NO labels", "самонавчальна візуальна модель; DINOv2, DINOv3 — її версії"),
    ("GPU", "Graphics Processing Unit", "графічний процесор"),
    ("MLP", "Multi-Layer Perceptron", "багатошаровий перцептрон"),
    ("Nav2", "Navigation 2", "стек навігації для ROS 2, класичний аналог у розділі 5"),
    ("PPO", "Proximal Policy Optimization", "проксимальна оптимізація політики"),
    ("RGB", "Red Green Blue", "кольорове зображення камери"),
    ("RL", "Reinforcement Learning", "навчання з підкріпленням"),
    ("ROS 2", "Robot Operating System 2", "робототехнічна міжпроцесна платформа"),
    ("SLAM", "Simultaneous Localization and Mapping", "одночасна локалізація і побудова карти"),
    ("SONIC", "—", "регулятор ходьби всього тіла для Unitree G1"),
    ("SPL", "Success weighted by Path Length", "успіх, зважений довжиною шляху"),
    ("ViT", "Vision Transformer", "візуальний трансформер"),
    ("USD", "Universal Scene Description", "формат опису сцени (Isaac Sim)"),
    ("Сплат (гауссів сплатинг)", "3D Gaussian Splatting", "подання сцени набором тривимірних гауссових примітивів"),
]
abbr_h = copy.deepcopy(P[89]._p)
P[89]._p.addprevious(abbr_h)
ph = docx.text.paragraph.Paragraph(abbr_h, P[89]._parent)
set_text(ph, "ПЕРЕЛІК УМОВНИХ ПОЗНАЧЕНЬ, СКОРОЧЕНЬ І ТЕРМІНІВ")
for ab, en, uk in ABBR:
    q = clone_before(T_BODY, P[89], f"{ab} — ({en}) {uk}" if en != "—" else f"{ab} — {uk}")
    q.alignment = WD_ALIGN_PARAGRAPH.LEFT
    q.paragraph_format.first_line_indent = 0
    q.paragraph_format.line_spacing = 1.15
toc_anchor = P[117]
for kind, text in toc:
    clone_before(T_TOC_H1 if kind == "h1" else T_TOC, toc_anchor, text + "\t")
for p in P[90:117]:
    p._p.getparent().remove(p._p)
set_text(
    P[117],
    "Номери сторінок проставляють після остаточної верстки. У Word зміст можна замінити "
    "автоматичним: Посилання → Зміст (заголовки розділів мають стилі «Заголовок 1» і «Заголовок 2»).",
)

set_text(
    P[145],
    "Пояснювальна записка містить вступ, п’ять розділів, висновки, список використаних джерел і додатки. "
    "Перший розділ зіставляє літературу. Другий формулює задачу, вхідні та вихідні дані. Третій "
    "обґрунтовує метод навчання, двійник, пам’ять і нагороду. Четвертий описує реалізацію і результати "
    "чотирма кроками, кожен з яких усуває головне обмеження попереднього. П’ятий містить економічне "
    "обґрунтування.",
)
emit(INTRO_EXTRA, P[146])

# 3. Chapters 2-5 and conclusions before the reference list.
refs_heading = P[197]
emit(BODY, refs_heading)

# 4. Reference list: new sources after [35], then appendices.
P[198]._p.getparent().remove(P[198]._p)
last_ref = [p for p in d.paragraphs if p.text.startswith("[35]")][0]
tail = d.add_paragraph()
last_ref._p.addnext(tail._p)
for ref in NEW_REFS:
    clone_before(T_REF, tail, ref)
emit(APPENDICES, tail)
tail._p.getparent().remove(tail._p)

for idx in REMOVED:
    P[idx]._p.getparent().remove(P[idx]._p)

renamed = prepare(d, *TOC_TPL)
print('renumbered tables:', renamed)

OUT.parent.mkdir(exist_ok=True)
d.save(OUT)
print(OUT)
