"""Build the journal manuscript for Physical-mathematical modelling
and information technologies.

The page matches the journal's author sheet (B5, the stated margins, no page
numbers). The wording follows a published article of the 2026 volume: Ukrainian
body, numbered APA references in alphabetical order, and an English title,
byline and abstract at the end.
"""

import math
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt
from PIL import Image, ImageDraw, ImageFont

HERE = Path("/home/orybe/HumanoidNav/article")
DOCX = HERE / "rybenchuk_epizodni_dani.docx"
FIG = HERE / "fig1.png"

MATH = re.compile(r"\{([^{}]+)\}")
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def set_font(run, name, size, bold=False, italic=False):
    run.bold = bold
    run.italic = italic
    run.font.name = name
    run.font.size = Pt(size)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), name)


def _run(paragraph, text, name, size, bold=False, italic=False):
    run = paragraph.add_run(text)
    set_font(run, name, size, bold, italic)
    return run


def add_runs(paragraph, text, name="Times New Roman", size=11, bold=False, italic=False):
    pos = 0
    for match in MATH.finditer(text):
        if match.start() > pos:
            _run(paragraph, text[pos : match.start()], name, size, bold, italic)
        token = match.group(1)
        base, _, sub = token.partition("_")
        _run(paragraph, base, "Times New Roman", size, italic=True)
        if sub:
            sub_run = _run(paragraph, sub, "Times New Roman", max(size - 3, 8), italic=True)
            sub_run.font.subscript = True
        pos = match.end()
    if pos < len(text):
        _run(paragraph, text[pos:], name, size, bold, italic)


def tighten(paragraph, before=0, after=0, first=0, align="justify", line=1.0):
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = line
    fmt.line_spacing_rule = WD_LINE_SPACING.SINGLE
    fmt.first_line_indent = Cm(first)
    fmt.left_indent = Cm(0)
    paragraph.alignment = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }[align]


def blank(doc, size=11, name="Times New Roman"):
    paragraph = doc.add_paragraph()
    tighten(paragraph, align="left")
    _run(paragraph, "\u00a0", name, size)


def keep_with_next(paragraph):
    paragraph._p.get_or_add_pPr().append(OxmlElement("w:keepNext"))


def body(doc, text, keep_next=False):
    paragraph = doc.add_paragraph()
    tighten(paragraph, first=1)
    add_runs(paragraph, text)
    if keep_next:
        keep_with_next(paragraph)
    return paragraph


def lead_in(doc, label, text, before=0, keep_next=False):
    paragraph = doc.add_paragraph()
    tighten(paragraph, before=before)
    _run(paragraph, label, "Times New Roman", 11, bold=True)
    add_runs(paragraph, text)
    if keep_next:
        keep_with_next(paragraph)
    return paragraph


def section(doc, title):
    paragraph = doc.add_paragraph()
    tighten(paragraph, before=12, after=6, align="left")
    _run(paragraph, title, "Times New Roman", 11, bold=True)
    keep_with_next(paragraph)


def mr(text, italic=True):
    sty = "i" if italic else "p"
    safe = text.replace("&", "&amp;").replace("<", "&lt;")
    return (
        f'<m:r><m:rPr><m:sty m:val="{sty}"/></m:rPr>'
        f'<m:t xml:space="preserve">{safe}</m:t></m:r>'
    )


def msub(base, sub):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def formula(doc, inner, number):
    paragraph = doc.add_paragraph()
    tighten(paragraph, align="left")
    paragraph.paragraph_format.left_indent = Cm(1)
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.tab_stops.add_tab_stop(Cm(13.6), WD_TAB_ALIGNMENT.RIGHT)
    xml = (
        f'<m:oMath xmlns:m="{M_NS}">'
        + inner
        + "</m:oMath>"
    )
    paragraph._p.append(parse_xml(xml))
    _run(paragraph, "\t", "Times New Roman", 11)
    _run(paragraph, f"({number})", "Times New Roman", 11)
    keep_with_next(paragraph)


def shade_header(cell):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F2F2F2")
    tc_pr.append(shd)


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tbl_pr.append(borders)


def cell_text(cell, text, bold=False, center=False):
    paragraph = cell.paragraphs[0]
    paragraph.clear()
    tighten(paragraph, before=2, after=2, align="center" if center else "left")
    add_runs(paragraph, text, size=9, bold=bold)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


# Figure


def _font(size, bold=False):
    path = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )
    return ImageFont.truetype(path, size)


def _center_text(draw, box, lines, font, fill="#1a1a1a"):
    x0, y0, x1, y1 = box
    heights = []
    widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        widths.append(bbox[2] - bbox[0])
        heights.append(bbox[3] - bbox[1])
    gap = 6
    total = sum(heights) + gap * (len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2 - 2
    for line, width, height in zip(lines, widths, heights):
        draw.text((x0 + (x1 - x0 - width) / 2, y), line, font=font, fill=fill)
        y += height + gap


def _box(draw, box, lines, font):
    draw.rounded_rectangle(box, radius=14, fill="#F4F4F4", outline="#222222", width=2)
    _center_text(draw, box, lines, font)


def _arrow(draw, x1, y1, x2, y2, head=16):
    draw.line((x1, y1, x2, y2), fill="#222222", width=2)
    angle = math.atan2(y2 - y1, x2 - x1)
    left = angle + math.pi - 0.42
    right = angle + math.pi + 0.42
    draw.polygon(
        [
            (x2, y2),
            (x2 + head * math.cos(left), y2 + head * math.sin(left)),
            (x2 + head * math.cos(right), y2 + head * math.sin(right)),
        ],
        fill="#222222",
    )


def draw_figure(path):
    image = Image.new("RGB", (1880, 860), "white")
    draw = ImageDraw.Draw(image)
    label_font = _font(34, bold=True)
    box_font = _font(32)

    draw.text((24, 16), "Запис один раз", font=label_font, fill="#1a1a1a")

    pico = (24, 100, 230, 200)
    retarget = (290, 100, 620, 200)
    base = (720, 28, 1100, 128)
    upper = (720, 172, 1100, 292)
    model = (1200, 100, 1500, 200)
    isaac = (1600, 100, 1856, 200)
    clip = (1120, 390, 1580, 500)

    _box(draw, pico, ["PICO"], box_font)
    _box(draw, retarget, ["Ретаргетинг"], box_font)
    _box(draw, base, ["Рух бази"], box_font)
    _box(draw, upper, ["Верхня частина", "тіла"], box_font)
    _box(draw, model, ["Модель G1"], box_font)
    _box(draw, isaac, ["Isaac Sim"], box_font)
    _box(draw, clip, ["Записаний кліп"], box_font)

    _arrow(draw, pico[2], 150, retarget[0] - 2, 150)
    _arrow(draw, retarget[2], 130, base[0] - 2, 78)
    _arrow(draw, retarget[2], 170, upper[0] - 2, 222)
    _arrow(draw, base[2], 78, model[0] - 2, 130)
    _arrow(draw, upper[2], 222, model[0] - 2, 170)
    _arrow(draw, model[2] + 4, 138, isaac[0] - 2, 138)
    _arrow(draw, isaac[0] - 4, 168, model[2] + 2, 168)
    _arrow(draw, 1350, model[3], 1350, clip[1] - 2)

    draw.text((24, 540), "Новий вигляд, без нового запису", font=label_font, fill="#1a1a1a")

    look = (24, 620, 300, 750)
    replay = (360, 620, 660, 750)
    cameras = (720, 620, 1060, 750)
    same = (1120, 620, 1460, 750)
    lerobot = (1520, 620, 1856, 750)
    _box(draw, look, ["Вигляд λ"], box_font)
    _box(draw, replay, ["Відтворення"], box_font)
    _box(draw, cameras, ["Камери", "640×480"], box_font)
    _box(draw, same, ["Ті самі q, u"], box_font)
    _box(draw, lerobot, ["LeRobot"], box_font)

    _arrow(draw, look[2], 685, replay[0] - 2, 685)
    _arrow(draw, replay[2], 685, cameras[0] - 2, 685)
    _arrow(draw, cameras[2], 685, same[0] - 2, 685)
    _arrow(draw, same[2], 685, lerobot[0] - 2, 685)

    # The clip is copied into the episode; it is not rendered again.
    _arrow(draw, 1580, 445, 1700, 445)
    draw.line((1700, 445, 1700, 560), fill="#222222", width=2)
    draw.line((1700, 560, 1290, 560), fill="#222222", width=2)
    _arrow(draw, 1290, 560, 1290, same[1] - 2)
    draw.text((1712, 480), "копія", font=_font(28), fill="#1a1a1a")

    gray = image.convert("L")
    mask = gray.point(lambda pixel: 255 if pixel < 250 else 0)
    left, top, right, bottom = mask.getbbox()
    image = image.crop((max(0, left - 16), max(0, top - 12), min(image.width, right + 16), min(image.height, bottom + 16)))
    image.save(path, "PNG")
    image.convert("RGB").save(path.with_suffix(".jpg"), "JPEG", quality=92)
    image.save(path.with_suffix(".tif"), compression="tiff_lzw")


def build():
    draw_figure(FIG)
    doc = Document()
    section_pr = doc.sections[0]
    section_pr.page_width = Mm(176)
    section_pr.page_height = Mm(250)
    section_pr.top_margin = Mm(25)
    section_pr.bottom_margin = Mm(27)
    section_pr.left_margin = Mm(25)
    section_pr.right_margin = Mm(15)
    section_pr.header_distance = Mm(12)
    section_pr.footer_distance = Mm(12)
    section_pr.different_first_page_header_footer = False

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    r_pr = normal.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        r_fonts.set(qn(attr), "Times New Roman")

    if doc.paragraphs and not doc.paragraphs[0].text:
        doc.paragraphs[0]._element.getparent().remove(doc.paragraphs[0]._element)

    udc = doc.add_paragraph()
    tighten(udc, align="left")
    _run(udc, "УДК 004.896:621.865.8", "Arial", 11, bold=True)
    blank(doc, 11, "Arial")

    title = doc.add_paragraph()
    tighten(title, align="left")
    _run(
        title,
        "Рандомізація епізодного набору даних для людиноподібного робота з однієї записаної демонстрації",
        "Arial",
        13,
        bold=True,
    )
    for _ in range(3):
        blank(doc, 13, "Arial")

    author = doc.add_paragraph()
    tighten(author, align="left")
    _run(author, "Ольга Рибенчук", "Arial", 11)
    mark = _run(author, "1", "Arial", 11)
    mark.font.superscript = True

    aff = doc.add_paragraph()
    tighten(aff)
    num = _run(aff, "1", "Times New Roman", 8)
    num.font.superscript = True
    _run(
        aff,
        "студентка магістратури, Інститут комп’ютерних технологій, автоматики та метрології, "
        "Національний університет «Львівська політехніка», вул. Ст. Бандери, 28а, 79013, Львів, "
        "email: Olha.Rybenchuk.mKNUO.2025@lpnu.ua",
        "Times New Roman",
        8,
    )

    abstract = (
        "У статті запропоновано процедуру побудови епізодного набору даних для навчання "
        "керування людиноподібним роботом, за якої одну телекеровану демонстрацію перетворюють "
        "на кілька епізодів, відмінних за зображенням і тотожних за рухом, без повторного запису. "
        "Оператор у гарнітурі PICO у середовищі Isaac Sim переносить жорсткий предмет зі стільниці "
        "у відчинену шухляду моделі Unitree G1. Кліп зберігає лише вектор положень суглобів і вектор "
        "керування. Кадри камер до кліпу не входять: їх формують під час відтворення. Перше "
        "відтворення зберігає авторський вигляд сцени. Кожне наступне один раз обирає візуальну "
        "умову і утримує її до останнього кадру. До умови входять текстури стільниці, корпусу шафи, "
        "фронтів шухляд і тіла предмета, коефіцієнт яскравості, параметр шуму знімка, купольне "
        "освітлення, експозиція камери голови та видимість другорядних елементів сцени. Камери "
        "голови та лівого зап’ястя дають кадри розміром 640×480 пікселів. Положення суглобів і "
        "керування копіюють із кліпу, тому перенесення не виконують повторно. Кожне відтворення "
        "записують окремим епізодом у схемі LeRobot, яку використовує донавчання моделі GR00T. "
        "Однаковий склад стовпців симуляційного та реального епізодів означає, що розрив між "
        "симуляцією та реальністю не зводиться до формату файлу: залишаються відмінності зображення "
        "і фізичного контакту. Розширення розподілу зображень одного руху, тобто доменна "
        "рандомізація, робить подальший кадр реальної камери ще однією вибіркою розподілу, уже "
        "наявного в наборі. Зміна маси предмета змінює рух і вимагає нового кліпу. Для зміни "
        "лише вигляду новий кліп не потрібен."
    )
    abstract_p = doc.add_paragraph()
    tighten(abstract_p, before=12, after=12)
    abstract_p.paragraph_format.left_indent = Cm(1)
    abstract_p.paragraph_format.first_line_indent = Cm(0)
    add_runs(abstract_p, abstract, size=9, italic=True)

    keys = doc.add_paragraph()
    tighten(keys)
    keys.paragraph_format.left_indent = Cm(1)
    add_runs(
        keys,
        "Ключові слова: людиноподібний робот, епізодний набір даних, доменна рандомізація, "
        "телекерування, розрив між симуляцією та реальністю, LeRobot, GR00T.",
        size=11,
        italic=True,
    )
    blank(doc)

    lead_in(
        doc,
        "Вступ. ",
        "Політика керування, яка ставить зображенню камери у відповідність команду приводів, "
        "є чутливою до зміни пікселів за незмінного руху. Цю невідповідність називають розривом "
        "між симуляцією та реальністю (англ. sim-to-real gap). Доменна рандомізація (англ. domain "
        "randomization) зменшує її варіюванням рендерингу, так що кадр реальної камери стає ще "
        "однією вибіркою з розподілу навчальних зображень [4]. Практичним обмеженням є не вартість "
        "рендерингу, а необхідність щоразу повторно залучати оператора.",
    )
    body(
        doc,
        "Телекерування фізичним роботом фіксує кожну демонстрацію в реальному часі та за одного "
        "вигляду сцени [6]. Модель GR00T N1 описує нестачу таких демонстрацій пірамідою даних: "
        "в основі — відео людини, у середньому шарі — синтетична симуляція, на вершині — траєкторії "
        "реального робота [2]. У середньому шарі невелику кількість людських демонстрацій "
        "перетворюють і відтворюють так, що набір зростає новими рухами, а не лише новими "
        "зображеннями. У [2] наведено, що з малого демонстраційного набору за 11 годин отримано "
        "780 000 симуляційних траєкторій, близько 6 500 годин руху. Ці траєкторії розв’язують "
        "іншу задачу, ніж поставлена тут.",
    )
    body(
        doc,
        "У цій роботі зафіксований рух зберігають, а змінюють лише те, що бачать камери. Рядки "
        "складають у схемі бібліотеки LeRobot [1]. На кожному такті епізод містить стан, дію, кадр "
        "кожної камери та мовну інструкцію. Симуляція в Isaac Sim і запис реального робота "
        "використовують ті самі стовпці, і цю схему читає донавчання GR00T для цього робота. "
        "Сам формат розриву не закриває. Він знімає лише ту його частину, яка полягала б у відмінності файлів. "
        "Залишаються пікселі та контакт. Піксельну частину заповнюють з одного кліпу.",
    )
    body(
        doc,
        "Метою роботи є формалізація процедури, яка з однієї телекерованої демонстрації "
        "людиноподібного робота будує набір епізодів, тотожних за траєкторією суглобів і відмінних "
        "за візуальною умовою. Внесок полягає у відокремленні рандомізації вигляду від породження "
        "нових рухів: умову обирають один раз і утримують до кінця відтворення, а вектори стану "
        "та керування копіюють.",
    )

    section(doc, "1. Кліп одноразового запису")
    body(
        doc,
        "Оператор у гарнітурі PICO керує моделлю Unitree G1 у середовищі Isaac Sim [3, 5]. "
        "Відстежувані кисті та голову відображають на суглоби робота. Рух бази та верхньої частини "
        "тіла передають окремими каналами, тому команда ходьби не входить до команди руки. У "
        "другому, цілісному режимі одним каналом передають ноги, поперек і руки, а кисті залишають "
        "окремим каналом. Обидва режими записують той самий вектор суглобів і різні вектори "
        "керування, тому їхні епізоди не об’єднують в одному наборі.",
    )
    body(doc, "Протягом запису на такті {t} зберігають лише пару", keep_next=True)
    formula(
        doc,
        mr("C")
        + mr(" = (", False)
        + msub(mr("q"), mr("t"))
        + mr(", ", False)
        + msub(mr("u"), mr("t"))
        + mr("),  ", False)
        + mr("t")
        + mr(" = 1, …, ", False)
        + mr("T"),
        1,
    )
    body(
        doc,
        "де {q_t} — виміряний вектор суглобів розмірності 43: по шість компонент на кожну ногу, "
        "три на поперек, по сім на кожну руку та кожну кисть; {u_t} — вектор керування того режиму, "
        "в якому виконано запис; {T} — кількість тактів. У розділеному режимі {u_t} має 35 компонент: "
        "положення рук, кистей і попереку після кроку інтегрування рівнянь руху, висоту бази та "
        "команду бази, тобто поздовжню швидкість, поперечну швидкість і курс. У цілісному режимі "
        "{u_t} має 78 компонент: 64 описують рух тіла, решта задають цільові положення кистей. "
        "Камери до кліпу {C} не входять. Їх формують пізніше, і саме це відокремлює новий вигляд "
        "від нового запису.",
    )

    section(doc, "2. Візуальна умова без повторного запису")
    lead_in(
        doc,
        "2.1. Одна вибірка, утримана до останнього кадру. ",
        "Виглядом названо візуальну умову {λ}. Її обирають один раз і далі не змінюють, інакше "
        "епізод не відповідав би одній умові. Зображення на такті {t} задають рівністю",
        before=12,
        keep_next=True,
    )
    formula(
        doc,
        msub(mr("I"), mr("t"))
        + mr("(", False)
        + mr("λ")
        + mr(") = ", False)
        + mr("Render", False)
        + mr("(", False)
        + msub(mr("q"), mr("t"))
        + mr(", ", False)
        + mr("λ")
        + mr(")", False),
        2,
    )
    body(
        doc,
        "де Render — оператор формування зображення: він читає позу з {q_t} і зафіксовану умову "
        "{λ} та повертає кадр камери голови і кадр камери лівого зап’ястя, кожен розміром 640×480 "
        "пікселів. Епізод є кліпом із приєднаними кадрами,",
        keep_next=True,
    )
    formula(
        doc,
        mr("e")
        + mr("(", False)
        + mr("C")
        + mr(", ", False)
        + mr("λ")
        + mr(") = (", False)
        + msub(mr("q"), mr("t"))
        + mr(", ", False)
        + msub(mr("u"), mr("t"))
        + mr(", ", False)
        + msub(mr("I"), mr("t"))
        + mr("(", False)
        + mr("λ")
        + mr(")),  ", False)
        + mr("t")
        + mr(" = 1, …, ", False)
        + mr("T"),
        3,
    )
    body(
        doc,
        "Вектори {q_t} та {u_t} копіюють. Їх не оцінюють повторно, і оператора не залучають знову. "
        "Новим є лише {I_t}({λ}). Вигляд з індексом 0 зберігає авторські матеріали сцени. Вигляди "
        "1, …, {M} є незалежними вибірками.",
    )
    body(doc, "Набір, який дає цей один кліп, записують так:", keep_next=True)
    formula(
        doc,
        mr("D")
        + mr("(", False)
        + mr("C")
        + mr(") = {", False)
        + mr("e")
        + mr("(", False)
        + mr("C")
        + mr(", ", False)
        + msub(mr("λ"), mr("0"))
        + mr("), …, ", False)
        + mr("e")
        + mr("(", False)
        + mr("C")
        + mr(", ", False)
        + msub(mr("λ"), mr("M"))
        + mr(")}", False),
        4,
    )
    body(
        doc,
        "{M} є параметром процедури, а не результатом вимірювання. Кожна умова {λ_m} при {m} ≥ 1 "
        "є сталою для всіх тактів. У таблиці 1 розділено скопійоване і вибране. На рисунку 1 показано "
        "два проходи: запис і відтворення.",
    )
    lead_in(
        doc,
        "2.2. Одне перенесення предмета. ",
        "Розглянуто перестановку того типу, який у середньому шарі GR00T записують як переміщення "
        "предмета A з місця B на місце C [2]. Предметом є жорстке тіло на стільниці, місцем — "
        "відчинена шухляда. Оператор простягає руку, закриває кисть, піднімає предмет над стільницею "
        "і вкладає його в шухляду. Цей рух і є кліпом {C}. Зображень разом із ним не зберігають.",
        before=12,
    )
    body(
        doc,
        "Вигляд 0 відтворює {C} за авторських матеріалів. Вигляд 1 обирає умову один раз. На "
        "стільницю призначають текстуру деревини, на панелі шафи — інший матеріал, на фронти "
        "шухляд — третій, на тіло предмета — четвертий; у межах цього вигляду матеріали не "
        "повторюються. Яскравість множать на коефіцієнт з відрізка [0,85; 1,15], параметр шуму "
        "знімка беруть з відрізка [8; 24]. У тому самому кроці обирають купольне освітлення та "
        "експозицію камери голови; окремі другорядні частини сцени можуть бути приховані. Якщо на "
        "такті предмет іще лежить на опорі, його положення може бути зсунуте на малу величину в "
        "площині опори. Від моменту, коли кисть його утримує, зсув не застосовують. Вигляд 2 "
        "обирає умову знову, незалежно від першої, і так само утримує її до кадру {T}. Мовний рядок "
        "кожного епізоду є реченням «перемістити предмет зі стільниці у відчинену шухляду». За "
        "{M} = 2 кліп дає три епізоди. Перенесення вдруге не виконують.",
    )
    body(
        doc,
        "Маса є протилежним випадком. Вибір маси предмета з відрізка від 0,08 кг до 0,22 кг або "
        "зсув його центра мас на величину до 0,015 м у площині опори змінює контакт і тому змінює "
        "рух. Така вибірка належить новому кліпу, а не множині {D}({C}). Вигляд, на відміну "
        "від маси, руху не змінює, тому рівність (4) повторно використовує той самий кліп {C}.",
    )

    picture = doc.add_paragraph()
    tighten(picture, before=6, after=0, align="center")
    run = picture.add_run()
    run.add_picture(str(FIG), width=Cm(13.6))
    keep_with_next(picture)

    caption = doc.add_paragraph()
    tighten(caption, before=2, after=6, align="center")
    _run(
        caption,
        "Рис. 1. Одноразовий запис кліпу (зверху) та його відтворення за нового вигляду (знизу). "
        "Положення суглобів і керування копіюють; кадри камер формують повторно.",
        "Times New Roman",
        9,
    )

    table_no = doc.add_paragraph()
    tighten(table_no, before=6, align="right")
    _run(table_no, "Таблиця 1", "Times New Roman", 9)
    keep_with_next(table_no)
    table_title = doc.add_paragraph()
    tighten(table_title, after=2, align="center")
    _run(table_title, "Що новий вигляд змінює і що він копіює", "Times New Roman", 9)
    keep_with_next(table_title)

    table = doc.add_table(rows=5, cols=2)
    table.autofit = False
    set_table_borders(table)
    table.columns[0].width = Cm(6.5)
    table.columns[1].width = Cm(7.1)
    rows = [
        ("З кліпу, без змін", "Обрано один раз і утримано", True),
        ("{q_t}, 43 компоненти суглобів", "текстури стільниці, шафи, фронтів шухляд і предмета", False),
        (
            "{u_t}, 35 або 78 компонент, той самий режим, що й у {C}",
            "коефіцієнт яскравості 0,85–1,15; шум знімка 8–24",
            False,
        ),
        ("речення завдання", "купольне світло, експозиція камери голови, видимість другорядних частин", False),
        (
            "{I_t} до кліпу не входить",
            "кадри голови та лівого зап’ястя, 640×480, сформовані з {q_t} і {λ}",
            False,
        ),
    ]
    for row, (left, right, header) in zip(table.rows, rows):
        prevent_row_split(row)
        row.cells[0].width = Cm(6.5)
        row.cells[1].width = Cm(7.1)
        cell_text(row.cells[0], left, bold=header)
        cell_text(row.cells[1], right, bold=header)
        if header:
            shade_header(row.cells[0])
            shade_header(row.cells[1])

    section(doc, "3. Однакові рядки симуляційного та реального епізодів")
    body(
        doc,
        "Симуляційний шар GR00T поєднує дві операції [2]. Початкові положення предмета і приймача "
        "рандомізують, додають предмети, що відволікають, і політика має читати мовний рядок. "
        "Окремо будують нові траєкторії: короткий продемонстрований фрагмент узгоджують із новою "
        "позою предмета, відтворюють і зберігають лише успішні проходи. У такий спосіб кількість "
        "рухів зростає. Рівність (4) нових рухів не породжує. Траєкторія суглобів залишається "
        "тією, яку виконав оператор. "
        "Змінюється розподіл {I_t}, тобто та складова, варіювання якої в [4] дало змогу детектору, "
        "навченому в симуляції, спрацьовувати на зображенні реальної камери.",
    )
    body(
        doc,
        "Схема LeRobot ставить ці зображення поруч із реальним епізодом без перетворення формату [1]. "
        "Епізод є послідовністю рядків. Рядок містить час, стан, дію та індекс кадру у відео кожної "
        "камери. Окрема таблиця зіставляє мовне речення з цілим числом. У схемі немає поля, яке "
        "відрізняло б синтезоване відео від знятого камерою. Донавчання GR00T для цього робота "
        "використовує саме цю схему. Реальний епізод із тими самими {q_t}, {u_t} і тими самими "
        "назвами двох камер дописують поруч із {D}({C}). Процедура навчання не розгалужується за "
        "походженням рядка.",
    )
    body(
        doc,
        "Розрив, який залишається, є фізичним. Контакт у рендерингу не збігається з контактом "
        "робота, а рандомізована текстура не гарантує, що піксель реальної камери потрапить у "
        "навчальний розподіл. Саме тому піраміда даних ставить реальні траєкторії над синтетичними "
        "[2]. Процедура (4) не замінює цей верхній шар. Для однієї демонстрації вона розширює "
        "середній шар за виглядом на стільки умов, скільки їх обрано, і не вимагає повторити "
        "перенесення.",
    )

    lead_in(
        doc,
        "Висновки. ",
        "Одне телекероване перенесення предмета зі стільниці у відчинену шухляду збережено як "
        "положення суглобів і вектор керування. Відтворення цього кліпу за візуальної умови, "
        "обраної один раз і далі незмінної, дає новий епізод LeRobot: зображення відмінні, рух "
        "той самий. Повторного запису оператора не виконують. Спільна схема епізоду вміщує ці "
        "відтворення і подальший реальний епізод в одну таблицю. Рандомізація вигляду задає "
        "розподіл, до якого має належати кадр реальної камери. Зміна маси є іншою операцією: вона "
        "змінює рух і тому потребує нового кліпу.",
    )

    section(doc, "Література")
    references = [
        "[1] Cadene, R., Alibert, S., Capuano, F., Aractingi, M., Zouitine, A., Kooijmans, P., et al. "
        "(2026). LeRobot: An open-source library for end-to-end robot learning. In The Fourteenth "
        "International Conference on Learning Representations (ICLR). "
        "https://arxiv.org/abs/2602.22818",
        "[2] NVIDIA. (2025). GR00T N1: An open foundation model for generalist humanoid robots "
        "[Preprint]. arXiv. https://doi.org/10.48550/arXiv.2503.14734",
        "[3] NVIDIA Corporation. (n.d.). Isaac Sim. Retrieved October 10, 2026, from "
        "https://developer.nvidia.com/isaac/sim",
        "[4] Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). "
        "Domain randomization for transferring deep neural networks from simulation to the real "
        "world. In Proceedings of the 2017 IEEE/RSJ International Conference on Intelligent Robots "
        "and Systems (IROS) (pp. 23–30). https://doi.org/10.1109/IROS.2017.8202133",
        "[5] Unitree Robotics. (n.d.). Unitree G1. Retrieved October 10, 2026, from "
        "https://www.unitree.com/g1",
        "[6] Zhang, T., McCarthy, Z., Jow, O., Lee, D., Chen, X., Goldberg, K., & Abbeel, P. (2018). "
        "Deep imitation learning for complex manipulation tasks from virtual reality teleoperation. "
        "In Proceedings of the 2018 IEEE International Conference on Robotics and Automation (ICRA).",
    ]
    for entry in references:
        paragraph = doc.add_paragraph()
        tighten(paragraph)
        paragraph.paragraph_format.left_indent = Cm(0.75)
        paragraph.paragraph_format.first_line_indent = Cm(-0.75)
        _run(paragraph, entry, "Times New Roman", 9)

    blank(doc)
    en_title = doc.add_paragraph()
    tighten(en_title, align="left")
    _run(
        en_title,
        "Dataset randomization for a humanoid robot from one recorded demonstration",
        "Arial",
        12,
        bold=True,
    )
    en_author = doc.add_paragraph()
    tighten(en_author, align="left")
    _run(en_author, "Olha Rybenchuk", "Arial", 10)
    en_abstract = (
        "This paper proposes a procedure for constructing an episodic dataset for humanoid-robot "
        "control in which one teleoperated demonstration is converted into several episodes that "
        "differ in appearance and share the same motion, without a second recording. Wearing a "
        "PICO headset in Isaac Sim, the operator transfers a rigid object from the tabletop into "
        "an open drawer of a Unitree G1 model. The clip stores only the joint-position vector and "
        "the control vector. Camera frames are not part of the clip; they are formed on replay. "
        "The first replay keeps the authored appearance of the scene. Each later replay draws one "
        "visual condition and holds it until the last frame: textures of the tabletop, the cabinet "
        "body, the drawer fronts and the object, a brightness coefficient, a shot-noise parameter, "
        "dome illumination, head-camera exposure, and the visibility of secondary scene elements. "
        "The head camera and the left-wrist camera produce frames of 640×480 pixels. Joint "
        "positions and controls are copied from the clip, so the transfer is not performed again. "
        "Each replay is written as a separate episode in the LeRobot schema used by GR00T "
        "post-training. Because a simulated episode and a real episode share the same columns, "
        "the sim-to-real gap is not a difference of file format; what remains is a difference of "
        "pixels and of physical contact. Widening the image distribution of one motion, that is, "
        "domain randomization, makes a later real-camera frame one more sample of a distribution "
        "already present in the dataset. Changing the object mass changes the motion and requires "
        "a new clip. Changing only the appearance does not require a new clip."
    )
    en_p = doc.add_paragraph()
    tighten(en_p, before=6, after=0)
    add_runs(en_p, en_abstract, size=9, italic=True)

    doc.save(DOCX)
    text = "\n".join(p.text for p in doc.paragraphs)
    forbidden = [ch for ch in "ыэъёЫЭЪЁ" if ch in text]
    if forbidden:
        raise SystemExit(f"Russian letters in the manuscript: {forbidden}")
    for banned in ("піднос", "лоток", "tray", "20 Гц", "50 Гц", "20 Hz"):
        if banned in text:
            raise SystemExit(f"banned token: {banned}")
    print(DOCX)


if __name__ == "__main__":
    build()
