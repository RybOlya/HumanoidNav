"""Page-dependent formatting: «Продовження табл.» for split tables, TOC page numbers, PDF.

LibreOffice lays the document out; the page of every table row and heading is read over UNO.
Run with the system Python (it has uno): /usr/bin/python3 research/zapyska/layout.py
"""

import copy
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path += glob.glob(str(HERE / ".venv/lib/python3*/site-packages"))

import docx  # noqa: E402
import uno  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402
from finalize import CONT_PREFIX, TOC_PLACEHOLDER  # noqa: E402

OUT = HERE / "poyasnyuvalna_zapyska_rybenchuk.docx"
DOCX = Path("/tmp/zr/work.docx")
PDF = Path("/tmp/zr/work.pdf")
PORT = 2302


def _office():
    proc = subprocess.Popen(
        ["soffice", "--headless", "--invisible", "--norestore", "-env:UserInstallation=file:///tmp/zr_lo",
         f"--accept=socket,host=localhost,port={PORT};urp;"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    resolver = uno.getComponentContext().ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", uno.getComponentContext())
    for _ in range(60):
        try:
            ctx = resolver.resolve(f"uno:socket,host=localhost,port={PORT};urp;StarOffice.ComponentContext")
            return proc, ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("LibreOffice did not start")


def _prop(name, value):
    p = uno.createUnoStruct("com.sun.star.beans.PropertyValue")
    p.Name, p.Value = name, value
    return p


def _math(doc):
    eo = doc.getEmbeddedObjects()
    for name in eo.getElementNames():
        model = eo.getByName(name).getEmbeddedObject()
        if model is not None and model.supportsService("com.sun.star.formula.FormulaProperties"):
            model.BaseFontHeight = 14


def _measure(desktop):
    """Pages of rows of every top-level table and of every heading, in document order."""
    doc = desktop.loadComponentFromURL(DOCX.as_uri(), "_blank", 0, (_prop("Hidden", True),))
    vc = doc.getCurrentController().getViewCursor()

    def page(rng):
        vc.gotoRange(rng, False)
        return vc.getPage()

    tables, headings = [], []
    en = doc.getText().createEnumeration()
    while en.hasMoreElements():
        el = en.nextElement()
        if el.supportsService("com.sun.star.text.TextTable"):
            rows = el.getRows().getCount()
            tables.append([page(el.getCellByPosition(0, r).getText().getStart()) for r in range(rows)])
        elif el.getPropertyValue("ParaStyleName") in ("Heading 1", "Heading 2") and el.getString().strip():
            headings.append((el.getString().strip(), page(el.getStart())))
    doc.close(True)
    return tables, headings


def _caption(tbl_el, d):
    el = tbl_el.getprevious()
    for _ in range(4):
        if el is None:
            return None
        text = "".join(t.text or "" for t in el.iter() if t.tag.endswith("}t")).strip()
        m = re.fullmatch(r"(?:Таблиця |" + CONT_PREFIX + r")(\S+)", text)
        if m:
            return m.group(1), el
        el = el.getprevious()
    return None


def _split_one(tables):
    """Split the first captioned table that runs onto the next page. Returns True if changed."""
    d = docx.Document(DOCX)
    body_tables = [t for t in d.element.body.iterchildren() if t.tag.endswith("}tbl")]
    for tbl_el, pages in zip(body_tables, tables):
        cap = _caption(tbl_el, d)
        if cap is None or pages[-1] == pages[0]:
            continue
        no, cap_el = cap
        k = next(i for i, p in enumerate(pages) if p > pages[0])
        if k == 1:
            Paragraph(cap_el, d._body).paragraph_format.page_break_before = True
            print(f"table {no}: moved to the next page")
        else:
            rows = tbl_el.findall("{*}tr")
            rest = copy.deepcopy(tbl_el)
            for tr in rest.findall("{*}tr")[1:k]:
                rest.remove(tr)
            for tr in rows[k:]:
                tbl_el.remove(tr)
            label = copy.deepcopy(cap_el)
            p = Paragraph(label, d._body)
            for r in p.runs[1:]:
                r._r.getparent().remove(r._r)
            p.runs[0].text = CONT_PREFIX + no
            p.runs[0].italic = True
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.page_break_before = False
            p.paragraph_format.keep_with_next = True
            tbl_el.addnext(label)
            label.addnext(rest)
            print(f"table {no}: split after row {k}, page {pages[0]} -> {pages[k]}")
        d.save(DOCX)
        return True
    return False


def _fill_toc(headings):
    names = [h for h, _ in headings]
    headings = [pg for _, pg in headings[names.index("ЗМІСТ") + 1:]]
    d = docx.Document(DOCX)
    toc = [p for p in d.paragraphs if re.search(r"\t(\d+|" + TOC_PLACEHOLDER + r")$", p.text)]
    assert len(toc) == len(headings), (len(toc), len(headings))
    for p, pg in zip(toc, headings):
        r = [r for r in p.runs if r.text][-1]
        r.text = re.sub(r"\t(\d+)$", f"\t{pg}", r.text)
    d.save(DOCX)


def _pdf(desktop):
    doc = desktop.loadComponentFromURL(DOCX.as_uri(), "_blank", 0, (_prop("Hidden", True),))
    doc.storeToURL(PDF.as_uri(), (_prop("FilterName", "writer_pdf_Export"),))
    doc.close(True)


def main():
    import shutil
    DOCX.parent.mkdir(exist_ok=True)
    shutil.copy(OUT, DOCX)
    proc, desktop = _office()
    try:
        for _ in range(40):
            tables, headings = _measure(desktop)
            if not _split_one(tables):
                break
        _fill_toc(headings)
        tables, headings2 = _measure(desktop)
        if headings2 != headings:
            _fill_toc(headings2)
        _pdf(desktop)
    finally:
        try:
            desktop.terminate()
        except Exception:
            pass
        proc.wait(timeout=30)
    shutil.copy(DOCX, OUT)
    shutil.copy(PDF, OUT.with_suffix(".pdf"))
    print(OUT, OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    os.chdir(HERE)
    main()
