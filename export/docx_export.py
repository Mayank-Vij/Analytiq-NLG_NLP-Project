"""Word (.docx) export using python-docx."""
from __future__ import annotations

import io

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .charts_static import render_chart

INDIGO = RGBColor(0x4F, 0x46, 0xE5)
MUTED = RGBColor(0x6B, 0x72, 0x80)


def _shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _page_number(paragraph):
    run = paragraph.add_run("Page ")
    run.font.size = Pt(8); run.font.color.rgb = MUTED
    r = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        r._r.append(el)
    r.font.size = Pt(8); r.font.color.rgb = MUTED


def build_docx(report, df) -> bytes:
    doc = Document()
    sec0 = doc.sections[0]
    sec0.left_margin = sec0.right_margin = Cm(2.2)
    sec0.top_margin = sec0.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(10.5)

    t = doc.add_paragraph()
    r = t.add_run(report.title); r.bold = True; r.font.size = Pt(22)
    s = doc.add_paragraph()
    r = s.add_run(report.subtitle); r.font.size = Pt(10.5); r.font.color.rgb = MUTED
    v = report.verification
    m = doc.add_paragraph()
    r = m.add_run(f"Generated {report.generated_at}  |  Mode: {report.mode}  |  "
                  f"Figures traced to data: {v.get('verified', 0)}/{v.get('total', 0)}")
    r.font.size = Pt(9.5); r.font.color.rgb = MUTED

    for sec in report.sections:
        h = doc.add_heading(sec.title, level=1)
        for run in h.runs:
            run.font.color.rgb = INDIGO; run.font.size = Pt(15)
        for p in sec.paragraphs:
            doc.add_paragraph(p)
        for b in sec.bullets:
            doc.add_paragraph(b, style="List Bullet")
        if sec.table:
            headers, rows = sec.table
            tbl = doc.add_table(rows=1, cols=len(headers))
            tbl.style = "Table Grid"
            for i, text in enumerate(headers):
                c = tbl.rows[0].cells[i]
                c.text = ""
                run = c.paragraphs[0].add_run(text); run.bold = True; run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(255, 255, 255)
                _shade(c, "4F46E5")
            for ri, row in enumerate(rows):
                cells = tbl.add_row().cells
                for i, text in enumerate(row):
                    cells[i].text = ""
                    cells[i].paragraphs[0].add_run(str(text)).font.size = Pt(9)
                    if ri % 2:
                        _shade(cells[i], "F3F4F6")
            doc.add_paragraph()
        if sec.chart:
            png = render_chart(sec.chart, df)
            if png:
                doc.add_picture(io.BytesIO(png), width=Cm(15.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.LEFT
                if sec.caption:
                    cap = doc.add_paragraph()
                    cr = cap.add_run("Figure: " + sec.caption); cr.italic = True
                    cr.font.size = Pt(9); cr.font.color.rgb = MUTED

    h = doc.add_heading("Methodology and Verification", level=1)
    for run in h.runs:
        run.font.color.rgb = INDIGO; run.font.size = Pt(15)
    doc.add_paragraph(
        "All figures were computed directly from the uploaded data (trends, segment totals, IQR outliers, "
        "Pearson correlations). Sentences are produced by template-based natural language generation. "
        + ("An LLM rewrote the summary and recommendations; its output was accepted only when every figure "
           "matched the computed values. " if report.mode == "hybrid" else "")
        + f"Faithfulness check: {v.get('verified', 0)} of {v.get('total', 0)} figures in the text trace back "
          f"to the data ({v.get('score', 100):.0f}%). Whole numbers up to 10 are treated as counts and not checked.")
    for n in report.notes:
        p = doc.add_paragraph(); r = p.add_run("Note: " + n); r.italic = True; r.font.size = Pt(9)

    _page_number(sec0.footer.paragraphs[0])
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
