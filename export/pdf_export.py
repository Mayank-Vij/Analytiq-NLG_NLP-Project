"""PDF export using reportlab."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from .charts_static import render_chart

INDIGO, INK, MUTED, LINE = colors.HexColor("#4F46E5"), colors.HexColor("#1F2937"), colors.HexColor("#6B7280"), colors.HexColor("#E5E7EB")


def _styles():
    b = getSampleStyleSheet()["BodyText"]
    return {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=INK, spaceAfter=4),
        "sub": ParagraphStyle("s", fontName="Helvetica", fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=2),
        "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INDIGO, spaceBefore=16, spaceAfter=6),
        "p": ParagraphStyle("p", parent=b, fontName="Helvetica", fontSize=10, leading=15, textColor=INK, alignment=TA_LEFT, spaceAfter=5),
        "cap": ParagraphStyle("c", fontName="Helvetica-Oblique", fontSize=8.5, leading=11, textColor=MUTED, spaceAfter=8),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5, leading=11, textColor=INK),
        "cellh": ParagraphStyle("cellh", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white),
        "note": ParagraphStyle("n", fontName="Helvetica-Oblique", fontSize=9, leading=12, textColor=MUTED, spaceAfter=3),
    }


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Analytiq automated report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(report, df) -> bytes:
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=report.title, author="Analytiq")
    width = A4[0] - 4 * cm
    flow = [Paragraph(escape(report.title), st["title"]),
            Paragraph(escape(report.subtitle), st["sub"])]
    v = report.verification
    meta = (f"Generated {report.generated_at}  |  Mode: {report.mode}  |  "
            f"Figures traced to data: {v.get('verified', 0)}/{v.get('total', 0)}")
    flow += [Paragraph(escape(meta), st["sub"]), Spacer(1, 6)]
    t = Table([[""]], colWidths=[width], rowHeights=[2])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), INDIGO)]))
    flow += [t]

    for sec in report.sections:
        block = [Paragraph(escape(sec.title), st["h"])]
        for p in sec.paragraphs:
            block.append(Paragraph(escape(p), st["p"]))
        if sec.bullets:
            block.append(ListFlowable(
                [ListItem(Paragraph(escape(b), st["p"]), leftIndent=14) for b in sec.bullets],
                bulletType="bullet", start="•", leftIndent=14, bulletColor=INDIGO))
            block.append(Spacer(1, 4))
        if sec.table:
            headers, rows = sec.table
            data = [[Paragraph(escape(h), st["cellh"]) for h in headers]] + \
                   [[Paragraph(escape(str(c)), st["cell"]) for c in r] for r in rows]
            tbl = Table(data, colWidths=[width / len(headers)] * len(headers), repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), INDIGO),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F4F6")]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.25, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            block += [KeepTogether([tbl]), Spacer(1, 8)]
        if sec.chart:
            png = render_chart(sec.chart, df)
            if png:
                iw, ih = ImageReader(io.BytesIO(png)).getSize()
                w = min(width, 15.5 * cm)
                block.append(Image(io.BytesIO(png), width=w, height=w * ih / iw))
                if sec.caption:
                    block.append(Paragraph(escape("Figure: " + sec.caption), st["cap"]))
        flow.append(KeepTogether(block[:2]))
        flow += block[2:]

    flow.append(Paragraph("Methodology and Verification", st["h"]))
    flow.append(Paragraph(escape(
        "All figures were computed directly from the uploaded data (trends, segment totals, IQR outliers, "
        "Pearson correlations). Sentences are produced by template-based natural language generation. "
        + ("An LLM rewrote the summary and recommendations; its output was accepted only when every figure "
           "matched the computed values. " if report.mode == "hybrid" else "")
        + f"Faithfulness check: {v.get('verified', 0)} of {v.get('total', 0)} figures in the text trace back "
          f"to the data ({v.get('score', 100):.0f}%). Whole numbers up to 10 are treated as counts and not checked."),
        st["p"]))
    for n in report.notes:
        flow.append(Paragraph(escape("Note: " + n), st["note"]))

    doc.build(flow, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
