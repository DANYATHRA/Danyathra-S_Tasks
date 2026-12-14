"""Shared PDF layout for both reports."""
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle
from pypdf import PdfReader

from common.screenshots import SCALE_FACTOR, SHRINK

NAVY = colors.HexColor("#1f3a5f")
PALE = colors.HexColor("#f4f6f8")
RULE = colors.HexColor("#c9d0d8")
WIDTH = A4[0] - 28 * mm
REPO = "https://github.com/DANYATHRA/Danyathra-S_Tasks"
SHOT_SCALE = 0.95     # one scale for every screenshot, so their lettering matches

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.1, leading=11.5, spaceAfter=3.5)
TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15.5, leading=18.5, textColor=NAVY, spaceAfter=3)
HEAD = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=10.5, leading=13,
                      textColor=NAVY, spaceBefore=5, spaceAfter=2.5)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=8, leading=9.5)
BOLD = ParagraphStyle("bold", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
SMALL = ParagraphStyle("small", parent=CELL, fontSize=7.6, leading=9.4)


def P(text, style=BODY):
    return Paragraph(text, style)


def table(rows, widths):
    data = [[P(str(c), BOLD if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], spaceBefore=2, spaceAfter=5, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE), ("BOX", (0, 0), (-1, -1), 0.6, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8)]))
    return t


def shot(task, name):
    """A notebook screenshot at its natural size (see common/screenshots.py)."""
    path = task / "visuals" / "screenshots" / f"{name}.png"
    w, h = ImageReader(str(path)).getSize()
    k = 72 / (96 * SCALE_FACTOR) * SHOT_SCALE * SHRINK.get(name, 1)
    return Image(str(path), width=w * k, height=h * k, hAlign="LEFT")


def row(cells, widths, gap=0):
    """Figures or tables next to each other, aligned at the top."""
    t = Table([cells], colWidths=[w * WIDTH for w in widths], hAlign="LEFT")
    styles = [("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
              ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if gap and len(cells) > 1:
        styles.append(("RIGHTPADDING", (0, 0), (-2, -1), gap))
    t.setStyle(TableStyle(styles))
    return t


def build(path, story, title):
    path.parent.mkdir(exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                      topMargin=10 * mm, bottomMargin=10 * mm, title=title,
                      author="Danyathra S").build(story)
    pages = len(PdfReader(str(path)).pages)
    if pages != 2:
        raise RuntimeError(f"{path.name} has {pages} pages, expected 2")
    print(f"{path.name}: {pages} pages")
