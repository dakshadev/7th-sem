"""Render a Markdown document to a print-quality PDF.

No pandoc or LaTeX is available on the machines this project runs on, so `markdown-it-py`
parses to tokens and `reportlab`'s platypus flowables lay the document out. Tables get
proportional column widths measured from the real text, because a uniform split overflows
narrow columns.

Extra dependencies, installed separately from the project environment:

    python -m pip install reportlab markdown-it-py

They are deliberately not in requirements.txt: nothing in the training or evaluation path
needs them, and the CUDA runtimes must not have their packages disturbed.

Usage:
    python scripts/markdown_to_pdf.py WORK_LOG.md WORK_LOG.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    ListFlowable,
    ListItem,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
INK = colors.HexColor("#1a1a1a")
MUTED = colors.HexColor("#5a5a5a")
RULE = colors.HexColor("#c8c8c8")
ACCENT = colors.HexColor("#1f3864")
HEAD_BG = colors.HexColor("#eef1f7")
CODE_BG = colors.HexColor("#f4f4f6")


def register_fonts() -> None:
    """Arial covers every glyph these documents use; the built-in serif does not."""
    pdfmetrics.registerFont(TTFont("Body", str(FONT_DIR / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(FONT_DIR / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Italic", str(FONT_DIR / "Arial Italic.ttf")))
    pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "Andale Mono.ttf")))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["BodyText"]
    common = {"fontName": "Body", "textColor": INK, "alignment": TA_JUSTIFY}
    return {
        "body": ParagraphStyle(
            "body", parent=base, fontSize=9.6, leading=14.4, spaceAfter=7, **common
        ),
        "h1": ParagraphStyle(
            "h1", fontName="Body-Bold", fontSize=19, leading=23, textColor=ACCENT, spaceAfter=10
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName="Body-Bold",
            fontSize=13.2,
            leading=17,
            textColor=ACCENT,
            spaceBefore=15,
            spaceAfter=6,
        ),
        "h3": ParagraphStyle(
            "h3", fontName="Body-Bold", fontSize=10.6, leading=14, textColor=INK,
            spaceBefore=11, spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "cell", fontName="Body", fontSize=8.1, leading=10.6, textColor=INK, alignment=TA_LEFT
        ),
        "head": ParagraphStyle(
            "head", fontName="Body-Bold", fontSize=8.1, leading=10.6, textColor=ACCENT,
            alignment=TA_LEFT,
        ),
        "code": ParagraphStyle(
            "code",
            fontName="Mono",
            fontSize=7.6,
            leading=10.2,
            alignment=TA_LEFT,
            leftIndent=6,
            spaceBefore=2,
            spaceAfter=8,
            backColor=CODE_BG,
            borderPadding=(5, 6, 5, 6),
        ),
        "quote": ParagraphStyle(
            "quote",
            fontName="Body-Italic",
            fontSize=9.4,
            leading=13.8,
            textColor=MUTED,
            alignment=TA_LEFT,
            leftIndent=10,
            spaceBefore=4,
            spaceAfter=9,
        ),
        "bullet": ParagraphStyle(
            "bullet", fontName="Body", fontSize=9.6, leading=14, textColor=INK, spaceAfter=3
        ),
    }


def inline_html(children: list | None) -> str:
    """Convert an inline token stream to the small HTML subset reportlab understands."""
    parts: list[str] = []
    for token in children or []:
        if token.type == "text":
            parts.append(escape(token.content))
        elif token.type == "strong_open":
            parts.append("<b>")
        elif token.type == "strong_close":
            parts.append("</b>")
        elif token.type == "em_open":
            parts.append("<i>")
        elif token.type == "em_close":
            parts.append("</i>")
        elif token.type == "code_inline":
            parts.append(
                f'<font face="Mono" size="8.4" backColor="#f4f4f6">{escape(token.content)}</font>'
            )
        elif token.type == "link_open":
            parts.append('<font color="#1f3864">')
        elif token.type == "link_close":
            parts.append("</font>")
        elif token.type == "softbreak":
            parts.append(" ")
        elif token.type == "hardbreak":
            parts.append("<br/>")
        elif token.type == "s_open":
            parts.append("<strike>")
        elif token.type == "s_close":
            parts.append("</strike>")
    return "".join(parts)


def column_widths(rows: list[list[str]], available: float, font_size: float = 8.1) -> list[float]:
    """Proportional widths from the longest unbreakable word per column."""
    columns = max(len(row) for row in rows)
    natural: list[float] = []
    for index in range(columns):
        widest = 0.0
        for row in rows:
            if index < len(row):
                longest = max(row[index].split(), key=len, default="")
                widest = max(widest, pdfmetrics.stringWidth(longest, "Body", font_size))
        natural.append(max(widest + 14, 34.0))
    total = sum(natural)
    if total <= available:
        return [item * (available / total) for item in natural]
    floor = [min(item, available / columns * 0.6) for item in natural]
    spare = available - sum(floor)
    extra = [max(0.0, item - base) for item, base in zip(natural, floor, strict=True)]
    extra_total = sum(extra) or 1.0
    return [base + spare * (item / extra_total) for base, item in zip(floor, extra, strict=True)]


def build_table(rows: list[list[str]], styles, available: float) -> Table:
    header, body = rows[0], rows[1:]
    widths = column_widths(rows, available)
    data = [[Paragraph(cell, styles["head"]) for cell in header]]
    for row in body:
        padded = list(row) + [""] * (len(header) - len(row))
        data.append([Paragraph(cell, styles["cell"]) for cell in padded])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
        ("LINEBELOW", (0, 1), (-1, -1), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for index in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, index), (-1, index), colors.HexColor("#fafbfd")))
    table.setStyle(TableStyle(style))
    return table


def markdown_to_flowables(source: str, styles, available: float) -> list:
    tokens = MarkdownIt("commonmark").enable("table").parse(source)
    flowables: list = []
    stack: list[list] = []
    index = 0

    while index < len(tokens):
        token = tokens[index]

        if token.type == "heading_open":
            level = token.tag
            content = inline_html(tokens[index + 1].children)
            style = (
                styles["h1"] if level == "h1" else styles["h2"] if level == "h2" else styles["h3"]
            )
            if level == "h2":
                flowables.append(Spacer(1, 3))
            flowables.append(Paragraph(content, style))
            index += 3
            continue

        if token.type == "paragraph_open":
            content = inline_html(tokens[index + 1].children)
            index += 3
            if stack:
                stack[-1].append(Paragraph(content, styles["bullet"]))
            else:
                flowables.append(Paragraph(content, styles["body"]))
            continue

        if token.type in {"bullet_list_open", "ordered_list_open"}:
            stack.append([])
            index += 1
            continue

        if token.type in {"bullet_list_close", "ordered_list_close"}:
            items = stack.pop()
            ordered = token.type == "ordered_list_close"
            block = ListFlowable(
                [ListItem(item, leftIndent=14) for item in items],
                bulletType="1" if ordered else "bullet",
                start=1 if ordered else "circle",
                leftIndent=12,
                bulletFontName="Body",
                bulletFontSize=8.6,
                spaceAfter=6,
            )
            (stack[-1] if stack else flowables).append(block)
            index += 1
            continue

        if token.type == "table_open":
            rows: list[list[str]] = []
            current: list[str] = []
            index += 1
            while index < len(tokens) and tokens[index].type != "table_close":
                item = tokens[index]
                if item.type == "tr_open":
                    current = []
                elif item.type in {"th_open", "td_open"}:
                    if index + 1 < len(tokens) and tokens[index + 1].type == "inline":
                        current.append(inline_html(tokens[index + 1].children))
                        index += 1
                    else:
                        current.append("")
                elif item.type == "tr_close":
                    rows.append(current)
                index += 1
            index += 1
            if rows:
                flowables.extend([Spacer(1, 2), build_table(rows, styles, available), Spacer(1, 9)])
            continue

        if token.type == "fence":
            flowables.append(Preformatted(token.content.rstrip("\n"), styles["code"]))
            index += 1
            continue

        if token.type == "blockquote_open":
            depth = 0
            index += 1
            while index < len(tokens):
                item = tokens[index]
                if item.type == "blockquote_open":
                    depth += 1
                elif item.type == "blockquote_close":
                    if depth == 0:
                        index += 1
                        break
                    depth -= 1
                elif item.type == "inline":
                    flowables.append(Paragraph(inline_html(item.children), styles["quote"]))
                index += 1
            continue

        if token.type == "hr":
            flowables.append(Spacer(1, 6))
            index += 1
            continue

        if token.type == "inline":
            flowables.append(Paragraph(inline_html(token.children), styles["body"]))
            index += 1
            continue

        index += 1

    return flowables


def make_page_decorator(title: str, subtitle: str, footer: str):
    def draw(canvas, doc) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(doc.leftMargin, height - 15 * mm, width - doc.rightMargin, height - 15 * mm)
        canvas.setFont("Body", 7.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(doc.leftMargin, height - 13 * mm, title)
        canvas.drawRightString(width - doc.rightMargin, height - 13 * mm, subtitle)
        canvas.line(doc.leftMargin, 14 * mm, width - doc.rightMargin, 14 * mm)
        canvas.drawString(doc.leftMargin, 9.5 * mm, footer)
        canvas.drawRightString(width - doc.rightMargin, 9.5 * mm, f"Page {doc.page}")
        canvas.restoreState()

    return draw


def render(
    source_path: Path,
    output_path: Path,
    *,
    title: str,
    subtitle: str,
    footer: str,
) -> None:
    register_fonts()
    styles = build_styles()
    doc = BaseDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=title,
        author="7th-sem project",
    )
    frame = Frame(
        doc.leftMargin,
        doc.bottomMargin,
        doc.width,
        doc.height,
        id="body",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates(
        [
            PageTemplate(
                id="page", frames=[frame], onPage=make_page_decorator(title, subtitle, footer)
            )
        ]
    )
    doc.build(markdown_to_flowables(source_path.read_text(encoding="utf-8"), styles, doc.width))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        raise SystemExit("usage: markdown_to_pdf.py SOURCE.md OUTPUT.pdf [TITLE] [SUBTITLE]")
    source, output = Path(args[0]), Path(args[1])
    title = args[2] if len(args) > 2 else source.stem.replace("_", " ").title()
    subtitle = args[3] if len(args) > 3 else ""
    if not source.is_file():
        raise SystemExit(f"markdown_to_pdf: missing source {source}")
    render(source, output, title=title, subtitle=subtitle, footer="7th-sem · MSRUAS CSE · PB93")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
