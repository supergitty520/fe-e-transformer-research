"""Render the versioned Markdown and two data figures. Requires ReportLab 4."""
import csv
import html
import json
import math
import re
from pathlib import Path
from urllib.parse import urljoin

from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/direction_v02"
PAPER = ROOT / "paper/fe_e_preprint.md"
PDF = ROOT / "output/pdf/FE-E_preprint_v0.2.pdf"
BASE = "https://github.com/supergitty520/fe-e-transformer-research/"
INK, TEAL, GRAY, PALE, LINE, GOLD = "#152D41", "#006F70", "#475E70", "#F1F6F7", "#CEDDE2", "#AB5123"
H = colors.HexColor
WIDTH, HEIGHT = A4
MARGIN = 51
W = WIDTH - 2*MARGIN


def fonts():
    mac = Path("/System/Library/Fonts/Supplemental")
    linux = Path("/usr/share/fonts/truetype/liberation2")
    for name, kind, weight in (("Text", "Serif", "Regular"), ("TextB", "Serif", "Bold"),
                               ("Sans", "Sans", "Regular"), ("SansB", "Sans", "Bold")):
        stem = "Arial" if kind == "Sans" else "Times New Roman"
        path = mac / (stem + (" Bold" if weight == "Bold" else "") + ".ttf")
        if not path.exists():
            path = linux / f"Liberation{kind}-{weight}.ttf"
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextB")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansB")


def figure(name):
    is_pairs = name.endswith("pairs")
    height = 114 if is_pairs else 164
    f = Drawing(W, height)

    def line(x1, y1, x2, y2, col=LINE, width=0.55):
        f.add(Line(x1, y1, x2, y2, strokeColor=H(col), strokeWidth=width))

    def text(x, y, s, anchor="start", col=GRAY, bold=False):
        f.add(String(x, y, str(s), textAnchor=anchor, fontName="SansB" if bold else "Sans",
                     fontSize=9, fillColor=H(col)))

    def dot(x, y, col, r=3.2):
        f.add(Circle(x, y, r, fillColor=H(col), strokeColor=colors.white, strokeWidth=0.6))

    if is_pairs:
        def select(study, arm, condition):
            with (DATA / "tables" / study / "comparisons.csv").open() as src:
                return next(r for r in csv.DictReader(src) if
                            (r["condition"], r["a"], r["b"]) == (condition, arm, arm.replace("M", "noise")))
        rows = [select("stats4", "M", key) for key in ("mid", "clean")] + [select("stats_post", "post_M", "mid")]
        x = lambda p: 320 + 8*p
        for v in (-25, -20, -15, -10, -5, 0, 5, 10, 15, 20):
            line(x(v), 20, x(v), 91, GRAY if v == 0 else LINE)
            text(x(v), 7, f"{v:+}" if v else "0", "middle")
        text(2, 100, "Protocol", bold=True)
        text(x(0), 100, "Difference in success rate (pp)", "middle", bold=True)
        for i, (row, label) in enumerate(zip(rows, ["A    Stress", "A    Clean", "B    Stress"])):
            y = 81 - i*25
            color = TEAL if i < 2 else GOLD
            text(2, y-3, label, col=INK, bold=True)
            lo, mid, hi = [x(100*float(row["hit_delta"+suffix])) for suffix in ("_lo", "", "_hi")]
            line(lo, y, hi, y, color, 1.7)
            for end in (lo, hi):
                line(end, y-4, end, y+4, color, 1.1)
            dot(mid, y, color, 4)
    else:
        records = [json.loads(s)["rows"] for s in (DATA / "cpu_mechanism/seeds.jsonl").read_text().splitlines()]
        x = lambda v: 43 + (W-58)*math.log(v/30, 5)
        y = lambda v: 32 + 105*math.log(v/10, 2000)
        text(4, 151, "Predictive KL ratio    /    mass divided by Gaussian", bold=True)
        for v in [10, 100, 1000, 10000]:
            line(43, y(v), W-15, y(v))
            text(37, y(v)-3, f"{v:,}", "end")
        for v in [30, 40, 50, 60, 80, 100, 125, 150]:
            line(x(v), 32, x(v), 137)
            text(x(v), 19, v, "middle")
        for r in records:
            dot(x(r["noise"]["D"]/r["M"]["D"]), y(r["M"]["KL"]/r["noise"]["KL"]), TEAL)
        text(W/2, 3, "Extra displacement ratio    /    Gaussian divided by mass", "middle", bold=True)
    out = ROOT / "output/figures" / (name + ".svg")
    svg = f.asString("svg")
    if isinstance(svg, bytes):
        svg = svg.decode()
    svg = re.sub(r'font-family: SansB\b', 'font-weight: bold; font-family: Arial, sans-serif', svg)
    svg = re.sub(r'font-family: Sans\b', 'font-family: Arial, sans-serif', svg)
    out.write_text(svg, encoding="utf-8")
    return f


def inline(s):
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    def link(m):
        label, path = m.groups()
        url = urljoin(BASE+"blob/v0.2/paper/", path)
        return f'<a href="{html.escape(url)}" color="{TEAL}">{label}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)


def render(c, page, scale, charts, draw):
    top = HEIGHT - 60
    y = top
    for block in page.strip().split("\n\n"):
        if block.startswith("!["):
            f = charts[Path(block.split("](")[-1][:-1]).stem]
            y -= f.height + 2
            if draw:
                renderPDF.draw(f, c, MARGIN, y)
            y -= 5
            continue
        if block.startswith("|"):
            grid = [[v.strip() for v in ln.strip("|").split("|")] for ln in block.splitlines()]
            align = grid.pop(1)
            def plain(cell):
                return re.sub(r"<.*?>", "", cell)
            fs = 9.3
            while True:
                sizes = [max(pdfmetrics.stringWidth(plain(cell), "SansB", fs) for cell in col)
                         for col in zip(*grid)]
                if sum(sizes)+12*len(sizes) <= W or fs < 8:
                    break
                fs -= .1
            assert sum(sizes) < W
            pad = (W-sum(sizes))/len(sizes)
            rh = 19*scale
            for j, row in enumerate(grid):
                y -= rh
                if not draw:
                    continue
                c.setFillColor(H(INK if not j else PALE if j % 2 else "#FFFFFF"))
                c.rect(MARGIN, y, W, rh, fill=1, stroke=0)
                x = MARGIN
                for k, cell in enumerate(row):
                    style = ParagraphStyle("t", fontName="SansB" if not j else "Sans",
                                           fontSize=fs, leading=fs*1.2, alignment=2 if align[k].endswith(":") else 0,
                                           textColor=colors.white if not j else H(INK))
                    p = Paragraph(cell, style)
                    cw = sizes[k]+pad-10
                    _, ph = p.wrap(cw, 100)
                    assert ph < rh, (cell,ph,rh)
                    p.drawOn(c, x+5, y+(rh-ph)/2)
                    x += sizes[k]+pad
            y -= 9*scale
            continue
        family, size, lead, space, pre, color, pos = "Text", 11.65, 15.3, 8, 0, INK, 0
        is_eq = block.startswith("> ")
        if block.startswith("# "):
            family, size, lead, space = "TextB", 24.5, 27.8, 7
            block = block[2:]
        elif block.startswith("## "):
            family, size, lead, space, pre = "SansB", 16.4, 19.7, 10, 6
            block = block[3:]
        elif block.startswith("### "):
            family, size, lead, space, pre, color = "SansB", 12, 15.4, 5, 5, TEAL
            block = block[4:]
        elif block.startswith("**XUEZHENG") or block.startswith("Preprint v"):
            family, size, lead, space = "Sans", 10.4, 13.5, 5
        elif block.startswith(("**Table", "**Figure")):
            family, size, lead, space, color = "Sans", 9.4, 12.8, 8, GRAY
        elif is_eq:
            block = block[2:]
            size, lead, space, color, pos = 12.0, 16.2, 9, TEAL, 1
        elif block.startswith("["):
            space = 12
        if y < top:
            y -= pre*scale
        style = ParagraphStyle("v02", fontName=family, fontSize=size*scale, leading=lead*scale,
                               textColor=H(color), alignment=pos, allowWidows=0)
        p = Paragraph(inline(block), style)
        _, ph = p.wrap(W, HEIGHT)
        y -= ph
        if draw:
            p.drawOn(c, MARGIN, y)
        y -= space*scale
    return y


def main():
    fonts()
    manuscript = PAPER.read_text(encoding="utf-8")
    pages = manuscript.split("<!-- page -->")
    charts = {f"fee_v02_{k}":figure(f"fee_v02_{k}") for k in ("pairs", "probe")}
    c = Canvas(str(PDF), pagesize=A4, invariant=1)
    c.setAuthor("XUEZHENG WANG")
    c.setTitle(manuscript.splitlines()[0][2:])
    c.setSubject("Matched random directions and adjoint mass in a 128-layer Transformer")
    for num, page in enumerate(pages, 1):
        c.bookmarkPage(f"page{num}")
        title = re.search(r"^#+ (.*)", page, re.M).group(1)
        c.addOutlineEntry(title, f"page{num}")
        c.setFillColor(H(TEAL))
        c.setFont("SansB", 9)
        c.drawString(MARGIN, HEIGHT-32, "FE-E    /    ADJOINT PROPAGATION")
        c.setFillColor(H(GRAY))
        c.setFont("Sans", 8.5)
        c.drawRightString(WIDTH-MARGIN, HEIGHT-32, "RESEARCH PREPRINT     v0.2     /     17 DEC 2026")
        c.setStrokeColor(H(LINE))
        c.line(MARGIN, HEIGHT-42, WIDTH-MARGIN, HEIGHT-42)
        c.line(MARGIN, 42, WIDTH-MARGIN, 42)
        c.drawString(MARGIN, 27, "XUEZHENG WANG     /     Independent Researcher")
        c.drawRightString(WIDTH-MARGIN, 27, f"{num:02d}   /   {len(pages):02d}")
        scale = 1.04
        while render(c, page, scale, charts, False) < 46:
            scale -= 0.01
            if scale < .86:
                raise ValueError(f"Page {num} is too long")
        bottom = render(c, page, scale, charts, True)
        print(f"Page {num:2d}, scale {scale:.2f}, bottom {bottom:.1f}")
        c.showPage()
    c.save()


if __name__ == "__main__":
    main()
