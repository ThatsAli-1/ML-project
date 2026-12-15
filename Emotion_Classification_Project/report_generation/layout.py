"""Word styles and small layout helpers for the course paper."""

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align
from docx.enum.text import WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SANS = "Liberation Sans"
SERIF = "Liberation Serif"
TEAL = "07685F"
SLATE = "344F60"
NAVY = "18364C"
WIDTH = (11906 - 1800 - 1295) / 1440
BLACK = "000000"


def element(tag, **attrs):
    node = OxmlElement("w:" + tag)
    for key, val in attrs.items():
        node.set(qn("w:" + key), str(val))
    return node


def font(style, face, size, bold=False, color=BLACK):
    style.font.name = face
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    rpr = style._element.get_or_add_rPr()
    attrs = rpr.find(qn("w:rFonts"))
    for key in list(attrs.attrib):
        if "theme" in key.lower():
            del attrs.attrib[key]
    for attr in ("eastAsia", "cs"):
        attrs.set(qn("w:" + attr), face)


def spacing(p, before, after, line):
    f = p.paragraph_format
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.line_spacing = line


def initialize(title, authors):
    doc = Document()
    doc.core_properties.author = authors
    doc.core_properties.title = title
    doc.core_properties.subject = "CS-415, King Faisal University"
    doc.core_properties.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    sec.left_margin, sec.right_margin = Inches(1.25), Inches(1295 / 1440)
    sec.top_margin, sec.bottom_margin = Inches(1), Inches(1)
    sec.header_distance, sec.footer_distance = Inches(708 / 1440), Inches(708 / 1440)
    sec.different_first_page_header_footer = True
    borders = element("pgBorders", offsetFrom="page")
    for edge in ("top", "left", "bottom", "right"):
        borders.append(
            element(edge, val="thinThickSmallGap", sz=24, space=24, color="auto")
        )
    sec._sectPr.insert_element_before(borders, "w:cols", "w:titlePg")
    for name, face, size, bold, color, before, after, line in [
        ("Normal", SERIF, 11.5, False, BLACK, 0, 6, 1.11),
        ("Title", SERIF, 26, True, BLACK, 0, 14, 1.06),
        ("Heading 1", SERIF, 16, True, BLACK, 10, 10, 1.06),
        ("Heading 2", SERIF, 13.5, True, BLACK, 9, 5, 1.06),
        ("Caption", SANS, 9.5, False, SLATE, 6, 7, 1.12),
        ("Data", SANS, 9.5, False, NAVY, 0, 0, 1.08),
        ("Reference", SERIF, 10, False, BLACK, 0, 4, 1.0),
        ("Running", SERIF, 11, False, BLACK, 0, 0, 1.0),
        ("Equation", SERIF, 12, False, NAVY, 1, 7, 1.08),
    ]:
        style = (
            doc.styles[name]
            if name in doc.styles
            else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        )
        font(style, face, size, bold, color)
        style.font.italic = False
        style.font.underline = False
        spacing(style, before, after, line)
        pr = style._element.get_or_add_pPr()
        for border in pr.findall(qn("w:pBdr")):
            pr.remove(border)
    for p, left, right, edge in [
        (
            sec.header.paragraphs[0],
            "Machine Learning (CS 415)",
            "Course Project",
            "bottom",
        ),
        (sec.footer.paragraphs[0], "College of Computer Science and IT", "", "top"),
    ]:
        p.style = "Running"
        rule(p, edge)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(WIDTH), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run(left + "\t" + right)
        if not right:
            p._p.append(element("fldSimple", instr="PAGE"))
    return doc


def rule(paragraph, edge, heavy=False):
    border = element("pBdr")
    border.append(
        element(
            edge,
            val="double" if heavy else "single",
            sz=12 if heavy else 5,
            space=4,
            color=BLACK,
        )
    )
    paragraph._p.get_or_add_pPr().insert_element_before(
        border, "w:spacing", "w:ind", "w:jc", "w:tabs"
    )


def table(doc, headers, rows, sizes, left=(0,), pts=9.5, accent=None, padding=75):
    t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    properties = t._tbl.tblPr
    borders = element("tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(element(edge, val="single", sz=4, color="D9D9D9"))
    properties.append(borders)
    margins = element("tblCellMar")
    for key in ("top", "left", "bottom", "right"):
        margins.append(
            element(key, w=padding if key in ("top", "bottom") else 86, type="dxa")
        )
    properties.append(margins)
    widths = [Inches(WIDTH * x / sum(sizes)) for x in sizes]
    for j, w in enumerate(widths):
        t.columns[j].width = w
    for i, (row, values) in enumerate(zip(t.rows, [headers, *rows])):
        rp = row._tr.get_or_add_trPr()
        rp.append(element("cantSplit"))
        if i == 0:
            rp.append(element("tblHeader"))
        active = accent is not None and values[0] == accent
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = widths[j]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            fill = (
                NAVY
                if i == 0
                else ("E0F2EE" if active else ("F0F5F7" if i % 2 == 0 else "FFFFFF"))
            )
            cell._tc.get_or_add_tcPr().append(element("shd", fill=fill))
            p = cell.paragraphs[0]
            p.style = "Data"
            p.alignment = Align.LEFT if j in left else Align.RIGHT
            font(
                p.add_run(str(value)),
                SANS,
                pts,
                i == 0 or active,
                "FFFFFF" if not i else (TEAL if active else NAVY),
            )
    return t
