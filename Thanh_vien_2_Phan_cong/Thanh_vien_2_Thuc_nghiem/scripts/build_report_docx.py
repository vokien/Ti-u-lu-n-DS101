"""Build unified 4-stage Member 2 DOCX report matching Stage 1 visual style.

Reads verified results from `dataset_summary.json`,
`results_200_seeds_summary.json`, and `results_stage3_summary.json`,
embeds native Word OMML display equations via `docx_equation`, attaches
all four Member 2 figures, enforces ASCII hyphen '-' (no en/em-dash),
and saves `Thanh_vien_2_Bao_cao_Tong_hop_4_Giai_doan.docx` in `Tiểu luận/`.
"""

# 1. Standard library imports
import json
import os
import zipfile

# 2. Third-party imports
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.oxml.ns import qn
from docx.shared import Cm
from docx.shared import Pt
from docx.shared import RGBColor
from docx_equation import EquationRegistry
from docx_equation import EquationStyle
from docx_equation import ExportOptions
from docx_equation import NumberingOptions
from docx_equation import OmmlOptions


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.dirname(SCRIPT_DIR)
ESSAY_DIR = os.path.dirname(WORK_DIR)
DATA_DIR = os.path.join(WORK_DIR, "data")
FIG_DIR = os.path.join(WORK_DIR, "figures")
OUT_DOCX = os.path.join(
    ESSAY_DIR,
    "Thanh_vien_2_Bao_cao_Tong_hop_4_Giai_doan.docx",
)

NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x2C, 0x52, 0x82)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
CAPTION_COLOR = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def clean_hyphens(text: str) -> str:
    """Replace any en-dash or em-dash with standard ASCII hyphen '-'."""
    return text.replace("\u2013", "-").replace("\u2014", "-")


def set_cell_shading(cell, fill_hex: str) -> None:
    """Apply background shading to a table cell."""
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=100, right=100) -> None:
    """Set cell margins in dxa units matching Stage 1 report."""
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side, val in (
        ("top", top),
        ("bottom", bottom),
        ("left", left),
        ("right", right),
    ):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def set_table_borders(table, color_hex: str = "CBD5E1") -> None:
    """Apply uniform single-line 4-eighth-pt borders matching Stage 1."""
    tbl_pr = table._tbl.tblPr
    bdr_xml = (
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" '
        f'w:color="{color_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" '
        f'w:color="{color_hex}"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(parse_xml(bdr_xml))


def prevent_row_split(row, is_header: bool = False) -> None:
    """Prevent table row splitting across pages and repeat header row."""
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))
    if is_header:
        tr_pr.append(OxmlElement("w:tblHeader"))


def add_run(
        para,
        text: str,
        size_pt: float = 12.0,
        bold: bool = False,
        italic: bool = False,
        color: RGBColor = SLATE,
        sub: bool = False,
        sup: bool = False):
    """Append a Times New Roman styled run with ASCII-hyphen check."""
    r = para.add_run(clean_hyphens(text))
    r.font.name = "Times New Roman"
    r.font.size = Pt(size_pt)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color
    if sub:
        r.font.subscript = True
    if sup:
        r.font.superscript = True
    return r


def add_rich_runs(para, segments: list, size_pt: float = 12.0) -> None:
    """Render mixed strings or (text, style_dict) tuples."""
    for seg in segments:
        if isinstance(seg, str):
            txt, opts = seg, {}
        else:
            txt = seg[0]
            opts = seg[1] if len(seg) > 1 else {}
        add_run(
            para,
            txt,
            size_pt=opts.get("size", size_pt),
            bold=opts.get("bold", False),
            italic=opts.get("italic", False),
            color=opts.get("color", SLATE),
            sub=opts.get("sub", False),
            sup=opts.get("sup", False),
        )


def add_h1(doc: Document, title: str) -> None:
    """Add Part heading with #1B365D bottom border matching Stage 1."""
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    p_pr = p._p.get_or_add_pPr()
    bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="8" w:space="3" w:color="1B365D"/>'
        f"</w:pBdr>"
    )
    p_pr.append(bdr)
    add_run(p, title, size_pt=13.0, bold=True, color=NAVY)


def add_h2(doc: Document, title: str) -> None:
    """Add Subsection heading in #2C5282 matching Stage 1."""
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    add_run(p, title, size_pt=12.0, bold=True, color=BLUE)


def add_body(doc: Document, segments: list) -> None:
    """Add body paragraph with 1.15 line spacing matching Stage 1."""
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    add_rich_runs(p, segments, size_pt=12.0)


def add_bullet(doc: Document, segments: list) -> None:
    """Add ListBullet paragraph matching Stage 1."""
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    add_rich_runs(p, segments, size_pt=12.0)


def add_figure(doc: Document, filename: str, caption: str) -> None:
    """Insert centered PNG figure at 15.8 cm width with caption."""
    img_path = os.path.join(FIG_DIR, filename)
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(img_path, width=Cm(15.8))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    add_run(
        p_cap,
        caption,
        size_pt=10.5,
        italic=True,
        color=CAPTION_COLOR,
    )


def add_kv_table(doc: Document, rows_data: list, widths_cm: list) -> None:
    """Add metadata key-value table with #EEF2F7 left column."""
    tbl = doc.add_table(rows=len(rows_data), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, color_hex="B8C4D4")
    for r_idx, (k_txt, v_txt) in enumerate(rows_data):
        row = tbl.rows[r_idx]
        prevent_row_split(row, is_header=False)
        for c_idx, txt in enumerate((k_txt, v_txt)):
            cell = row.cells[c_idx]
            cell.width = Cm(widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            set_cell_shading(cell, "EEF2F7" if c_idx == 0 else "FFFFFF")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            add_run(
                p,
                txt,
                size_pt=11.0,
                bold=(c_idx == 0),
                color=SLATE,
            )


def add_data_table(
        doc: Document,
        headers: list,
        rows_data: list,
        widths_cm: list,
        bold_first_col: bool = True) -> None:
    """Add styled navy-header zebra table matching Stage 1 Tables 1-3."""
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, color_hex="CBD5E1")

    hdr_row = tbl.rows[0]
    prevent_row_split(hdr_row, is_header=True)
    for c_idx, h_txt in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell)
        set_cell_shading(cell, "1B365D")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.1
        add_run(p, h_txt, size_pt=10.5, bold=True, color=WHITE)

    for r_idx, row_vals in enumerate(rows_data):
        row = tbl.rows[r_idx + 1]
        prevent_row_split(row, is_header=False)
        bg = "FFFFFF" if r_idx % 2 == 0 else "F7F9FC"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Cm(widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            if isinstance(val, list):
                add_rich_runs(p, val, size_pt=10.5)
            else:
                add_run(
                    p,
                    str(val),
                    size_pt=10.5,
                    bold=(bold_first_col and c_idx == 0),
                    color=SLATE,
                )


def configure_footer(section) -> None:
    """Configure centered footer with page number field matching Stage 1."""
    ftr = section.footer
    p = ftr.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_run(
        p,
        "DS101 - Thành viên 2: Báo cáo Tổng hợp 4 Giai đoạn  |  Trang ",
        size_pt=9.5,
        color=MUTED,
    )
    fld = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
        f"<w:r><w:rPr>"
        f'<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>'
        f'<w:sz w:val="19"/><w:color w:val="64748B"/>'
        f"</w:rPr><w:t>1</w:t></w:r></w:fldSimple>"
    )
    p._p.append(fld)


def load_verified_summaries() -> tuple:
    """Load verified dataset, 200-seed, and Stage 3 JSON summaries."""
    with open(
        os.path.join(DATA_DIR, "dataset_summary.json"), "r", encoding="utf-8"
    ) as f:
        ds = json.load(f)
    with open(
        os.path.join(DATA_DIR, "results_200_seeds_summary.json"),
        "r",
        encoding="utf-8",
    ) as f:
        s200 = json.load(f)
    with open(
        os.path.join(DATA_DIR, "results_stage3_summary.json"),
        "r",
        encoding="utf-8",
    ) as f:
        s3 = json.load(f)
    return ds, s200, s3


def add_stage1_part(doc: Document, registry: EquationRegistry) -> None:
    """Build Part 1 covering Stage 1 scope lock and original repo mapping."""
    add_h1(
        doc,
        "Phần 1. Giai đoạn 1 - Chốt Scope, Ý tưởng bài toán và Kịch bản "
        "Repo gốc",
    )
    add_h2(doc, "1.1. Ý tưởng chung và Động lực phân rã xác suất")
    add_body(
        doc,
        [
            ("Trục xuyên suốt của tiểu luận xuất phát từ câu hỏi nền tảng: "),
            (
                '"Tính chất Markov là nền tảng giúp đơn giản hóa suy luận '
                "chuỗi thời gian trong Học máy xác suất, nhưng trên thực tế, "
                "làm sao ta biết giả thiết này có tồn tại trong dữ liệu "
                'nhiều chiều hay không?"',
                {"italic": True},
            ),
        ],
    )
    add_body(
        doc,
        [
            ("Một chuỗi thời gian dài (X"),
            ("1", {"sub": True}),
            (", X"),
            ("2", {"sub": True}),
            (", ..., X"),
            ("T", {"sub": True}),
            (") bình thường rất khó tính toán vì mỗi bước sau X"),
            ("t", {"sub": True}),
            (" phụ thuộc vào toàn bộ quá khứ (X"),
            ("1", {"sub": True}),
            (", ..., X"),
            ("t-1", {"sub": True}),
            ("):"),
        ],
    )

    mathml_eq1 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mn>1</mn></msub><mo>,</mo>"
        "<msub><mi>X</mi><mn>2</mn></msub><mo>,</mo><mo>&#x2026;</mo>"
        "<mo>,</mo><msub><mi>X</mi><mi>T</mi></msub><mo>)</mo>"
        "<mo>=</mo>"
        "<mi>P</mi><mo>(</mo><msub><mi>X</mi><mn>1</mn></msub><mo>)</mo>"
        "<munderover><mo>&#x220F;</mo><mrow><mi>t</mi><mo>=</mo><mn>2</mn></mrow>"
        "<mi>T</mi></munderover>"
        "<mi>P</mi><mo>(</mo><msub><mi>X</mi><mi>t</mi></msub>"
        "<mo>&#x2223;</mo>"
        "<msub><mi>X</mi><mn>1</mn></msub><mo>,</mo><mo>&#x2026;</mo>"
        "<mo>,</mo><msub><mi>X</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow>"
        "</msub><mo>)</mo></math>"
    )
    registry.add_display(doc, mathml_eq1, number=1)

    add_body(
        doc,
        [
            ("Khi áp đặt giả thiết tính chất Markov bậc 1 (X"),
            ("t", {"sub": True}),
            (" chỉ phụ thuộc vào X"),
            ("t-1", {"sub": True}),
            ("), ta rút gọn được cả chuỗi dài thành tích các bước "
             "chuyển tiếp ngắn:"),
        ],
    )

    mathml_eq2 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mn>1</mn></msub><mo>,</mo>"
        "<msub><mi>X</mi><mn>2</mn></msub><mo>,</mo><mo>&#x2026;</mo>"
        "<mo>,</mo><msub><mi>X</mi><mi>T</mi></msub><mo>)</mo>"
        "<mo>=</mo>"
        "<mi>P</mi><mo>(</mo><msub><mi>X</mi><mn>1</mn></msub><mo>)</mo>"
        "<munderover><mo>&#x220F;</mo><mrow><mi>t</mi><mo>=</mo><mn>2</mn></mrow>"
        "<mi>T</mi></munderover>"
        "<mi>P</mi><mo>(</mo><msub><mi>X</mi><mi>t</mi></msub>"
        "<mo>&#x2223;</mo>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow>"
        "</msub><mo>)</mo></math>"
    )
    registry.add_display(doc, mathml_eq2, number=2)

    add_body(
        doc,
        [
            ("Phép rút gọn này giúp bài toán suy luận chuỗi thời gian "
             "trong Học máy xác suất trở nên tính toán được (tractable). "
             "Tuy nhiên, trước khi sử dụng công thức (2), cần kiểm định "
             "xem dữ liệu thực tế có thực sự thỏa mãn tính chất Markov "
             "bậc 1 hay không."),
        ],
    )

    add_h2(doc, "1.2. Hạn chế của phương pháp cổ điển (Lời nguyền chiều)")
    add_bullet(
        doc,
        [
            ("Suy giảm độ chính xác ở chiều cao: ", {"bold": True}),
            ("Các phép kiểm định phi tham số cổ điển như làm mượt hạt "
             "nhân (kernel smoothers) hay hồi quy đa thức cục bộ "
             "(LPRs, Chen & Hong, 2012) suy giảm độ chính xác nghiêm "
             "trọng khi số chiều d tăng từ trung bình đến cao."),
        ],
    )
    add_bullet(
        doc,
        [
            ("Nguyên nhân (Curse of Dimensionality): ", {"bold": True}),
            ("Khi số chiều d tăng cao, các điểm dữ liệu bị trải rộng và "
             "trở nên thưa thớt trong không gian nhiều chiều; vùng lân cận "
             "bán kính h quanh mỗi điểm không còn đủ mẫu để tính trung "
             "bình cục bộ chính xác."),
        ],
    )
    add_bullet(
        doc,
        [
            ("Hệ quả: ", {"bold": True}),
            ("Dẫn tới phóng đại sai lầm loại I (bác bỏ nhầm chuỗi Markov "
             "bậc 1 khi nó đúng) hoặc lực kiểm định thấp (bỏ sót chuỗi "
             "vi phạm tính chất Markov). Phương pháp rừng ngẫu nhiên định "
             "lượng (QRF, Shi et al., 2020) cho học tăng cường cũng không "
             "kiểm soát được sai lầm loại I trên chuỗi thời gian."),
        ],
    )

    add_h2(doc, "1.3. Bảng chốt phạm vi nội dung bài báo (Zhou et al., 2023)")
    add_body(
        doc,
        [
            ("Bám sát định hướng của nhóm (chỉ kiểm định tính chất Markov "
             "bậc 1, bỏ qua các định lý và thuật toán chọn bậc phức tạp), "
             "phạm vi lý thuyết của bài báo Zhou et al. (2023) được chốt "
             "gọn như Bảng 1:"),
        ],
    )
    add_data_table(
        doc,
        [
            "Nội dung giữ lại (Trọng tâm Scope)",
            "Nội dung lược bỏ (Ngoài Scope)",
        ],
        [
            [
                "- Phát biểu giả thuyết kiểm định Markov bậc 1 "
                "(H0 đối đầu HA).\n"
                "- Trực giác sử dụng mạng nơ-ron sinh MDN học cách tạo dữ "
                "liệu giả lập từ hiện tại Xt (kết hợp bộ sinh tiến và lùi) "
                "rồi so sánh với phân phối thực tế.\n"
                "- Quy trình 5 bước của phép kiểm định (Algorithm 1 ở bậc 1) "
                "ở mức khái quát và ý nghĩa các siêu tham số chính.",
                "- Các chứng minh định lý phức tạp (Định lý 1, Định lý 2, "
                "cận trên sai số xấp xỉ MDN, Định lý giới hạn trung tâm "
                "Martingale, điều kiện metric entropy).\n"
                "- Khai triển chi tiết các công thức hàm đặc trưng có điều "
                "kiện CCF và ma trận hiệp phương sai (Equations 2-13).\n"
                "- Thuật toán kiểm định tuần tự chọn bậc k > 1 và so sánh "
                "chuyên sâu toàn bộ các mô hình trong Bảng 1 & Bảng 2 của "
                "bài báo.",
            ],
        ],
        widths_cm=[8.3, 8.35],
        bold_first_col=False,
    )

    add_h2(
        doc,
        "1.4. Phát biểu bài toán kiểm định, Trực giác MDN và Quy trình 5 bước",
    )
    add_body(
        doc,
        [
            ("Bài toán đặt câu hỏi trực quan: "),
            (
                '"Liệu tương lai Xt+1 có thực sự độc lập với quá khứ khi đã '
                'biết hiện tại Xt hay không?"',
                {"italic": True},
            ),
            (" Xét chuỗi thời gian d-chiều dừng chặt X"),
            ("t", {"sub": True}),
            (" với toàn bộ lịch sử quan sát đến thời điểm t là I"),
            ("t", {"sub": True}),
            (" = {X"),
            ("t", {"sub": True}),
            (", X"),
            ("t-1", {"sub": True}),
            (", ...}. Với mọi x thuộc không gian d chiều và mọi t > 0, "
             "cặp giả thuyết được phát biểu như sau:"),
        ],
    )

    mathml_eq3 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>H</mi><mn>0</mn></msub><mo>:</mo>"
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub>"
        "<mo>&#x2264;</mo><mi>x</mi><mo>&#x2223;</mo>"
        "<msub><mi>I</mi><mi>t</mi></msub><mo>)</mo>"
        "<mo>=</mo>"
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub>"
        "<mo>&#x2264;</mo><mi>x</mi><mo>&#x2223;</mo>"
        "<msub><mi>X</mi><mi>t</mi></msub><mo>)</mo></math>"
    )
    registry.add_display(doc, mathml_eq3, number=3)

    mathml_eq4 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>H</mi><mi>A</mi></msub><mo>:</mo>"
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub>"
        "<mo>&#x2264;</mo><mi>x</mi><mo>&#x2223;</mo>"
        "<msub><mi>I</mi><mi>t</mi></msub><mo>)</mo>"
        "<mo>&#x2260;</mo>"
        "<mi>P</mi><mo>(</mo>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub>"
        "<mo>&#x2264;</mo><mi>x</mi><mo>&#x2223;</mo>"
        "<msub><mi>X</mi><mi>t</mi></msub><mo>)</mo></math>"
    )
    registry.add_display(doc, mathml_eq4, number=4)

    add_bullet(
        doc,
        [
            ("Mô hình sinh Mixture Density Network (MDN): ", {"bold": True}),
            ("Kết hợp mạng nơ-ron sâu (DNN) và mô hình hỗn hợp Gaussian "
             "(GMM) để học phân phối có điều kiện nhiều chiều (phân rã lần "
             "lượt từng chiều theo quy tắc dây chuyền xác suất)."),
        ],
    )
    add_bullet(
        doc,
        [
            ("Cơ chế kết hợp tiến - lùi (Doubly Robust): ", {"bold": True}),
            ("Kết hợp đồng thời bộ sinh tiến (X"),
            ("t", {"sub": True}),
            (" theo X"),
            ("t-1", {"sub": True}),
            (") và bộ sinh lùi (X"),
            ("t-1", {"sub": True}),
            (" theo X"),
            ("t", {"sub": True}),
            (") nhằm triệt tiêu sai số thiên vị khi dùng mạng nơ-ron thay cho "
             "công thức xác suất cổ điển."),
        ],
    )
    add_bullet(
        doc,
        [
            ("Quy trình 5 bước khái quát (Algorithm 1 ở bậc 1): ",
             {"bold": True}),
            ("Bước 1 (Cross-fitting): chia chuỗi thành L đoạn không giao nhau; "
             "Bước 2: huấn luyện MDN tiến-lùi và sinh M mẫu giả lập trên đoạn "
             "kiểm tra; Bước 3: tính thống kê sai lệch CCF S^ trên B cặp "
             "vector chiếu ngẫu nhiên và độ trễ đến Q; Bước 4: dùng "
             "High-dimensional Multiplier Bootstrap tìm ngưỡng c_alpha (hoặc "
             "p-value); Bước 5: chấp nhận H0 nếu S^ <= c_alpha (p-value > "
             "alpha với alpha = 0.05), ngược lại bác bỏ H0."),
        ],
    )

    add_h2(
        doc,
        "1.5. Đối chiếu Repo gốc (markov_test), chốt kịch bản mẫu và "
        "chuẩn bàn giao",
    )
    add_body(
        doc,
        [
            ("Qua rà soát mã nguồn cục bộ Tiểu luận/markov_test/, repo chứa "
             "hai nhánh hàm cho hai bối cảnh khác nhau (Bảng 2) và sự khác "
             "biệt chi tiết về Input - Processing - Output giữa bài báo và "
             "code thực tế được tổng hợp ở Bảng 3:"),
        ],
    )
    add_data_table(
        doc,
        ["Nhánh mã nguồn", "Tập tin & Hàm chính", "Phạm vi sử dụng"],
        [
            [
                "Nhánh MDN (Đúng bài báo Zhou et al., 2023)",
                "markov_test/REAL.py (real_cv, real); MDN_VAR_CV.py, "
                "MDN_SHRED_CV.py, MDN_MARCH_CV.py (simulate_cv, simulate); "
                "các script mdn_*_run_cv.py",
                "Kiểm định tính chất Markov bằng mạng sinh MDN tiến-lùi "
                "cho chuỗi thời gian đơn (hoặc dữ liệu mô phỏng). Đây là "
                "nhánh dùng cho tiểu luận.",
            ],
            [
                "Nhánh QRF / MDP đa quỹ đạo (Kế thừa)",
                "markov_test/_core_test_fun.py (test, selectOrder)",
                "Dùng Random Forests cho bài toán MDP nhiều quỹ đạo dạng "
                "[X, A]. Không sử dụng cho phần kiểm định bằng mô hình sinh "
                "MDN.",
            ],
        ],
        widths_cm=[4.2, 6.2, 6.25],
    )

    add_body(doc, [("", {"size": 4.0})])
    add_data_table(
        doc,
        [
            "Thành phần",
            "Chuẩn Bài báo (Algorithm 1 & Sec 3-5)",
            "Thực tế trong Repo Code (markov_test/)",
        ],
        [
            [
                "Input: Dữ liệu",
                "Chuỗi thời gian {Xt} độ dài T, số chiều d.",
                "- REAL.py (real_cv, real): Nhận mảng NumPy 2D series shape "
                "(T, d) (ví dụ 7cityMonth.dat có shape (540, 7)).\n"
                "- MDN_*_CV.py: Tự sinh chuỗi mô phỏng từ seed và config.\n"
                "- _core_test_fun.py & mdn_real3_run_cv.py: Dùng Python list "
                "dài N gồm cặp [X, A], không dùng mảng 3D [N, T, d].",
            ],
            [
                "Input: Siêu tham số",
                "L = 3, B = 1000, M = 100, Q = 10; G chọn qua CV; "
                "alpha = 0.05 dùng ở Step 4-5.",
                "Truyền qua config (Setting): test_lag=1, L=3, B=1000 "
                "(riêng _core_test_fun.py mặc định B=200), M=100, Q=10, "
                "lr=0.005, num_h (20 hoặc 40), n_iter=6000, cv_numk=[1,3,5,7]. "
                "Hàm real(), simulate(), test() không nhận tham số alpha.",
            ],
            [
                "Processing",
                "Chia L đoạn, huấn luyện MDN tiến-lùi, sinh M bản sao, tính "
                "S^ và bootstrap ngưỡng tới hạn.",
                "1. Chạy real_cv / simulate_cv chọn (k_forward, k_backward).\n"
                "2. Chia L đoạn, huấn luyện MDN tiến-lùi từng chiều 1..d, "
                "sinh M mẫu giả lập.\n"
                "3. Tính thống kê S và gọi bootstrap_p_value ra pValues.",
            ],
            [
                "Output",
                "Thống kê S^, ngưỡng c_alpha, kết luận bác bỏ H0 nếu "
                "S^ > c_alpha.",
                "- real(), simulate(), test() chỉ trả về duy nhất pValues "
                "(không trả S^ hay c_alpha ra ngoài).\n"
                "- So sánh pValues với alpha = 0.05 thực hiện ở ngoài hàm.",
            ],
        ],
        widths_cm=[3.15, 5.5, 8.0],
    )

    add_bullet(
        doc,
        [
            ("Chốt kịch bản test bậc 1 gọn nhẹ nhất: ", {"bold": True}),
            ("Bộ dữ liệu Temperature (data/7cityMonth.dat, shape (540, 7), "
             "đã khử mùa vụ 12 tháng theo mdn_real1_run_cv.py) chạy qua "
             "real_cv(config, series) rồi real(config, series) với "
             "config.test_lag = 1 (kết hợp đối chứng với kịch bản mô phỏng "
             "VAR(3) của bài báo ở Chặng 3)."),
        ],
    )
    add_bullet(
        doc,
        [
            ("Chuẩn Input & Pipeline bàn giao cho Thành viên 3 (Domain mới): ",
             {"bold": True}),
            ("Mảng NumPy 2D series shape (T, d) đã làm sạch (hàng là T mốc "
             "thời gian liên tiếp, cột là d biến liên tục); chạy cấu hình "
             "chuẩn test_lag=1, L=3, B=1000, M=100, Q=10, lr=0.005, num_h=40, "
             "n_iter=6000, cv_numk=[1, 3, 5, 7] qua real_cv rồi real để thu "
             "p-value."),
        ],
    )


def add_stage2_part(
        doc: Document,
        registry: EquationRegistry,
        ds: dict,
        s200: dict) -> None:
    """Build Part 2 covering Stage 2 visual intuition and 200-seed Kaggle."""
    add_h1(
        doc,
        "Phần 2. Giai đoạn 2 - Ví dụ minh họa trực quan kiểm định "
        "Markov bậc 1",
    )
    add_h2(doc, "2.1. Thiết kế 2 chuỗi dữ liệu mô phỏng (d = 2, T = 600)")
    add_body(
        doc,
        [
            ("Để minh họa trực quan câu hỏi cốt lõi "),
            (
                '"Liệu tương lai Xt có thực sự độc lập với quá khứ xa Xt-2 '
                'khi đã biết hiện tại Xt-1 hay không?"',
                {"italic": True},
            ),
            (
                ", tôi mô phỏng 2 chuỗi vector 2 chiều có chiều dài T = 600 "
                "(loại bỏ 1.000 bước burn-in đầu để đạt trạng thái dừng, "
                "nhiễu chuẩn e_t ~ N(0, 0.5*I_2)):"
            ),
        ],
    )

    mathml_var1 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>X</mi><mi>t</mi></msub>"
        "<mo>=</mo>"
        "<msub><mi>A</mi><mn>1</mn></msub>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow></msub>"
        "<mo>+</mo><msub><mi>&#x03B5;</mi><mi>t</mi></msub>"
        "<mo>,</mo><mspace width='1em'/>"
        "<msub><mi>A</mi><mn>1</mn></msub><mo>=</mo>"
        "<mfenced open='[' close=']'><mtable>"
        "<mtr><mtd><mn>0.7</mn></mtd><mtd><mo>-</mo><mn>0.2</mn></mtd></mtr>"
        "<mtr><mtd><mn>0.2</mn></mtd><mtd><mn>0.6</mn></mtd></mtr>"
        "</mtable></mfenced></math>"
    )
    add_bullet(
        doc,
        [
            ("Chuỗi 1 - VAR(1) (Thỏa mãn H", {"bold": True}),
            ("0", {"bold": True, "sub": True}),
            (": Tính chất Markov bậc 1 đúng): ", {"bold": True}),
            (
                f"Bán kính phổ rho(A1) = "
                f"{ds['stage2']['var1']['spectral_radius']:.4f} < 1 (dừng chặt). "
                "Mọi thông tin quá khứ ảnh hưởng đến hiện tại đều đi qua X",
            ),
            ("t-1", {"sub": True}),
            ("."),
        ],
    )
    registry.add_display(doc, mathml_var1, number=5)

    mathml_var2 = (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        "<msub><mi>X</mi><mi>t</mi></msub>"
        "<mo>=</mo>"
        "<msub><mi>B</mi><mn>1</mn></msub>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>-</mo><mn>1</mn></mrow></msub>"
        "<mo>+</mo>"
        "<msub><mi>B</mi><mn>2</mn></msub>"
        "<msub><mi>X</mi><mrow><mi>t</mi><mo>-</mo><mn>2</mn></mrow></msub>"
        "<mo>+</mo><msub><mi>&#x03B5;</mi><mi>t</mi></msub>"
        "<mo>,</mo><mspace width='0.8em'/>"
        "<msub><mi>B</mi><mn>1</mn></msub><mo>=</mo>"
        "<mfenced open='[' close=']'><mtable>"
        "<mtr><mtd><mn>0.25</mn></mtd><mtd><mo>-</mo><mn>0.1</mn></mtd></mtr>"
        "<mtr><mtd><mn>0.1</mn></mtd><mtd><mn>0.25</mn></mtd></mtr>"
        "</mtable></mfenced><mo>,</mo><mspace width='0.5em'/>"
        "<msub><mi>B</mi><mn>2</mn></msub><mo>=</mo>"
        "<mfenced open='[' close=']'><mtable>"
        "<mtr><mtd><mo>-</mo><mn>0.55</mn></mtd><mtd><mn>0.2</mn></mtd></mtr>"
        "<mtr><mtd><mo>-</mo><mn>0.2</mn></mtd><mtd><mo>-</mo><mn>0.55</mn></mtd>"
        "</mtable></mfenced></math>"
    )
    add_bullet(
        doc,
        [
            ("Chuỗi 2 - VAR(2) (Vi phạm H", {"bold": True}),
            ("0", {"bold": True, "sub": True}),
            (": Phụ thuộc trực tiếp vào X", {"bold": True}),
            ("t-2", {"bold": True, "sub": True}),
            ("): ", {"bold": True}),
            (
                f"Bán kính phổ của ma trận bạn đồng hành là rho = "
                f"{ds['stage2']['var2']['spectral_radius']:.4f} < 1 (dừng chặt), "
                "nhưng ma trận trễ bậc 2 (B2) có biên độ lớn, tạo phụ thuộc "
                "mạnh vào X",
            ),
            ("t-2", {"sub": True}),
            (" ngay cả khi đã biết X"),
            ("t-1", {"sub": True}),
            ("."),
        ],
    )
    registry.add_display(doc, mathml_var2, number=6)

    add_figure(
        doc,
        "fig1_stage2_trajectories.png",
        "Hình 1. Quỹ đạo 150 bước đầu của Chuỗi 1 VAR(1) và Chuỗi 2 VAR(2) "
        "(seed = 2026).",
    )

    add_h2(doc, "2.2. Trực giác so sánh mẫu sinh và kết quả 200 seeds Kaggle")
    add_figure(
        doc,
        "fig2_stage2_markov_intuition.png",
        "Hình 2. So sánh mẫu giả lập từ X(t-1) với thực tế (trên) và phần dư "
        "theo X(t-2) (dưới).",
    )

    v1_c = ds["stage2"]["var1"]["resid_vs_lag2_corr"]
    v2_c = ds["stage2"]["var2"]["resid_vs_lag2_corr"]
    s200_v1 = s200["Stage2_VAR1_Markov"]
    s200_v2 = s200["Stage2_VAR2_NonMarkov"]

    add_bullet(
        doc,
        [
            ("Trực giác phần dư (seed = 2026): ", {"bold": True}),
            (
                f"Khi hồi quy Xt theo X(t-1), phần dư của VAR(1) không tương "
                f"quan với X(t-2) (chiều 1: r = {v1_c[0]['r']:.4f}, "
                f"p = {v1_c[0]['p_value']:.4f}; chiều 2: r = {v1_c[1]['r']:.4f}, "
                f"p = {v1_c[1]['p_value']:.4f}). Ngược lại, phần dư của VAR(2) "
                f"có xu hướng nghịch chiều rất mạnh theo X(t-2) (chiều 1: "
                f"r = {v2_c[0]['r']:.4f}, p = {v2_c[0]['p_value']:.2e}; "
                f"chiều 2: r = {v2_c[1]['r']:.4f}, "
                f"p = {v2_c[1]['p_value']:.2e})."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Kết quả kiểm định MDN qua 200 seeds độc lập trên Kaggle: ",
             {"bold": True}),
            (
                f"Ở mức ý nghĩa alpha = 0.05, VAR(1) đạt tỷ lệ bác bỏ thực "
                f"nghiệm {s200_v1['reject_rate'] * 100:.1f}% "
                f"({s200_v1['n_reject_h0']}/200 seeds, kiểm soát đúng sai lầm "
                f"loại I quanh 5%, p trung bình {s200_v1['mean_p']:.4f} +/- "
                f"{s200_v1['std_p']:.4f}), trong khi VAR(2) đạt lực kiểm định "
                f"{s200_v2['reject_rate'] * 100:.1f}% "
                f"({s200_v2['n_reject_h0']}/200 seeds bác bỏ H0, toàn bộ 200 "
                f"seeds đều có p = 0.0000)."
            ),
        ],
    )

    add_data_table(
        doc,
        [
            "Chỉ số đánh giá (Giai đoạn 2)",
            "Chuỗi 1: VAR(1) (T = 600, d = 2)",
            "Chuỗi 2: VAR(2) (T = 600, d = 2)",
        ],
        [
            [
                "Bán kính phổ dừng",
                f"{ds['stage2']['var1']['spectral_radius']:.4f} (< 1)",
                f"{ds['stage2']['var2']['spectral_radius']:.4f} (< 1)",
            ],
            [
                "MSE hồi quy 1-bước (seed = 2026)",
                f"{ds['stage2']['var1']['mse_var1_fit']:.4f} "
                f"(R2 = {ds['stage2']['var1']['r2_var1_fit_per_dim'][0]:.4f}, "
                f"{ds['stage2']['var1']['r2_var1_fit_per_dim'][1]:.4f})",
                f"{ds['stage2']['var2']['mse_var1_fit']:.4f} "
                f"(R2 = {ds['stage2']['var2']['r2_var1_fit_per_dim'][0]:.4f}, "
                f"{ds['stage2']['var2']['r2_var1_fit_per_dim'][1]:.4f})",
            ],
            [
                "Tương quan phần dư vs. X(t-2) (C1 / C2)",
                f"{v1_c[0]['r']:.4f} (p={v1_c[0]['p_value']:.4f}) / "
                f"{v1_c[1]['r']:.4f} (p={v1_c[1]['p_value']:.4f})",
                f"{v2_c[0]['r']:.4f} (p={v2_c[0]['p_value']:.2e}) / "
                f"{v2_c[1]['r']:.4f} (p={v2_c[1]['p_value']:.2e})",
            ],
            [
                "Thống kê MDN S^ / c_0.05 (TB 200 seeds)",
                f"{s200_v1['mean_s_hat']:.4f} / {s200_v1['mean_c_alpha']:.4f}",
                f"{s200_v2['mean_s_hat']:.4f} / {s200_v2['mean_c_alpha']:.4f}",
            ],
            [
                "MDN p-value (TB +/- ĐLC; Trung vị [IQR])",
                f"{s200_v1['mean_p']:.4f} +/- {s200_v1['std_p']:.4f}; "
                f"{s200_v1['median_p']:.4f} "
                f"[{s200_v1['q25_p']:.4f} - {s200_v1['q75_p']:.4f}]",
                "0.0000 +/- 0.0000; 0.0000 [0.0000 - 0.0000]",
            ],
            [
                "Thời gian TB mỗi seed (CV / Test)",
                f"{s200_v1['mean_cv_sec']:.2f}s / "
                f"{s200_v1['mean_test_sec']:.2f}s",
                f"{s200_v2['mean_cv_sec']:.2f}s / "
                f"{s200_v2['mean_test_sec']:.2f}s",
            ],
            [
                "Tỷ lệ bác bỏ H0 (200 seeds) & Kết luận",
                f"{s200_v1['reject_rate'] * 100:.1f}% "
                f"({s200_v1['n_reject_h0']}/200) "
                "- Chấp nhận H0 (Sai lầm loại I ổn định)",
                f"{s200_v2['reject_rate'] * 100:.1f}% "
                f"({s200_v2['n_reject_h0']}/200) "
                "- Bác bỏ H0 (Lực kiểm định 100%)",
            ],
        ],
        widths_cm=[5.35, 5.65, 5.65],
    )

    add_figure(
        doc,
        "fig6_kaggle_200_seeds_results.png",
        "Hình 3. Tỷ lệ bác bỏ H0 và phân phối p-value trên 200 seeds Kaggle "
        "(VAR(1) và VAR(2)).",
    )


def add_stage3_part(doc: Document, ds: dict, s3: dict) -> None:
    """Build Part 3 covering Stage 3 environment fixes and paper repro."""
    add_h1(
        doc,
        "Phần 3. Giai đoạn 3 - Xử lý môi trường và Tái lập code bài báo gốc "
        "(markov_test)",
    )
    add_h2(doc, "3.1. Xử lý tương thích môi trường và kiểm chứng lõi thống kê")
    add_bullet(
        doc,
        [
            ("Vấn đề thư viện kế thừa: ", {"bold": True}),
            (
                "Repo gốc yêu cầu Python 3.6, tensorflow 2.1.3, scikit-learn "
                "0.23.2 và tensorflow_probability; trên scikit-learn mới file "
                "_QRF.py lỗi import sklearn.ensemble.forest (dù nhánh QRF "
                "không dùng cho MDN). Ngoài ra hàm real() gốc có lỗi biến "
                "x_fake_ls_new chưa khởi tạo khi x_dims = 1."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Giải pháp triển khai (markov_test_kaggle.py): ", {"bold": True}),
            (
                "Cài đặt lại mạng MDN 1 tầng ẩn và quy tắc dây chuyền đa chiều "
                "bằng biến thuần TensorFlow 2.x (float64) biên dịch đồ thị "
                "@tf.function, thay scipy.linalg.sqrtm bằng phân rã trị riêng "
                "đối xứng scipy.linalg.eigh (cắt ngưỡng >= 0) để loại bỏ sai "
                "số phần ảo, đồng thời vá lỗi biên d = 1."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Kiểm chứng tương đương toán học: ", {"bold": True}),
            (
                "Kiểm thử đơn vị trên Python 3.14 (scripts/test_local_pipeline.py) "
                "so sánh trực tiếp compute_s_hat và compute_sigma_q với S_hat "
                "và Sigma_q trích từ _core_test_fun.py cho sai số tuyệt đối "
                "lớn nhất bằng 0.00e+00."
            ),
        ],
    )

    add_h2(
        doc,
        "3.2. Kết quả tái lập 2 kịch bản mẫu của tác giả trên Kaggle "
        "(test_lag = 1)",
    )
    add_figure(
        doc,
        "fig3_stage3_temp_7city.png",
        "Hình 4. Dữ liệu nhiệt độ 7 thành phố Đông Trung Quốc (7cityMonth.dat) "
        "trước và sau khi khử mùa vụ 12 tháng.",
    )

    r_temp = s3["Stage3_Temp_7City"]
    r_var3 = s3["Stage3_VAR3_PaperSeed0"]
    t_std = ds["stage3"]["temperature_7city"]["clean_std"]
    v3_c = ds["stage3"]["paper_var3_seed0"]["resid_vs_lag2_corr"]
    v3_rho = ds["stage3"]["paper_var3_seed0"]["spectral_radius"]

    add_bullet(
        doc,
        [
            ("Kịch bản 3A - Temperature (7cityMonth.dat, T = 540, d = 7, "
             "num_h = 40): ", {"bold": True}),
            (
                f"Khử mùa vụ 12 tháng theo đúng mdn_real1_run_cv.py (45 năm, "
                f"0 NaN; bài báo báo cáo cỡ mẫu T = 528 trong khi file dữ liệu "
                f"trong repo có 540 dòng, độ lệch chuẩn sau khử mùa vụ từ "
                f"{min(t_std):.4f} đến {max(t_std):.4f}). Chạy trên Kaggle chọn "
                f"k_forward = {r_temp['k_forward']}, k_backward = "
                f"{r_temp['k_backward']}, S^ = {r_temp['s_hat']:.4f} <= c_0.05 "
                f"= {r_temp['c_alpha']:.4f}, p-value = {r_temp['p_value']:.3f} "
                f"(> 0.05) -> Chấp nhận H0 (thời gian {r_temp['total_sec']:.2f}s). "
                "Kết luận khớp hoàn toàn với Bảng 2 của bài báo (p = 0.110; "
                "chênh lệch trị số nhỏ hợp lý do khác runtime TF 2.21.0 vs "
                "TF 2.1.3 và nhiễu lấy mẫu Monte Carlo)."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Kịch bản 3B - Model 1 VAR(3) (seed = 0, T = 500, d = 3, "
             "num_h = 20): ", {"bold": True}),
            (
                f"Tái lập chính xác hàm generate_time_series của MDN_VAR_CV.py "
                f"(bán kính phổ rho = {v3_rho:.4f} < 1; phần dư 1-bước tương "
                f"quan mạnh với X(t-2): r = {v3_c[0]['r']:.4f}, "
                f"{v3_c[1]['r']:.4f}, {v3_c[2]['r']:.4f}). "
                f"Chạy trên Kaggle chọn k_forward = {r_var3['k_forward']}, "
                f"k_backward = {r_var3['k_backward']}, S^ = {r_var3['s_hat']:.4f} "
                f"> c_0.05 = {r_var3['c_alpha']:.4f}, p-value = "
                f"{r_var3['p_value']:.3f} (<= 0.05) -> Bác bỏ H0 (thời gian "
                f"{r_var3['total_sec']:.2f}s), phát hiện đúng chuỗi bậc 3."
            ),
        ],
    )

    add_data_table(
        doc,
        [
            "Kịch bản Chặng 3 (test_lag = 1)",
            "Tham chiếu Bài báo",
            "k_fwd / k_bwd",
            "S^ / c_0.05 (Kaggle)",
            "p-value",
            "Kết luận (alpha = 0.05)",
        ],
        [
            [
                "3A: Temperature (7cityMonth.dat, T=540, d=7)",
                "p = 0.110 (Bảng 2, k=1)",
                f"{r_temp['k_forward']} / {r_temp['k_backward']}",
                f"{r_temp['s_hat']:.4f} / {r_temp['c_alpha']:.4f}",
                f"{r_temp['p_value']:.3f}",
                "Chấp nhận H0 (Khớp bài báo)",
            ],
            [
                "3B: Model 1 VAR(3) (seed=0, T=500, d=3)",
                "Bác bỏ H0 (K = 3 > 1)",
                f"{r_var3['k_forward']} / {r_var3['k_backward']}",
                f"{r_var3['s_hat']:.4f} / {r_var3['c_alpha']:.4f}",
                f"{r_var3['p_value']:.3f}",
                "Bác bỏ H0 (Đúng bậc 3)",
            ],
        ],
        widths_cm=[4.2, 2.7, 1.9, 2.7, 1.6, 3.55],
    )


def add_stage4_part(doc: Document, s200: dict, s3: dict) -> None:
    """Build Part 4 covering statistical interpretation and team handoffs."""
    s200_v1 = s200["Stage2_VAR1_Markov"]
    s200_v2 = s200["Stage2_VAR2_NonMarkov"]
    r_temp = s3["Stage3_Temp_7City"]
    r_var3 = s3["Stage3_VAR3_PaperSeed0"]

    add_h1(
        doc,
        "Phần 4. Giai đoạn 4 - Ý nghĩa thống kê kết quả Paper gốc và "
        "Điểm bàn giao",
    )
    add_h2(doc, "4.1. Giải thích ý nghĩa thống kê của các đầu ra kiểm định")
    add_bullet(
        doc,
        [
            ("Thống kê S^ và ngưỡng tới hạn c_alpha: ", {"bold": True}),
            (
                f"S^ đo mức sai lệch lớn nhất (chuẩn vô cùng trên B = 1000 "
                f"vector chiếu ngẫu nhiên và các trễ q = 1..10) giữa phân phối "
                f"thực tế và phân phối giả lập theo giả thiết Markov bậc 1. "
                f"Khi H0 đúng, S^ chỉ dao động do nhiễu hữu hạn và nằm dưới "
                f"ngưỡng Multiplier Bootstrap c_0.05 (VAR(1): TB "
                f"{s200_v1['mean_s_hat']:.4f} < {s200_v1['mean_c_alpha']:.4f}; "
                f"Temperature: {r_temp['s_hat']:.4f} <= "
                f"{r_temp['c_alpha']:.4f}). Ngược lại, khi tồn tại phụ thuộc "
                f"bậc cao hơn 1, sai lệch hệ thống đẩy S^ vượt c_0.05 (VAR(2): "
                f"TB {s200_v2['mean_s_hat']:.4f} > "
                f"{s200_v2['mean_c_alpha']:.4f}; VAR(3): "
                f"{r_var3['s_hat']:.4f} > {r_var3['c_alpha']:.4f})."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Giá trị p-value, sai lầm loại I và lực kiểm định: ",
             {"bold": True}),
            (
                f"Dưới H0 đúng (VAR(1), 200 seeds), phân phối p-value trải đều "
                f"gần phân phối đều U(0, 1) (trung bình {s200_v1['mean_p']:.4f}, "
                f"trung vị {s200_v1['median_p']:.4f}, IQR "
                f"[{s200_v1['q25_p']:.4f} - {s200_v1['q75_p']:.4f}]), giữ tỷ lệ "
                f"bác bỏ nhầm (sai lầm loại I) ở mức "
                f"{s200_v1['reject_rate'] * 100:.1f}%, khớp sát ngưỡng danh "
                f"nghĩa 5%. Dưới HA đúng (VAR(2) và VAR(3)), p-value co cụm sát "
                f"0 (VAR(2) đạt lực kiểm định "
                f"{s200_v2['reject_rate'] * 100:.1f}%; VAR(3) seed=0 đạt "
                f"p = {r_var3['p_value']:.3f} <= 0.05)."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Vai trò Cross-Validation và giới hạn sai lệch khi tái lập: ",
             {"bold": True}),
            (
                "Tham số số thành phần hỗn hợp G trong cv_numk = [1, 3, 5, 7] "
                "được chọn tự động để cân bằng độ linh hoạt khớp phân phối "
                "nhiều chiều (ví dụ k = 7 trên bộ 7 chiều 7cityMonth.dat) và "
                "tránh overfitting trên chuỗi ngắn (T ~ 500). Chênh lệch trị số "
                "p-value cục bộ khi chạy lại (0.203 so với 0.110 trên "
                "7cityMonth.dat) bắt nguồn từ khác biệt bộ sinh ngẫu nhiên và "
                "lịch sử tối ưu TF 2.21.0 so với TF 2.1.3 gốc, nhưng không làm "
                "thay đổi kết luận kiểm định."
            ),
        ],
    )

    add_h2(doc, "4.2. Điểm bàn giao phối hợp với Thành viên 1 và Thành viên 3")
    add_bullet(
        doc,
        [
            ("Bàn giao cho Thành viên 1 (Lý thuyết & Biên tập tổng thể): ",
             {"bold": True}),
            (
                "Cung cấp kết quả 200 seeds (VAR(1) vs VAR(2)), hai kịch bản "
                "tái lập paper (Temperature và VAR(3)) cùng trực giác hai pha "
                "(lát cắt Xt | Xt-1 và phần dư theo Xt-2 trong Hình 2) để ghép "
                "mạch lạc với phần mô hình hóa chuỗi Markov và filtering từ "
                "video."
            ),
        ],
    )
    add_bullet(
        doc,
        [
            ("Bàn giao cho Thành viên 3 (Domain mới & Đối chiếu kết quả): ",
             {"bold": True}),
            (
                "Cung cấp chuẩn input 2D (T, d) đã làm sạch (Mục 1.5), module "
                "kaggle/markov_test_kaggle.py đã vá tương thích TF 2.x và cấu "
                "hình chuẩn (test_lag=1, L=3, B=1000, M=100, Q=10, lr=0.005, "
                "num_h=40, n_iter=6000, cv_numk=[1, 3, 5, 7]) để Thành viên 3 "
                "tự triển khai kiểm định trên dữ liệu Domain mới và đối chiếu "
                "với kết quả paper gốc ở Phần 3."
            ),
        ],
    )


def verify_no_long_dashes(docx_path: str) -> None:
    """Assert zero en-dash or em-dash characters exist in document XML."""
    with zipfile.ZipFile(docx_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml"):
                content = zf.read(name).decode("utf-8", errors="ignore")
                if "\u2013" in content or "\u2014" in content:
                    raise AssertionError(
                        f"Found forbidden en/em-dash in {name}"
                    )
    print("[PASS] Verified zero en-dash/em-dash characters in DOCX XML.")


def build_report() -> None:
    """Assemble and save the unified 4-stage Member 2 Word report."""
    ds, s200, s3 = load_verified_summaries()
    doc = Document()

    sec = doc.sections[0]
    sec.page_width = Cm(21.01)
    sec.page_height = Cm(29.69)
    sec.left_margin = Cm(2.29)
    sec.right_margin = Cm(2.03)
    sec.top_margin = Cm(2.03)
    sec.bottom_margin = Cm(2.03)
    configure_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    p_eye = doc.add_paragraph()
    p_eye.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eye.paragraph_format.space_before = Pt(0)
    p_eye.paragraph_format.space_after = Pt(3)
    add_run(
        p_eye,
        "DS101 - THỐNG KÊ VÀ XÁC SUẤT CHUYÊN SÂU",
        size_pt=11.0,
        bold=True,
        color=BLUE,
    )

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(8)
    add_run(
        p_title,
        "BÁO CÁO TỔNG HỢP 4 GIAI ĐOẠN - THÀNH VIÊN 2: CHỐT SCOPE, "
        "MINH HỌA TRỰC QUAN VÀ TÁI LẬP KIỂM ĐỊNH MARKOV BẬC 1",
        size_pt=14.5,
        bold=True,
        color=NAVY,
    )

    add_kv_table(
        doc,
        [
            (
                "Người thực hiện",
                "Thành viên 2 (Hoàn thiện trọn vẹn Giai đoạn 1, 2, 3 và 4 "
                "theo phân công nhóm; tách bạch phần Domain mới của Thành "
                "viên 3).",
            ),
            (
                "Bài báo tham chiếu",
                "Zhou, Y., Shi, C., Li, L., & Yao, Q. (2023). Testing for the "
                "Markov property in time series via deep conditional "
                "generative learning. JRSSB, 85(4), 1204-1222.",
            ),
            (
                "Mã nguồn & Môi trường",
                "https://github.com/yunzhe-zhou/markov_test (bản cục bộ "
                "Tiểu luận/markov_test/); tái lập trên Kaggle CPU Kernel "
                "(TensorFlow 2.21.0, @tf.function float64) với cấu hình "
                "test_lag=1, L=3, B=1000, M=100, Q=10, lr=0.005, n_iter=6000, "
                "cv_numk=[1, 3, 5, 7].",
            ),
            (
                "Quy mô thực nghiệm",
                "Giai đoạn 2: chạy 200/200 seeds độc lập cho VAR(1) và VAR(2) "
                "trên Kaggle; Giai đoạn 3: tái lập 2 kịch bản mẫu của tác giả "
                "(Temperature 7cityMonth.dat và Model 1 VAR(3) seed=0).",
            ),
        ],
        widths_cm=[4.5, 12.15],
    )

    registry = EquationRegistry()
    add_stage1_part(doc, registry)
    add_stage2_part(doc, registry, ds, s200)
    add_stage3_part(doc, ds, s3)
    add_stage4_part(doc, s200, s3)

    eq_style = EquationStyle(
        font_family="Times New Roman",
        font_size_pt=11.0,
        number_font_size_pt=11.0,
    )
    opts = ExportOptions(
        target="omml",
        omml=OmmlOptions(font_family="Cambria Math"),
        style=eq_style,
        numbering=NumberingOptions(
            number_format="(1)",
            sequence_name="Eq",
        ),
    )
    registry.save(doc, OUT_DOCX, opts)
    verify_no_long_dashes(OUT_DOCX)
    print("Saved DOCX cleanly:", OUT_DOCX)


if __name__ == "__main__":
    build_report()
