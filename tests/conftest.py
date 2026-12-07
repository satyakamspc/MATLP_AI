"""Pytest fixtures and synthetic PDF generators for Module 1 tests."""

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from io import BytesIO
from pathlib import Path

import docx
import pptx
from pptx.util import Inches, Pt
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api.dependencies import get_rate_limiter
from backend.core.config import Settings
from backend.db.session import clear_database_managers
from backend.main import create_app
from backend.storage.local import LocalFilesystemStorage


def run_alembic_upgrade(database_url: str) -> None:
    """Apply Alembic migrations cleanly to an isolated test database."""
    cfg = AlembicConfig(str(Path(__file__).resolve().parent.parent / "backend" / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    alembic_command.upgrade(cfg, "head")


def make_png_bytes(width: int = 240, height: int = 120, color: tuple[int, int, int] = (40, 110, 200)) -> bytes:
    """Create a valid PNG image in memory."""
    img = Image.new("RGB", (width, height), color=(245, 248, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, width - 10, height - 10], outline=color, width=4)
    draw.line([10, 10, width - 10, height - 10], fill=color, width=3)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_academic_pdf_bytes() -> bytes:
    """Generate a 2-page synthetic academic PDF with headings, text, lists, image+caption, and 2-column page."""
    doc = pymupdf.open()
    doc.set_metadata({"title": "Neural Machine Translation Foundations", "author": "Dr. A. Researcher"})

    # Page 1: Title, Section 1, Paragraph, Image + Caption, Subsection 1.1 + List
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 70), "Neural Machine Translation Foundations", fontsize=20, fontname="helv")
    p1.insert_text((72, 115), "1. Introduction", fontsize=15, fontname="helv")
    p1.insert_text(
        (72, 145),
        "Sequence-to-sequence models map variable-length source sentences into target languages\n"
        "while preserving technical terminology and structural context across paragraphs.",
        fontsize=11,
        fontname="helv",
    )

    png_bytes = make_png_bytes(300, 140)
    p1.insert_image(pymupdf.Rect(140, 210, 440, 350), stream=png_bytes)
    p1.insert_text(
        (140, 372),
        "Figure 1: Encoder-decoder attention architecture for academic text.",
        fontsize=10,
        fontname="helv",
    )

    p1.insert_text((72, 430), "1.1 Core Principles", fontsize=14, fontname="helv")
    p1.insert_text((84, 460), "- Context preservation across chapters", fontsize=11, fontname="helv")
    p1.insert_text((84, 482), "- Consistent domain glossary enforcement", fontsize=11, fontname="helv")

    # Page 2: Full-width heading + two-column layout (using insert_textbox so columns stay cleanly bounded)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 70), "2. Experimental Setup", fontsize=15, fontname="helv")
    # Left column blocks (x: 60..270)
    p2.insert_textbox(pymupdf.Rect(60, 120, 270, 190), "Left column top paragraph describing dataset splits.", fontsize=11, fontname="helv")
    p2.insert_textbox(pymupdf.Rect(60, 220, 270, 290), "Left column bottom paragraph detailing hyperparameters.", fontsize=11, fontname="helv")
    # Right column blocks (x: 325..535)
    p2.insert_textbox(pymupdf.Rect(325, 120, 535, 190), "Right column top paragraph reporting BLEU scores.", fontsize=11, fontname="helv")
    p2.insert_textbox(pymupdf.Rect(325, 220, 535, 290), "Right column bottom paragraph summarizing error analysis.", fontsize=11, fontname="helv")

    data = doc.tobytes()
    doc.close()
    return data


def build_scanned_pdf_bytes() -> bytes:
    """Generate a 1-page PDF containing only a large raster image and no text layer."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    scan_png = make_png_bytes(500, 700, color=(90, 90, 90))
    page.insert_image(pymupdf.Rect(30, 30, 565, 812), stream=scan_png)
    data = doc.tobytes()
    doc.close()
    return data


def build_mixed_digital_and_scanned_pdf_bytes() -> bytes:
    """Generate a 2-page PDF where page 1 is digital text and page 2 is a full-page scan."""
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 80), "1. Digital Overview", fontsize=16, fontname="helv")
    p1.insert_text(
        (72, 120),
        "This first page contains native digital text and should not require OCR.",
        fontsize=11,
        fontname="helv",
    )

    p2 = doc.new_page(width=595, height=842)
    scan_png = make_png_bytes(500, 700, color=(70, 90, 120))
    p2.insert_image(pymupdf.Rect(30, 30, 565, 812), stream=scan_png)
    data = doc.tobytes()
    doc.close()
    return data


def build_encrypted_pdf_bytes() -> bytes:
    """Generate a password-protected PDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret course notes", fontsize=12)
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="student-secret",
        owner_pw="owner-secret",
    )
    doc.close()
    return data


def build_pdf_with_table_and_equation_bytes() -> bytes:
    """Generate a PDF containing a bordered 3x3 table, table caption, equation region, and prose."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 65), "1. Quantitative Results", fontsize=16, fontname="helv")

    # Draw a clean 3x3 bordered table so pdfplumber detects cells accurately
    x_cols = [72, 220, 370, 520]
    y_rows = [100, 130, 160, 190]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]))

    grid = [
        ["Model", "BLEU", "Language"],
        ["Granite-Base", "34.2", "Hindi"],
        ["Granite-Context", "39.8", "Odia"],
    ]
    for r_idx, row in enumerate(grid):
        for c_idx, cell in enumerate(row):
            page.insert_text((x_cols[c_idx] + 8, y_rows[r_idx] + 20), cell, fontsize=10, fontname="helv")

    page.insert_text((72, 212), "Table 1: Translation quality across target languages.", fontsize=10, fontname="helv")

    # Equation block and explanatory paragraph
    page.insert_text((110, 290), "L_total = a * L_ce + b * L_align  (1)", fontsize=12, fontname="helv")
    page.insert_text(
        (72, 330),
        "Equation (1) defines the combined training objective where a and b balance alignment.",
        fontsize=11,
        fontname="helv",
    )

    data = doc.tobytes()
    doc.close()
    return data


def build_academic_docx_bytes() -> bytes:
    """Generate a valid DOCX with headings, list items, image, caption, and table."""
    doc = docx.Document()
    doc.core_properties.title = "Linear Algebra Lecture Notes"
    doc.core_properties.author = "Prof. S. Rao"

    doc.add_heading("Linear Algebra Foundations", level=0)
    doc.add_heading("1. Vector Spaces", level=1)
    doc.add_paragraph("A vector space consists of vectors closed under addition and scalar multiplication.")
    doc.add_paragraph("Closure under addition", style="List Bullet")
    doc.add_paragraph("Scalar associativity", style="List Bullet")

    img_stream = BytesIO(make_png_bytes(200, 100))
    doc.add_picture(img_stream, width=docx.shared.Inches(2.5))
    doc.add_paragraph("Figure 1: Basis vectors in two dimensions.")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Property"
    table.cell(0, 1).text = "Meaning"
    table.cell(1, 0).text = "Rank"
    table.cell(1, 1).text = "Dimension of column space"

    out = BytesIO()
    doc.save(out)
    return out.getvalue()


def build_academic_pptx_bytes() -> bytes:
    """Generate a 2-slide PPTX with title, bullets, image, caption, table, and speaker notes."""
    prs = pptx.Presentation()
    prs.core_properties.title = "Operating Systems Deck"
    prs.core_properties.author = "Dr. K. Nair"

    # Slide 1: Title, bullets, image + caption, speaker notes
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = "Process Scheduling"
    tf = s1.placeholders[1].text_frame
    tf.text = "CPU scheduling selects runnable processes"
    p2 = tf.add_paragraph()
    p2.text = "Round-robin prevents starvation"
    p2.level = 1

    img_stream = BytesIO(make_png_bytes(220, 110))
    s1.shapes.add_picture(img_stream, Inches(5.2), Inches(1.8), width=Inches(3.0), height=Inches(1.5))
    cap_box = s1.shapes.add_textbox(Inches(5.2), Inches(3.45), Inches(3.0), Inches(0.5))
    cap_box.text_frame.text = "Figure 1: Ready queue diagram."

    notes1 = s1.notes_slide.notes_text_frame
    notes1.text = "Emphasize fairness vs throughput trade-offs during lecture."

    # Slide 2: Title + Table
    s2 = prs.slides.add_slide(prs.slide_layouts[5])
    s2.shapes.title.text = "Scheduler Comparison"
    tbl_shape = s2.shapes.add_table(2, 2, Inches(1.0), Inches(1.8), Inches(6.0), Inches(1.6))
    tbl = tbl_shape.table
    tbl.cell(0, 0).text = "Algorithm"
    tbl.cell(0, 1).text = "Preemptive"
    tbl.cell(1, 0).text = "FCFS"
    tbl.cell(1, 1).text = "No"

    out = BytesIO()
    prs.save(out)
    return out.getvalue()


def build_skewed_text_image_bytes(angle_deg: float = 4.0) -> bytes:
    """Generate a skewed synthetic document image for OpenCV preprocessing tests."""
    img = Image.new("RGB", (600, 300), color=(248, 248, 248))
    draw = ImageDraw.Draw(img)
    for y in range(60, 240, 32):
        draw.rectangle([50, y, 540, y + 10], fill=(25, 25, 25))
    rotated = img.rotate(angle_deg, expand=False, fillcolor=(248, 248, 248))
    buf = BytesIO()
    rotated.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def tmp_storage(tmp_path: Path) -> LocalFilesystemStorage:
    """Provide an isolated temporary local filesystem storage backend."""
    return LocalFilesystemStorage(base_dir=tmp_path)


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated test Settings wired to an Alembic-migrated per-test database."""
    db_url = f"sqlite+pysqlite:///{tmp_path / 'matlp_test.db'}"
    run_alembic_upgrade(db_url)
    get_rate_limiter().clear()
    settings = Settings(
        _env_file=None,
        app_name="MATLP_AI_TEST",
        app_env="test",
        log_level="WARNING",
        storage_root=tmp_path,
        chroma_persist_dir=tmp_path / "chroma",
        max_upload_size_mb=5,
        database_url=db_url,
        require_authentication=False,
        allow_legacy_header_auth=True,
        hide_inaccessible_as_404=False,
    )
    yield settings
    clear_database_managers()


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    """Provide a FastAPI TestClient wired with isolated temp storage."""
    app = create_app(settings=test_settings)
    return TestClient(app)
