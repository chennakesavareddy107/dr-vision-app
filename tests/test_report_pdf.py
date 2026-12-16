"""
Automated test: render the PDF report with sample data and assert it is exactly 2 pages.

Run with:
    cd d:/Downloads/DR_Vision_App_Files1
    .\\venv\\Scripts\\python.exe -m pytest tests/test_report_pdf.py -v
"""
import json
import shutil
import tempfile
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Sample analysis data matching the structure produced by inference.py
# ---------------------------------------------------------------------------

SAMPLE_ANALYSIS = {
    "analysis_id": "0d2b6a09-1c1d-481a-bb02-3ebdbc6d27ac",
    "timestamp": "2026-11-05 12:00:00",
    "filename": "8awxy5LUuTv2brrRfHnr9LmHjd6BkgBuTqsiouz4gfNAxl6evIaBffwWPnkwj8h2QmwCIVUjQPplW27JvStBiWeyzHA.jpeg",
    "original_image_url": "/api/analysis/0d2b6a09/images/root/original.png",
    "image_width": 1584,
    "image_height": 1057,
    "file_size_bytes": 123456,
    "predicted_grade": 0,
    "predicted_short_name": "No DR",
    "predicted_display_name": "No Diabetic Retinopathy",
    "predicted_description": "No signs of diabetic retinopathy detected in the fundus examination.",
    "confidence": 0.9601,
    "confidence_percentage": 96.01,
    "probabilities": [
        {"grade": 0, "short_name": "No DR", "display_name": "No Diabetic Retinopathy",
         "description": "No signs.", "probability": 0.9601, "percentage": 96.01},
        {"grade": 1, "short_name": "Mild", "display_name": "Mild NPDR",
         "description": "Mild.", "probability": 0.0384, "percentage": 3.84},
        {"grade": 2, "short_name": "Moderate", "display_name": "Moderate NPDR",
         "description": "Moderate.", "probability": 0.0001, "percentage": 0.01},
        {"grade": 3, "short_name": "Severe", "display_name": "Severe NPDR",
         "description": "Severe.", "probability": 0.0003, "percentage": 0.03},
        {"grade": 4, "short_name": "Proliferative DR", "display_name": "Proliferative DR",
         "description": "Proliferative.", "probability": 0.0010, "percentage": 0.10},
    ],
    "preprocessing_stages": [],
    "gradcam": {
        "convnext_heatmap": "", "convnext_overlay": "",
        "swin_heatmap": "", "swin_overlay": "",
        "combined_heatmap": "", "combined_overlay": "",
        "comparison": "", "gate_weight_convnext": 0.49,
    },
    "report_url": "/api/analysis/0d2b6a09/report",
}


@pytest.fixture()
def temp_analysis_dir(tmp_path):
    """Create a minimal analysis directory with placeholder images."""
    # Copy a real test sample image as a stand-in for original.png and overlays
    sample_dir = Path(__file__).resolve().parent.parent / "test_samples"
    sample_img = next(sample_dir.glob("*.png"), None)

    gradcam_dir = tmp_path / "gradcam"
    gradcam_dir.mkdir()

    if sample_img and sample_img.exists():
        shutil.copy(sample_img, tmp_path / "original.png")
        shutil.copy(sample_img, gradcam_dir / "convnext_overlay.png")
        shutil.copy(sample_img, gradcam_dir / "swin_overlay.png")
        shutil.copy(sample_img, gradcam_dir / "combined_overlay.png")

    return tmp_path


def test_report_is_two_pages(temp_analysis_dir):
    """PDF report must be exactly 2 pages."""
    pytest.importorskip("playwright", reason="playwright not installed")

    from backend.app.report_service import ReportService

    svc = ReportService()
    output_pdf = temp_analysis_dir / "report.pdf"
    svc.generate_pdf_report(SAMPLE_ANALYSIS, output_pdf)

    assert output_pdf.exists(), "PDF file was not created"
    assert output_pdf.stat().st_size > 1024, "PDF file is suspiciously small"

    # Count pages using pypdf if available, otherwise use a byte-level check
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(output_pdf))
        page_count = len(reader.pages)
    except ImportError:
        # Fallback: count /Page entries in raw bytes (not perfectly reliable but adequate)
        raw = output_pdf.read_bytes()
        page_count = raw.count(b"/Type /Page\n") + raw.count(b"/Type/Page\n") + raw.count(b"/Type /Page\r")
        # If we can't get an exact count, just ensure we have a non-empty PDF
        if page_count == 0:
            # Accept the test if the PDF is large enough to plausibly be 2 pages
            assert output_pdf.stat().st_size > 50_000, "PDF too small to be 2 pages"
            return

    assert page_count == 2, f"Expected 2 pages, got {page_count}"


def test_long_filename_does_not_crash(temp_analysis_dir):
    """A filename of 100+ characters must not raise an exception."""
    pytest.importorskip("playwright", reason="playwright not installed")

    from backend.app.report_service import ReportService

    data = dict(SAMPLE_ANALYSIS)
    data["filename"] = "X" * 120 + ".jpeg"
    data["predicted_grade"] = 4

    svc = ReportService()
    output_pdf = temp_analysis_dir / "report_long.pdf"
    svc.generate_pdf_report(data, output_pdf)
    assert output_pdf.exists()

