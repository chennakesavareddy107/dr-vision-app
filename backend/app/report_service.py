"""PDF Report generation service for DR Vision using Jinja2 + Playwright/Chromium.

Replaces the ReportLab implementation. Keeps the same public interface:
    report_service.generate_pdf_report(analysis_data, output_path)

The template is loaded from backend/app/templates/report_template.html.
Run `playwright install chromium` once in the project venv before use.

NOTE: FastAPI/uvicorn runs in an asyncio event loop. Playwright's sync_api
cannot be called from inside a running loop. This module runs Playwright in
a dedicated background thread via concurrent.futures so it is safe to call
from both sync and async contexts.
"""
import concurrent.futures
import logging
import os
from pathlib import Path
from typing import Any, Dict

from jinja2 import Environment, FileSystemLoader, select_autoescape

from backend.app.services.report_helpers import build_report_context

logger = logging.getLogger("dr_vision.report_service")

# Template directory sits alongside this file: backend/app/templates/
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# Single-thread executor so only one Playwright instance runs at a time
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="playwright")

# Detect Docker environment (Linux containers have /.dockerenv)
_IN_DOCKER = os.path.exists("/.dockerenv")


def _render_in_thread(html_content: str, output_path: str) -> None:
    """
    Runs entirely inside a worker thread (no asyncio loop present there),
    so Playwright sync_api is safe to use.

    Browser selection:
    - Docker/Linux: uses Playwright-installed Chromium (no channel), with
      --no-sandbox and --disable-dev-shm-usage required inside containers.
    - Windows (local): uses system Google Chrome via channel="chrome",
      avoiding any download to AppData/Local/ms-playwright.
    """
    from playwright.sync_api import sync_playwright

    if _IN_DOCKER:
        # Linux Docker: Playwright-installed Chromium, sandbox disabled
        launch_kwargs = {
            "headless": True,
            "args": ["--no-sandbox", "--disable-dev-shm-usage"],
        }
    else:
        # Windows local: use system-installed Google Chrome
        launch_kwargs = {
            "channel": "chrome",
            "headless": True,
            "args": ["--no-sandbox", "--disable-dev-shm-usage"],
        }

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        try:
            page = browser.new_page()
            page.set_content(html_content, wait_until="networkidle")
            page.pdf(
                path=output_path,
                prefer_css_page_size=True,
                print_background=True,
            )
        finally:
            browser.close()


class ReportService:
    """Generates 2-page A4 PDF reports using Jinja2 + Playwright/Chromium."""

    def __init__(self):
        self._env = Environment(
            loader=FileSystemLoader(str(_TEMPLATE_DIR)),
            autoescape=select_autoescape(["html"]),
        )

    def generate_pdf_report(
        self,
        analysis_data: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """
        Renders report_template.html with Jinja2, then prints it to PDF via
        Playwright/Chromium with CSS @page A4 sizing.

        Safe to call from FastAPI async endpoint handlers because Playwright
        is executed inside a dedicated ThreadPoolExecutor worker thread.

        Args:
            analysis_data:  The full analysis result dict (from result.json).
            output_path:    Destination path for the PDF file.

        Returns:
            The output_path after the PDF has been written.

        Raises:
            RuntimeError: if Playwright/Chromium is not installed.
            Exception:    propagated from Jinja2 rendering or Playwright.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # The analysis directory is the parent of output_path
        # (storage/{analysis_id}/report.pdf  →  storage/{analysis_id}/)
        analysis_dir = output_path.parent

        # Build Jinja2 context
        ctx = build_report_context(
            analysis_data=analysis_data,
            analysis_dir=analysis_dir,
        )

        # Render HTML string (Jinja2 is sync and cheap — fine on any thread)
        try:
            template = self._env.get_template("report_template.html")
            html_content: str = template.render(**ctx)
        except Exception as exc:
            logger.error(f"Jinja2 template rendering failed: {exc}")
            raise

        # Run Playwright in a worker thread to avoid asyncio event-loop conflict
        try:
            future = _EXECUTOR.submit(_render_in_thread, html_content, str(output_path))
            future.result(timeout=120)  # 2-minute hard timeout
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && "
                "playwright install chromium"
            ) from exc

        logger.info(f"PDF report written to {output_path}")
        return output_path


# Singleton instance — same name as before so inference.py import is unchanged
report_service = ReportService()
