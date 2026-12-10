"""Print portable analytical charts with a local Chromium installation."""

import os
import tempfile
from importlib.resources import files
from pathlib import Path


def export_pdf(document: str, output: Path) -> None:
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as exc:
        raise ValueError(
            "Install flight-path-analyzer[browser] and run playwright install chromium for PDF export"
        ) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory, sync_playwright() as runner:
        browser = None
        for channel in (None, "chrome", "msedge"):
            try:
                browser = runner.chromium.launch(
                    channel=channel, args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
                )
                break
            except Error:
                continue
        if browser is None:
            raise ValueError(
                "PDF export requires local Chromium, Chrome or Edge. Run playwright install chromium"
            )
        try:
            page = browser.new_page(viewport={"width": 1080, "height": 900}, device_scale_factor=1)
            page.route(
                "**/*",
                lambda route: (
                    route.abort()
                    if route.request.url.startswith(("https:", "http:"))
                    else route.continue_()
                ),
            )
            page.set_content(document, wait_until="load")
            script = (
                files("flight_analyzer").joinpath("assets", "print.js").read_text(encoding="utf-8")
            )
            printable = page.evaluate(script)
            page.set_content(printable, wait_until="load")
            path = Path(directory) / "report.pdf"
            page.pdf(path=path, format="A4", print_background=True, prefer_css_page_size=True)
            os.replace(path, output)
        except Error as exc:
            raise ValueError(f"Could not render the local PDF: {exc}") from exc
        finally:
            browser.close()
