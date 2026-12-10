"""Capture the working offline interval editor using a reproducible synthetic recording."""

import argparse
import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from flight_analyzer.annotations import new_review
from flight_analyzer.review_interface import write_editor
from flight_analyzer.simulation import generate_flight
from flight_analyzer.telemetry import load_flight


def capture(output: Path, channel: str | None = None) -> None:
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as runner:
        base = Path(temp)
        source = base / "demonstration.json"
        source.write_text(json.dumps(generate_flight(108, duration_s=900)), encoding="utf8")
        flight = load_flight(source)
        draft = new_review(flight, "simulated-review-example", "demo-reviewer")
        editor = base / "review.html"
        write_editor(flight, draft, editor)
        with runner.chromium.launch(channel=channel) as browser:
            page = browser.new_page(viewport={"width": 1360, "height": 950}, device_scale_factor=1)
            page.route("http://**", lambda route: route.abort())
            page.route("https://**", lambda route: route.abort())
            page.goto(editor.as_uri())
            page.wait_for_selector("#plot .scatterlayer")
            page.select_option("#phase", "ground")
            page.fill("#end", "25")
            page.locator('#evidence-fields input[value="ground_speed"]').check()
            page.fill("#note", "Low recorded speed during the opening interval.")
            page.click("#save")
            page.select_option("#kind", "event_coverage")
            page.fill("#end", "60")
            page.click("#save")
            page.select_option("#kind", "phases")
            page.wait_for_function("document.querySelectorAll('#ledger tbody tr').length===2")
            output.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(output), animations="disabled", full_page=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--channel", help="Installed browser channel, e.g. chrome")
    args = parser.parse_args()
    capture(args.output, args.channel)
