"""Capture actual offline pages from prepare_demo.py with optional Playwright and Pillow."""

import argparse
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def capture(reports: Path, destination: Path, channel: str | None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=channel,
            headless=True,
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
        )
        page = browser.new_page(viewport={"width": 1360, "height": 986}, device_scale_factor=1)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("http://**/*", lambda route: route.abort())
        page.route("https://**/*", lambda route: route.abort())

        def screenshot(name: str) -> None:
            page.wait_for_timeout(450)
            page.screenshot(path=destination / (name + ".png"), animations="disabled")

        page.goto((reports / "flight-report.html").resolve().as_uri())
        page.wait_for_selector("#path canvas")
        page.locator("#clock").fill("110")
        screenshot("trajectory")
        page.get_by_role("button", name="Play", exact=True).click()
        page.wait_for_function("document.getElementById('clock').value > 110")
        page.get_by_role("button", name="Pause", exact=True).click()
        page.select_option("#phase", "cruise")
        assert page.locator("#path").evaluate("e=>e.data.some(t=>t.name==='Cruise')")
        page.get_by_role("button", name="Telemetry", exact=True).click()
        page.check("#smooth")
        assert page.locator("#signals").evaluate("e=>e.data.some(t=>t.name==='Residual')")
        screenshot("telemetry")
        page.select_option("#channel", "fuel_kg")
        page.select_option("#signal-phase", "climb")
        page.get_by_role("button", name="Anomaly events").click()
        screenshot("anomalies")
        page.get_by_role("button", name="Inspect", exact=True).first.click()
        page.get_by_role("button", name="Locate on trajectory").click()
        assert int(page.locator("#clock").input_value()) > 0
        page.get_by_role("button", name="Data & methods").click()
        page.wait_for_selector("#correlations .heatmaplayer")
        page.goto((reports / "collection.html").resolve().as_uri())
        page.wait_for_selector(".js-plotly-plot")
        screenshot("collection")
        page.goto((reports / "evaluation.html").resolve().as_uri())
        page.wait_for_selector(".js-plotly-plot")
        assert page.locator(".js-plotly-plot").first.evaluate(
            "e => e._fullLayout._size.h >= e.data[0].header.height + "
            "e.data[0].cells.height * e.data[0].cells.values[0].length"
        )
        screenshot("evaluation")
        page.locator(".panel").nth(3).scroll_into_view_if_needed()
        page.locator(".panel").nth(3).screenshot(path=destination / "detection-curves.png")
        browser.close()
    if errors:
        raise RuntimeError("Browser reported errors: " + " | ".join(errors))
    frames = []
    for name in ["trajectory", "telemetry", "anomalies", "collection", "evaluation"]:
        with Image.open(destination / (name + ".png")) as source:
            source.thumbnail((840, 610))
            frames.append(source.convert("P", palette=Image.Palette.ADAPTIVE))
    frames[0].save(
        destination / "walkthrough.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1800,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--channel", help="Installed Chromium channel, for example chrome or msedge"
    )
    args = parser.parse_args()
    capture(args.reports, args.destination, args.channel)
