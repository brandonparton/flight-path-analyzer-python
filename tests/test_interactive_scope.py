"""Exercise shared phase, score, time-window and chart navigation in a real browser."""

import os
from pathlib import Path

import pytest

from flight_analyzer.reporting import analyze_flight, report_html
from flight_analyzer.simulation import generate_flight
from flight_analyzer.telemetry import normalize_flight


def test_linked_report_views():
    import pandas as pd

    play = pytest.importorskip("playwright.sync_api")
    raw = generate_flight(10, duration_s=600)
    flight = normalize_flight(
        pd.DataFrame(raw["records"]), flight_id=raw["flight_id"], source="synthetic"
    )
    report, rows = analyze_flight(flight)
    rows["anomaly_score"] = 1.0
    rows.loc[rows.phase == "ground", "anomaly_score"] = float("nan")
    rows["anomaly_threshold"] = 2.0
    report["scored_rows"] = len(rows)
    with play.sync_playwright() as runner:
        edge = (
            Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        )
        channel = None if Path(runner.chromium.executable_path).is_file() else "msedge"
        if channel and not edge.exists():
            pytest.skip("Install local Chromium for the browser regression")
        with runner.chromium.launch(
            channel=channel, args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"]
        ) as browser:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content(report_html(flight, report, rows))
            page.select_option("#phase", "climb")
            assert (
                page.locator("#scope").inner_text() == f"{sum(rows.phase == 'climb')} observations"
            )
            page.locator('[data-view="telemetry"]').click()
            page.check("#phase-bands")
            page.check("#reference")
            page.fill("#range-start", "40")
            page.fill("#range-end", "120")
            page.click("#range-apply")
            page.wait_for_function(
                "document.querySelector('#signals').layout.xaxis.range[0] === 40"
            )
            page.click('[data-view="events"]')
            page.wait_for_function(
                "document.querySelector('#scores').layout.xaxis.range[1] === 120"
            )
            supported = page.eval_on_selector(
                "#scores", "el=>el.data[0].y.filter(Number.isFinite).length"
            )
            assert supported == sum(rows.phase == "climb")
            page.select_option("#phase", "ground")
            assert "No anomaly scores" in page.locator("#scores").inner_text()
            assert "unavailable" in page.locator("#events-list").inner_text().lower()
            assert "Unscored" in page.locator("#metrics").text_content()
            page.select_option("#phase", "climb")
            page.click("#range-reset")
            page.click('[data-view="telemetry"]')
            page.click("#locate-time")
            assert page.locator("#overview").is_visible()
            assert not errors
