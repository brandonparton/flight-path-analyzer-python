"""Exercise the standalone report with real Plotly traces when Chromium is available."""

import os
from pathlib import Path

import pandas as pd
import pytest

from flight_analyzer.reporting import analyze_flight, report_html
from flight_analyzer.telemetry import normalize_flight


def test_gaps_in_offline_report_match_catalog_and_preserve_isolated_observations():
    playwright = pytest.importorskip("playwright.sync_api")
    time = [0, 1, 2, 100, 101, 102, 103, 104, 105]
    longitude = [179, 179.99, -179.99, -179.8, -179.7, 200, -179.5, -179.4, -179.3]
    frame = pd.DataFrame(
        {
            "time": time,
            "longitude": longitude,
            "latitude": [10] * 7 + [95, 10],
            "altitude": [800] * 9,
            "pitch": [0] * 9,
            "ground_speed": [0] * 9,
            "temperature": [None] * 6 + [14, None, None],
        }
    )
    flight = normalize_flight(frame, flight_id="partial-measured", source="measured")
    report, inference = analyze_flight(flight)
    # Exercise the display with an independently supplied expected altitude.
    inference["expected_altitude"] = 810.0
    inference["altitude_lower"] = 795.0
    inference["altitude_upper"] = 820.0
    inference["altitude_residual"] = -10.0
    html = report_html(flight, report, inference)
    with playwright.sync_playwright() as runner:
        edge = (
            Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        )
        if Path(runner.chromium.executable_path).is_file():
            channel = None
        elif edge.is_file():
            channel = "msedge"
        else:
            pytest.skip(
                "Install a Playwright Chromium browser or Microsoft Edge to run the report test"
            )
        with runner.chromium.launch(
            headless=True,
            channel=channel,
            args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader"],
        ) as browser:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.set_content(html, wait_until="load")
            page.locator("#expected-path").check()
            page.wait_for_function(
                "document.getElementById('path').data.some(t => t.name.startsWith('Expected'))"
            )
            actual, expected = page.eval_on_selector(
                "#path", "el => el.data.slice(0, 2).map(t => t.x)"
            )
            assert (
                actual
                == expected
                == [179, 179.99, None, -179.99, None, -179.8, -179.7, None, -179.5, None, -179.3]
            )
            timeline = page.eval_on_selector(
                "#timeline", "el => el.data.map(t => [t.name, t.x[0]])"
            )
            assert timeline == [["Ground", 2], ["Unobserved", 98], ["Ground", 5]]
            assert dict(report["summary"]["phase_durations_s"]) == {"ground": 7, "unobserved": 98}
            page.locator('[data-view="telemetry"]').click()
            bands = page.eval_on_selector(
                "#signals", "el=>el.data.filter(t=>t.fill==='toself').map(t=>t.x)"
            )
            assert len(bands) == 2
            assert max(bands[0]) == 2 and min(bands[1]) == 100
            page.locator("#channel").select_option("temperature")
            trace = page.eval_on_selector(
                "#signals",
                "el => {const t = el.data.find(v => v.name === 'Observed'); return [t.x, t.y, t.mode]}",
            )
            assert trace[0] == [0, 1, 2, None, 100, 101, 102, 103, 104, 105]
            assert [value for value in trace[1] if value is not None] == [14]
            assert "markers" in trace[2]
            assert not errors
