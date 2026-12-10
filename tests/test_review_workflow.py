import json
import os
from pathlib import Path

import pytest

from flight_analyzer.annotations import load_review
from flight_analyzer.cli import main
from flight_analyzer.telemetry import load_flight

PROVIDER_SOURCE = "fixture cohort / HARD_LANDING_CASE"


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "recording.json"
    src.write_text(
        json.dumps(
            {
                "flight_id": "training-fixture",
                "source": PROVIDER_SOURCE,
                "metadata": {"private_note": "PROVIDER_META"},
                "records": [
                    {
                        "time": t,
                        "altitude": 100 + t,
                        "airspeed": 80,
                        "flight_phase": "PROVIDER_LABEL",
                        "predicted_phase": "MODEL_LABEL",
                    }
                    for t in [3.25, 4.25, 5.5, 16.5]
                ],
                "events": [{"category": "PROVIDER_EVENT", "start_s": 3.25, "end_s": 4.25}],
            }
        ),
        encoding="utf8",
    )
    return src


def run(*args):
    return main(["review", *(str(a) for a in args)])


def test_cli_checks_recorder_identity_and_protects_outputs(source, tmp_path, capsys):
    html = tmp_path / "editor.html"
    assert run("start", source, html, "--reviewer", "Independent A", "--parent", "mission") == 0
    body = html.read_text(encoding="utf8")
    assert all(
        name not in body
        for name in (
            "PROVIDER_META",
            "PROVIDER_LABEL",
            "MODEL_LABEL",
            "PROVIDER_EVENT",
            PROVIDER_SOURCE,
        )
    )
    assert run("start", source, html, "--reviewer", "Independent B", "--parent", "mission") == 1
    assert run("start", source, source, "--reviewer", "A", "--parent", "mission") == 1
    info = body.split('<script type="application/json" id="review-data">', 1)[1].split(
        "</script>", 1
    )[0]
    draft = json.loads(info)["review"]
    path = tmp_path / "review.json"
    path.write_text(json.dumps(draft))
    assert run("check", source, path) == 0
    assert run("compare", source, path, path) == 1
    assert run("export", source, path, tmp_path / "bad.parquet") == 1
    assert run("resume", source, path, tmp_path / "copy.txt") == 1
    assert "review" in capsys.readouterr().out


def test_edit_compare_reconcile_and_export(source, tmp_path):
    play = pytest.importorskip("playwright.sync_api")
    left_html = tmp_path / "blind.html"
    assert run("start", source, left_html, "--reviewer", "reviewer-a", "--parent", "mission-1") == 0
    left = tmp_path / "a.json"
    right = tmp_path / "b.json"
    decision = tmp_path / "decision.json"
    with play.sync_playwright() as runner:
        edge = (
            Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        )
        channel = None if Path(runner.chromium.executable_path).is_file() else "msedge"
        if channel and not edge.is_file():
            pytest.skip("Install Chromium for browser checks")
        with runner.chromium.launch(channel=channel) as browser:
            page = browser.new_page()
            failures = []
            page.on("pageerror", lambda error: failures.append(str(error)))
            page.route("http://**", lambda route: route.abort())
            page.route("https://**", lambda route: route.abort())

            def download(target):
                with page.expect_download() as transfer:
                    page.click("#download")
                transfer.value.save_as(target)

            page.goto(left_html.as_uri())
            page.wait_for_selector("#plot .js-plotly-plot, #plot.js-plotly-plot")
            assert not page.locator("#reference-panel").is_visible()
            page.click("#unreviewed")
            assert page.locator("#start").input_value() == "3.25"
            assert page.locator("#end").input_value() == "5.5"
            page.locator("#uncertain").check()
            page.click("#save")
            assert "1 uncertain interval" in page.locator("#coverage").inner_text()
            page.click("#unreviewed")
            assert (
                page.locator("#start").input_value() == page.locator("#end").input_value() == "16.5"
            )
            page.locator("#ledger button", has_text="Remove").click()
            page.select_option("#kind", "events")
            page.fill("#category", "speed change")
            page.click("#save")
            assert "coverage" in page.locator("#notice").inner_text()
            page.select_option("#kind", "event_coverage")
            page.click("#full")
            page.click("#save")
            page.click("#unreviewed")
            assert "every observation" in page.locator("#notice").inner_text()
            # Isolated samples have no horizontal duration; verify both types paint a stroke.
            for kind in ("phases", "events"):
                page.select_option("#kind", kind)
                page.fill("#start", "4.25")
                page.fill("#end", "4.25")
                if kind == "events":
                    page.fill("#category", "isolated spike")
                page.click("#save")
                page.wait_for_function("""() => {
                    const shape = document.querySelector(".shape-group path");
                    return shape && parseFloat(getComputedStyle(shape).strokeWidth)>0 &&
                      shape.getBBox().width===0 && shape.getBBox().height>0;
                }""")
                row = page.locator("#ledger tr", has_text="4.25 s")
                row.get_by_role("button", name="Remove").click()
                page.wait_for_function("() => !document.querySelector('.shape-group path')")
            page.select_option("#kind", "phases")
            page.click("#full")
            page.select_option("#phase", "cruise")
            page.locator('#evidence-fields input[value="altitude"]').check()
            page.fill("#note", "exercise only")
            page.click("#save")
            assert "4 / 4 observations phase-labeled" in page.locator("#coverage").inner_text()
            page.click("#save")
            assert "Overlapping intervals" in page.locator("#notice").inner_text()
            page.locator("#ledger button", has_text="Edit").last.click()
            page.click("#cancel")
            page.select_option("#kind", "events")
            page.fill("#start", "4.25")
            page.fill("#end", "5.5")
            page.fill("#category", "speed change")
            page.click("#save")
            download(left)
            assert PROVIDER_SOURCE not in page.content() and PROVIDER_SOURCE not in left.read_text()
            assert load_review(load_flight(source), left)["events"][0]["start_s"] == 4.25
            # Two scripted reviewers exercise the file contract on a synthetic fixture.
            b = json.loads(left.read_text())
            b["reviewer"] = "reviewer-b"
            b["phases"][0]["phase"] = "climb"
            # Reopen an old plaintext sidecar; its downloadable copy must use the safe binding.
            b["recording"].pop("source_sha256")
            b["recording"]["source"] = PROVIDER_SOURCE
            right.write_text(json.dumps(b))
            resumed = tmp_path / "resumed.html"
            assert run("resume", source, right, resumed) == 0
            page.goto(resumed.as_uri())
            assert PROVIDER_SOURCE not in page.content()
            migrated = tmp_path / "resumed.review.json"
            download(migrated)
            assert (
                PROVIDER_SOURCE not in migrated.read_text() and PROVIDER_SOURCE in right.read_text()
            )
            assert load_review(load_flight(source), migrated)["phases"] == b["phases"]
            diff = tmp_path / "agreement.json"
            assert run("compare", source, left, right, "--output", diff) == 0
            assert json.loads(diff.read_text())["phases"]["joint_rows"] == 4
            assert PROVIDER_SOURCE not in diff.read_text()
            editor = tmp_path / "reconcile.html"
            assert run("reconcile", source, left, right, editor, "--reviewer", "adjudicator") == 0
            page.goto(editor.as_uri())
            assert PROVIDER_SOURCE not in page.content()
            assert page.locator("#reference-panel").is_visible()
            group = page.locator("#reference-intervals details").first
            # Enter a deliberate decision for each interval, including explicit event review.
            for text in ("Event review coverage", "Flight phase", "Observed event"):
                group.locator("tr", has_text=text).get_by_role("button", name="Use in form").click()
                page.click("#save")
            download(decision)
            assert PROVIDER_SOURCE not in decision.read_text()
            assert not failures
    sealed = tmp_path / "sealed.json"
    assert run("adjudicate", source, decision, left, right, sealed) == 0
    out = tmp_path / "labeled.parquet"
    assert run("export", source, sealed, out) == 0
    result = load_flight(out)
    assert result.source == PROVIDER_SOURCE
    assert result.frame.flight_phase.tolist() == ["cruise"] * 4
    assert result.events[0]["category"] == "speed change"
    assert run("resume", source, sealed, tmp_path / "leak.html") == 1
