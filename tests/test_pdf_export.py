from pathlib import Path

import pytest

from flight_analyzer.cli import main


def test_flight_report_prints_offline(tmp_path):
    play = pytest.importorskip("playwright.sync_api")
    with play.sync_playwright() as runner:
        import os
        from shutil import which

        installed_edge = (
            Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe"
        )
        if not (
            Path(runner.chromium.executable_path).exists()
            or which("google-chrome")
            or installed_edge.exists()
        ):
            pytest.skip("Install playwright chromium to exercise exported PDF")
    flight = tmp_path / "input.csv"
    flight.write_text("time,altitude,latitude,longitude\n0,3,30,31\n5,10,30.1,31\n")
    out = tmp_path / "individual.pdf"
    assert main(["report", str(flight), str(out)]) == 0
    content = out.read_bytes()
    assert (
        content.startswith(b"%PDF-") and b"/Subtype /Image" in content and b"%%EOF" in content[-20:]
    )
