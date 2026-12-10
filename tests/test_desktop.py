from pathlib import Path

from flight_analyzer.cli import main
from flight_analyzer.desktop import Workspace


def test_desktop_operations_use_the_cli_and_catalog(tmp_path, monkeypatch):
    w = Workspace(tmp_path / "library")
    sample = tmp_path / "legacy.csv"
    sample.write_text("time,ground_speed,altitude\n0,10,0\n5,50,55\n")
    row = w.add(sample)
    output = w.new_output()
    w.report(row["flight_id"], output)
    assert "legacy" in output.read_text(encoding="utf-8")
    second = w.new_output()
    w.compare([row["flight_id"]], second)
    assert second != output and "Historical flight comparison" in second.read_text(encoding="utf-8")
    w.model = Path("trusted.joblib")
    assert w.model_args() == ["--model", "trusted.joblib"]
    calls = []
    monkeypatch.setattr(
        "flight_analyzer.desktop.launch", lambda directory, model: calls.append((directory, model))
    )
    assert main(["desktop", str(w.library.directory)]) == 0
    assert calls == [(w.library.directory, None)]
