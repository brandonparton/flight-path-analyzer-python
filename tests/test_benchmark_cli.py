import json

from flight_analyzer.cli import main


def test_benchmark_reports_real_repetitions(tmp_path):
    source = tmp_path / "recording.csv"
    source.write_text("time,altitude\n0,6\n2,11\n")
    out = tmp_path / "timings.json"
    assert main(["benchmark", str(source), "--output", str(out), "--repeat", "2"]) == 0
    result = json.loads(out.read_text())
    assert len(result["repetitions"]) == 2
    assert result["rows"] == 2 and result["normalized_dataframe_bytes"] > 0
    assert result["source_bytes"] == source.stat().st_size
    assert result["median_s"]["ingest_s"] >= 0
    assert main(["benchmark", str(source), "--repeat", "0"]) == 1
    assert main(["benchmark", str(source), "--output", str(source)]) == 1
