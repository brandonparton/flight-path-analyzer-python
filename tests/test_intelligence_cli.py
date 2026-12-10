import json
import re

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.cli import main
from flight_analyzer.reporting import _forecast_remaining, analyze_flight, parameter_correlations
from flight_analyzer.telemetry import load_flight, normalize_flight


def test_generate_validate_archive_search_and_compare(tmp_path, capsys):
    raw = tmp_path / "case.json"
    assert main(["generate", str(raw), "--seed", "87"]) == 0
    payload = json.loads(raw.read_text())
    assert main(["generate", str(raw), "--seed", "87"]) == 1
    assert main(["validate", str(raw)]) == 0
    assert main(["import", str(raw), str(tmp_path / "normalized" / "archive.parquet")]) == 0
    library = str(tmp_path / "collection")
    assert main(["archive", str(raw), library]) == 0
    capsys.readouterr()
    assert main(["search", library, "--aircraft-type", "trainer", "--phase", "climb"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["flight_id"] == payload["flight_id"]
    assert main(["search", library, "--phase", "unobserved"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    output = tmp_path / "comparison.html"
    assert main(["compare", library, "--output", str(output)]) == 0
    assert "Historical flight comparison" in output.read_text(encoding="utf-8")
    capsys.readouterr()
    assert main(["compare", library, "--phase", "climb"]) == 0
    assert json.loads(capsys.readouterr().out)["phase_comparison"]["phase"] == "climb"
    assert main(["compare", library, "--flight-id", "nonexistent"]) == 1


def test_sparse_reports_distinguish_unscored_from_no_events(tmp_path):
    src = tmp_path / "sparse.csv"
    src.write_text("time,altitude,heading\n0,120,358\n3,200,1\n8,,3\n", encoding="utf-8")
    for ext in ("html", "json", "csv"):
        assert main(["report", str(src), str(tmp_path / ("report." + ext))]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["summary"]["anomaly_events"] is None
    assert report["scored_rows"] == 0
    assert report["summary"]["fuel_used_kg"] is None
    assert report["inference"][-1]["phase"] == "unknown"
    assert "mean" not in report["telemetry_statistics"]["heading"]
    df = pd.read_csv(tmp_path / "report.csv")
    assert df.altitude.isna().sum() == 1
    assert "analysis_expected_altitude" in df
    body = (tmp_path / "report.html").read_text(encoding="utf-8")
    content = re.search(r'<script type="application/json" id="payload">(.*?)</script>', body).group(
        1
    )
    assert json.loads(content)["data"]["altitude"] == [120, 200, None]
    assert main(["detect", str(src)]) == 1
    assert main(["report", str(src), str(src)]) == 1
    assert main(["report", str(src), str(tmp_path / "bad.xyz")]) == 1
    assert main(["archive", str(src), str(tmp_path / "library")]) == 0


def test_identifier_is_encoded_as_report_data(tmp_path):
    path = tmp_path / "input.json"
    tag = "id</script><span>"
    path.write_text(json.dumps({"flight_id": tag, "records": [{"time": 0, "roll": 1}]}))
    out = tmp_path / "report.html"
    assert main(["report", str(path), str(out)]) == 0
    assert tag not in out.read_text(encoding="utf-8")


def test_correlations_exclude_circular_variables_and_count_overlap():
    frame = pd.DataFrame(
        dict(
            altitude=[2.0, 4.0, 6.0, 8.0], airspeed=[4.0, 8.0, 12.0, np.nan], heading=[359, 0, 1, 2]
        )
    )
    corr = parameter_correlations(frame)
    assert corr["fields"] == ["altitude", "airspeed"]
    assert corr["pearson"][0][1] == 1.0
    assert corr["paired_rows"] == [[4, 3], [3, 3]]


def test_forecast_remaining_uses_prior_mass_and_aligned_flow_only():
    frame = pd.DataFrame(
        dict(
            time=[0.0, 5.0, 10.0, 18.0],
            fuel_kg=[20.0, 19.0, 18.0, 17.0],
            fuel_rate=[72.0, 72.0, 0.0, 0.0],
        )
    )
    flight = normalize_flight(frame, flight_id="sim", source="synthetic")
    inference = pd.DataFrame({"expected_fuel_rate": [None, 72.0, 72.0, 72.0]})
    _forecast_remaining(flight, inference, 5.0)
    assert inference.expected_fuel_kg.tolist()[1:3] == pytest.approx([19.9, 18.9])
    assert inference.expected_fuel_kg.iloc[[0, 3]].isna().all()
    result = inference[["expected_fuel_rate"]].copy()
    real = normalize_flight(frame, flight_id="measured", source="measured")
    _forecast_remaining(real, result, 5.0)
    assert "expected_fuel_kg" not in result


def test_report_model_inference_and_utc_events(tmp_path, monkeypatch):
    path = tmp_path / "flight.json"
    path.write_text(
        json.dumps(
            [
                {"time": 0, "timestamp": "2025-01-01T00:00:00Z", "altitude": 3},
                {"time": 5, "timestamp": "2025-01-01T00:00:05Z", "altitude": 4},
            ]
        )
    )
    flight = load_flight(path)
    rows = pd.DataFrame({"phase": ["cruise"] * 2, "anomaly_score": [0.0, 1.0]})
    monkeypatch.setattr(
        "flight_analyzer.reporting.analyze",
        lambda *args, **kwargs: (rows, [{"start_s": 0, "end_s": 5}]),
    )
    report, _ = analyze_flight(flight)
    assert report["events"][0]["end_utc"].endswith("00:00:05+00:00")


def test_unknown_source_can_be_declared_after_archiving(tmp_path):
    from flight_analyzer.telemetry import save_parquet

    raw = tmp_path / "leg.csv"
    raw.write_text("time,ground_speed\n0,83\n")
    archive = tmp_path / "leg.parquet"
    save_parquet(load_flight(raw), archive)
    assert load_flight(archive, source="measured").source == "measured"


def test_csv_preserves_source_columns_in_inference_namespace(tmp_path):
    src = tmp_path / "flight.csv"
    src.write_text("time,altitude,analysis_phase\n0,213,source annotation\n")
    out = tmp_path / "report.csv"
    assert main(["report", str(src), str(out)]) == 0
    result = load_flight(out)
    assert result.frame.analysis_phase.iloc[0] == "source annotation"
    assert result.frame.analysis_analysis_phase.iloc[0] == "unknown"


def test_concurrent_generators_publish_one_complete_flight(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from flight_analyzer.output import write_text

    path = tmp_path / "same.json"
    gate = Barrier(2)

    def publish(seed):
        gate.wait()
        try:
            write_text(path, json.dumps({"seed": seed}), exclusive=True)
            return seed
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [value for value in pool.map(publish, [11, 12]) if value is not None]
    assert winners == [json.loads(path.read_text())["seed"]]
    assert list(tmp_path.iterdir()) == [path]


def test_source_metadata_identity_has_readable_errors(tmp_path, capsys):
    src = tmp_path / "bad.json"
    src.write_text(
        json.dumps({"metadata": {"route": ["missing"]}, "records": [{"time": 0, "pitch": 0}]})
    )
    assert main(["validate", str(src)]) == 1
    assert "route must be a non-empty string" in capsys.readouterr().err


def test_directional_summary_wraps_at_north_and_abstains_for_opposing_angles():
    frame = pd.DataFrame(
        {"time": [0.0, 5.0], "heading": [359.0, 1.0], "roll": [179.0, -179.0], "yaw": [0.0, 180.0]}
    )
    flight = normalize_flight(frame, flight_id="wrapped")
    report, _ = analyze_flight(flight)
    stats = report["telemetry_statistics"]
    assert (
        min(abs(stats["heading"]["circular_mean"] - 360), abs(stats["heading"]["circular_mean"]))
        < 1e-8
    )
    assert abs(stats["roll"]["circular_mean"]) == pytest.approx(180)
    assert "circular_mean" not in stats["yaw"]
    assert report["correlations"]["fields"] == []


def test_launch_only_opens_completed_local_html(tmp_path, monkeypatch):
    launches = []
    monkeypatch.setattr(
        "flight_analyzer.cli.webbrowser.open", lambda url: launches.append(url) or True
    )
    raw = tmp_path / "flight.csv"
    raw.write_text("time,airspeed\n0,20\n")
    out = tmp_path / "offline report.html"
    assert main(["report", str(raw), str(out), "--open"]) == 0
    assert launches == [out.as_uri()]
    assert out.is_file()
    assert main(["report", str(raw), str(tmp_path / "table.csv"), "--open"]) == 1
    assert len(launches) == 1


def test_rules_only_reimport_preserves_existing_detector_analysis(tmp_path):
    from flight_analyzer.history import FlightLibrary

    src = tmp_path / "f.csv"
    src.write_text("time,altitude\n0,10\n2,20\n")
    directory = tmp_path / "library"
    library = FlightLibrary(directory)
    before = library.add(
        load_flight(src),
        phases=["climb", "climb"],
        events=[{"start_s": 0}],
        scored=[True, True],
        analysis_model={"phase": "supervised", "detector": "test", "artifact_sha256": "a" * 64},
    )
    assert main(["archive", str(src), str(directory)]) == 0
    assert library.compare(["f"])[0] == before
