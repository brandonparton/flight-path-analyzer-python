import json

import pandas as pd

from flight_analyzer.cli import main
from flight_analyzer.features import flight_features, rule_phases
from flight_analyzer.models import Sample
from flight_analyzer.rolling_detector import calibrate_rolling
from flight_analyzer.simulation import generate_flight


def test_rules_calibration_detect_report_and_archive(tmp_path, capsys):
    clean = generate_flight(7, anomalies=False)
    sample = Sample.prepare(clean, 30)
    calibrated = calibrate_rolling([sample], [rule_phases(flight_features(sample.frame))])
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps(calibrated.as_dict()))
    flight = generate_flight(8)
    recording = tmp_path / "flight.json"
    recording.write_text(json.dumps(flight))
    assert main(["detect", str(recording), "--rolling-calibration", str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["scored_rows"] > 0
    assert output["model"]["detector"] == "rolling_iqr"
    assert output["model"]["threshold"] == calibrated.threshold
    out = tmp_path / "analysis.csv"
    assert main(["report", str(recording), str(out), "--rolling-calibration", str(path)]) == 0
    assert "analysis_rolling_scale" in pd.read_csv(out).columns
    assert (
        main(["archive", str(recording), str(tmp_path / "lib"), "--rolling-calibration", str(path)])
        == 0
    )
    assert main(["report", str(recording), str(path), "--rolling-calibration", str(path)]) == 1
