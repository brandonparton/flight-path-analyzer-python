from pathlib import Path

import pandas as pd
import pytest

from flight_analyzer.hdob import load_hdob
from flight_analyzer.telemetry import load_flight, save_parquet

# Original schema examples for parser tests. These rows are fictional.
HEADER = "TEST1 0000X FIXTURE   HDOB 01 20250101\n"
ROW = "235930 2015S 10030E 0125 00200 0000 +200 +100 355017 022 013 000 03"


def test_local_hdob_conversion_preserves_quality_and_missingness(tmp_path):
    source = tmp_path / "test.txt"
    second = ROW.replace("235930", "000000").replace("355017", "999///")
    source.write_text(HEADER + ROW + "\n" + second + "\n$$\n", encoding="ascii")
    flight = load_hdob(source)
    first = flight.frame.iloc[0]
    assert first.latitude == -20.25
    assert first.longitude == 100.5
    assert first.pressure == 1012.5
    assert first.temperature == 20
    assert first.altitude == pytest.approx(200 / 0.3048)
    assert first.wind_speed == 17
    assert flight.frame.time.tolist() == [0, 30]
    assert flight.frame.timestamp.iloc[1].isoformat() == "2025-01-02T00:00:00+00:00"
    assert pd.isna(flight.frame.wind_speed.iloc[1])
    assert pd.isna(flight.frame.wind_direction.iloc[1])
    assert "airspeed" not in flight.frame and "ground_speed" not in flight.frame
    assert flight.metadata["hdob_quality_flag_counts"] == {"03": 2}
    save_parquet(flight, tmp_path / "test.parquet")
    restored = load_flight(tmp_path / "test.parquet")
    assert restored.metadata == flight.metadata
    assert restored.quality == flight.quality


@pytest.mark.parametrize(
    "raw, message",
    [
        ("", "single HDOB"),
        (HEADER + HEADER + ROW, "single HDOB"),
        (HEADER, "observations"),
        (HEADER + ROW.replace("2015S", "2099S"), "coordinate minutes"),
        (HEADER + ROW.replace("10030E", "10030X"), "position"),
        (HEADER + ROW.replace("+200", "temp"), "numeric field"),
        (HEADER + ROW.replace("355017", "badwind"), "wind encoding"),
        (HEADER + ROW.replace("000 03", "000"), "13-field"),
        (HEADER + ROW + "\n" + ROW, "Duplicate"),
    ],
)
def test_invalid_bulletin(tmp_path: Path, raw: str, message: str):
    source = tmp_path / "invalid.txt"
    source.write_text(raw, encoding="ascii")
    with pytest.raises(ValueError, match=message):
        load_hdob(source)
