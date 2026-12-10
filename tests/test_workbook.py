from datetime import datetime

import pytest
from openpyxl import Workbook

from flight_analyzer.cli import main
from flight_analyzer.telemetry import load_flight


def workbook(path, rows, multiple=False):
    book = Workbook()
    sheet = book.active
    sheet.title = "Flight A"
    for row in rows:
        sheet.append(row)
    if multiple:
        book.create_sheet("Notes")
    book.save(path)


def test_named_sheet_round_trip(tmp_path):
    raw = tmp_path / "paired.xlsx"
    archive = tmp_path / "a.parquet"
    workbook(
        raw, [["time", "ground_speed", "airspeed"], [0, 100, 90], [1, None, 91]], multiple=True
    )
    with pytest.raises(ValueError, match="Choose one"):
        load_flight(raw)
    with pytest.raises(ValueError, match="Unknown worksheet"):
        load_flight(raw, sheet="missing")
    assert (
        main(["import", str(raw), str(archive), "--sheet", "Flight A", "--source", "simulated"])
        == 0
    )
    result = load_flight(archive)
    assert result.metadata["worksheet"] == "Flight A"
    assert result.source == "simulated"
    assert result.frame.ground_speed.isna().sum() == 1
    assert list(result.frame.airspeed) == [90, 91]
    with pytest.raises(ValueError, match="only to an Excel"):
        load_flight(archive, sheet="Flight A")


@pytest.mark.parametrize(
    "rows,problem",
    [
        ([["time", "time"], [1, 2]], "unique"),
        ([["time", "altitude"], [0, "=A2+1"]], "formula"),
        ([["timestamp", "altitude"], [datetime(2024, 1, 1), 2]], "offset"),
    ],
)
def test_workbook_diagnostics(tmp_path, rows, problem):
    raw = tmp_path / "data.xlsx"
    workbook(raw, rows)
    with pytest.raises(ValueError, match=problem):
        load_flight(raw)


def test_malformed_workbook(tmp_path):
    raw = tmp_path / "data.xlsx"
    raw.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Invalid Excel"):
        load_flight(raw)
