import numpy as np
import pandas as pd

from flight_analyzer.phase_comparison_plot import METHODS, comparison_figure, comparison_html
from flight_analyzer.telemetry import normalize_flight


def case(times, grounds, source="measured"):
    rows = pd.DataFrame(
        {
            "time": times,
            "ground_speed": grounds,
            "note": "PRIVATE-RECORDER-COMMENT",
            "flight_phase": "PRIVATE-PROVIDER-LABEL",
        }
    )
    flight = normalize_flight(rows, flight_id="PRIVATE-OPERATOR-FLIGHT-ID", source=source)
    aligned = pd.DataFrame(
        {
            "elapsed_s": times,
            "timestamp_utc": pd.NaT,
            "reference_inputs_supported": True,
            "motion_inputs_supported": True,
            "motion_forest_disagrees_with_reference_forest": pd.array(
                [False] * len(times), dtype="boolean"
            ),
            "input_file_sha256": "a" * 64,
            "raw_source_sha256": "PRIVATE-FALSE-DIGEST",
            "model_sha256": "b" * 64,
            "benchmark_sha256": "c" * 64,
            "worksheet": "PRIVATE-EXCEL-NAME",
            **dict.fromkeys(METHODS, "ground"),
        }
    )
    return flight, aligned


def test_time_alignment_breaks_gaps_keeps_isolated_samples_and_distinct_support():
    flight, rows = case([0, 1, 2, 100, 101], [0, np.nan, 5, np.nan, 1])
    rows["timestamp_utc"] = pd.Timestamp("2026-01-01T00:00:00Z") + pd.to_timedelta(
        rows.elapsed_s, unit="s"
    )
    rows.loc[2, "motion_inputs_supported"] = False
    rows.loc[2, "motion_forest"] = "unknown"
    rows.loc[2, "motion_forest_disagrees_with_reference_forest"] = pd.NA
    fig = comparison_figure(flight.frame, rows)
    by_name = {t.name: t for t in fig.data}
    assert fig.layout.hovermode == "x unified" and fig.layout.hoversubplots == "axis"
    assert all(t.xaxis in ("x", None) for t in fig.data)
    assert [(s.x0, s.x1) for s in fig.layout.shapes] == [(2, 100)]
    signal = by_name["Ground speed"]
    assert signal.y == (0, None, 5, None, None, 1)
    assert signal.marker.size == (6, 0, 6, 0, 0, 6)
    # Equal labels on both sides of a long unobserved interval have distinct runs.
    assert tuple(by_name["Ground"].x)[:6] == (0, 2, None, 100, 101, None)
    assert by_name["Unsupported"].marker.symbol == "x"
    hover = by_name["Phase estimates"]
    assert list(hover.x) == rows.elapsed_s.tolist()
    assert list(hover.customdata[2]) == [
        "ground",
        "ground",
        "unsupported",
        "unsupported",
        "unsupported",
        "2026-01-01T00:00:02+00:00",
        "5 kt",
    ]
    assert hover.customdata[1][-1] == "Unavailable"
    assert all(method in hover.hovertemplate for method in METHODS.values())


def test_singleton_missing_signals_and_private_metadata():
    f, rows = case([0], [np.nan], "PRIVATE-OUTCOME-SOURCE")
    rows["reference_inputs_supported"] = False
    rows["motion_inputs_supported"] = False
    rows["motion_forest_disagrees_with_reference_forest"] = pd.array([pd.NA], dtype="boolean")
    fig = comparison_figure(f.frame, rows)
    assert tuple(fig.layout.xaxis.range) == (-0.5, 0.5)
    assert list(fig.data[0].y) == [0, None, 1, None, 2, None, 3, None, 4, None]
    page = comparison_html(f, rows)
    assert "PRIVATE-" not in page
    assert '<span class="source">unknown</span>' in page
    assert "No physical phase channels" in page and "one observation" in page
    assert "No observations have comparable" in page and "Recording aaaaaaaaaaaaaaaa" in page
    assert ("b" * 64) in page and ("c" * 64) in page
    for source in ["synthetic", "measured", "simulated"]:
        f.source = source
        assert f'<span class="source">{source}</span>' in comparison_html(f, rows)
