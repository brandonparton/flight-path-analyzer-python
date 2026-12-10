import json

import numpy as np
import pandas as pd
import pytest

from flight_analyzer.simulation import DISTURBANCES, PHASES, generate_flight


def test_scenario_reproducibility_and_identity():
    one = generate_flight(35, duration_s=800)
    assert one == generate_flight(35, duration_s=800)
    assert one["flight_id"] != generate_flight(35)["flight_id"]
    assert one["source"] == "synthetic"
    json.dumps(one, allow_nan=False)


@pytest.mark.parametrize("profile", ["trainer", "commuter"])
def test_undisturbed_fuel_navigation_and_phase_consistency(profile):
    flight = generate_flight(18, profile=profile, route="plateau", anomalies=False, wind_kt=12)
    df = pd.DataFrame(flight["records"])
    assert set(df.flight_phase) == set(PHASES)
    assert df.time.iloc[-1] == 1800
    assert df.time.is_monotonic_increasing
    assert df.fuel_kg.between(0, 3000).all()
    assert df.fuel_kg.is_monotonic_decreasing
    burn = np.trapezoid(df.fuel_rate, df.time / 3600)
    assert burn == pytest.approx(df.fuel_kg.iloc[0] - df.fuel_kg.iloc[-1])
    assert not np.allclose(df.airspeed, df.ground_speed)
    assert flight["events"] == []


def test_disturbances_are_localized_and_all_categories_available():
    sample = generate_flight(23, event_count=12)
    base = pd.DataFrame(generate_flight(23, anomalies=False)["records"])
    dirty = pd.DataFrame(sample["records"])
    assert {e["category"] for e in sample["events"]} == set(DISTURBANCES)
    for event in sample["events"]:
        mask = base.time.between(event["start_s"], event["end_s"])
        assert mask.sum() == event["samples"]
        field = event["fields"][0]
        assert not dirty.loc[mask, field].equals(base.loc[mask, field])
        dirty.loc[mask, field] = base.loc[mask, field]
    pd.testing.assert_frame_equal(dirty, base)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wind_kt": 50},
        {"profile": "missing"},
        {"duration_s": 90},
        {"step_s": 100},
        {"event_count": 13},
        {"cruise_height_ft": 1e5},
        {"duration_s": 21600, "fuel_multiplier": 1.5},
    ],
)
def test_invalid_configurations(kwargs):
    with pytest.raises(ValueError):
        generate_flight(4, **kwargs)


def test_operator_selected_injections_preserve_clean_truth_and_intervals():
    injections = [
        {
            "category": "pitch_excursion",
            "start_s": 150,
            "end_s": 165,
            "severity": 0.5,
            "direction": -1,
        },
        {"category": "missing_telemetry", "start_s": 500, "end_s": 510},
    ]
    clean = generate_flight(17, duration_s=600, anomalies=False)
    experiment = generate_flight(17, duration_s=600, injections=injections)
    assert experiment == generate_flight(17, duration_s=600, injections=injections)
    assert clean["flight_id"] != experiment["flight_id"]
    assert [e["samples"] for e in experiment["events"]] == [4, 3]
    assert experiment["events"][0]["signed_amplitude"] == -2
    assert all(row["pitch"] is None for row in experiment["records"] if 500 <= row["time"] <= 510)
    assert experiment["records"][0] == clean["records"][0]
    faster = generate_flight(
        17, duration_s=600, climb_factor=0.7, descent_factor=0.8, anomalies=False
    )
    assert sum(r["flight_phase"] == "climb" for r in faster["records"]) < sum(
        r["flight_phase"] == "climb" for r in clean["records"]
    )


@pytest.mark.parametrize(
    "event",
    [
        {"category": "bogus", "start_s": 10, "end_s": 20},
        {"category": "sensor_spike", "start_s": 10, "end_s": 20},
        {"category": "pitch_excursion", "start_s": 2, "end_s": 10},
        {"category": "pitch_excursion", "start_s": 5, "end_s": 10, "severity": 0},
        {"category": "pitch_excursion", "start_s": 5, "end_s": 10, "direction": False},
    ],
)
def test_explicit_injections_reject_ambiguous_labels(event):
    with pytest.raises(ValueError):
        generate_flight(3, injections=[event])
