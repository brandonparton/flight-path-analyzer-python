import argparse
import hashlib

import numpy as np
import pandas as pd
import pytest

from flight_analyzer import interval_fuel_cli
from flight_analyzer.external_sources import PublicFile
from flight_analyzer.interval_fuel import (
    MODELS,
    PUBLIC_FILES,
    CalibratedIntervalFuel,
    IntervalFuelModel,
    benchmark_public_intervals,
    evaluate_intervals,
    partition,
    prepare_intervals,
)


def fixture(prefix, day, types=("A320", "B789")):
    start = pd.Timestamp("2025-04-01", tz="UTC") + pd.Timedelta(days=day)
    metadata, labels = [], []
    for i in range(6):
        aircraft_type = types[i % len(types)]
        identifier = f"{prefix}-{i}"
        takeoff = start + pd.Timedelta(hours=i)
        metadata.append(
            {
                "flight_id": identifier,
                "takeoff": takeoff,
                "aircraft_type": aircraft_type,
                "landed": takeoff + pd.Timedelta(hours=6),
            }
        )
        for offset in (-1, 6, 25, 45, 180):
            duration = 3 if offset == 25 else 10
            lo = takeoff + pd.Timedelta(minutes=offset)
            labels.append(
                {
                    "flight_id": identifier,
                    "start": lo,
                    "end": lo + pd.Timedelta(minutes=duration),
                    "fuel_kg": (10 if aircraft_type == "A320" else 12) * duration,
                }
            )
    return pd.DataFrame(labels), pd.DataFrame(metadata)


def tables():
    return {
        name: prepare_intervals(*fixture(name, i + 1))
        for i, name in enumerate(("train", "rank", "final"))
    }


def test_partition_by_flight_with_temporal_purge_and_filters():
    sets = tables()
    train = sets["train"]
    train.loc[0, "end"] = sets["rank"].start.min()
    kept, counts = partition(sets)
    assert counts["train"]["boundary_flights_purged"] == 1
    assert counts["train"]["boundary_intervals_purged"] == 5
    assert counts["train"]["below_5_min"] == counts["train"]["start_before_takeoff"] == 6
    assert set(kept["train"].flight_id) == set(train.flight_id) - {train.flight_id.iloc[0]}
    assert len(kept["train"]) == 15
    assert kept["train"].end.max() < kept["rank"].start.min()
    sets["final"].loc[0, "flight_id"] = sets["train"].flight_id.iloc[0]
    with pytest.raises(ValueError, match="overlap"):
        partition(sets)


def test_prepare_rejects_inconsistent_inputs():
    labels, meta = fixture("case", 1)
    for damaged, data, match in (
        (labels.iloc[:-5], meta, "matching"),
        (pd.concat([labels, labels.iloc[:1]]), meta, "unique"),
        (labels.assign(fuel_kg=0), meta, "positive"),
        (labels.assign(end=labels.start), meta, "duration"),
        (labels.assign(fuel_kg=np.nan), meta, "Incomplete"),
    ):
        with pytest.raises(ValueError, match=match):
            prepare_intervals(damaged, data)
    sets = tables()
    sets["train"]["elapsed_min"] = -1
    with pytest.raises(ValueError, match="No eligible"):
        partition(sets)


def test_predictions_use_only_available_inputs_with_unknown_type_fallback():
    kept, _ = partition(tables())
    m = IntervalFuelModel.fit(kept["train"])
    future = pd.DataFrame(
        {
            "aircraft_type": ["A320", "B789", "NEW"],
            "elapsed_min": [6, 45, 3],
            "horizon_min": [5, 10, 15],
        }
    )
    preds = m.predict(future)
    assert set(preds) == set(MODELS)
    assert preds["aircraft_rate"].tolist() == [50, 120, 165]
    for expected in preds.values():
        assert expected[-1] == 165
    # Label permutation cannot affect a frozen prediction.
    for name, values in m.predict(future.assign(fuel_kg=-999, landed="invalid")).items():
        assert preds[name] == pytest.approx(values)
    with pytest.raises(ValueError, match="horizon"):
        m.predict(future.assign(horizon_min=3))
    with pytest.raises(ValueError, match="positive recorded"):
        IntervalFuelModel.fit(kept["train"].assign(fuel_kg=-5))


def test_final_outcomes_do_not_determine_selection_or_validation_band():
    sets = tables()
    original = evaluate_intervals(sets)
    assert original["final"]["aircraft_rate"]["rmse_kg"] == 0
    assert original["final_empirical_band_coverage"] == 1
    sets["final"]["fuel_kg"] += 500
    shifted = evaluate_intervals(sets)
    for key in ("validation", "selected_by_validation_rmse", "validation_90pct_absolute_error_kg"):
        assert original[key] == shifted[key]
    assert shifted["final"]["aircraft_rate"]["mean_error_kg"] == -500
    assert shifted["final_empirical_band_coverage"] == 0


def test_serving_refits_offline_before_any_final_files_exist(tmp_path, monkeypatch):
    def cache_split(name, day):
        labels, flights = fixture(name, day)
        for prefix, data in (("fuel", labels), ("flightlist", flights)):
            key = f"{prefix}_{name}"
            file = tmp_path / f"{key}.parquet"
            data.to_parquet(file)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            monkeypatch.setitem(PUBLIC_FILES, key, PublicFile(file.name, "unused", digest))

    cache_split("train", 1)
    cache_split("rank", 2)
    parser = argparse.ArgumentParser()
    interval_fuel_cli.configure(parser)
    args = parser.parse_args(
        [
            "--cache",
            str(tmp_path),
            "--aircraft-type",
            "a320",
            "--elapsed-min",
            "12",
            "--horizon-min",
            "10",
        ]
    )
    result = interval_fuel_cli.run(args)
    assert result["expected_interval_kg"] == result["aircraft_historical_baseline_kg"] == 100
    assert result["calibration"]["basis"] == "pooled"
    assert result["empirical_90pct_lower_kg"] == result["empirical_90pct_upper_kg"]
    assert len(list(tmp_path.iterdir())) == 4
    cache_split("final", 3)
    assert (
        benchmark_public_intervals(tmp_path)["selected_by_validation_rmse"]
        == result["selected_model"]
    )


def test_user_estimate_restricts_training_support_and_disjoint_labels():
    kept, _ = partition(tables())
    with pytest.raises(ValueError, match="separate flights"):
        CalibratedIntervalFuel.fit(kept["train"], kept["train"])
    model = CalibratedIntervalFuel.fit(kept["train"], kept["rank"])
    for args, message in [
        (("X", 6, 10), "Unknown aircraft"),
        (("A320", 600, 10), "elapsed_min"),
        (("B789", 6, 5), "horizon_min"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.estimate(*args)
