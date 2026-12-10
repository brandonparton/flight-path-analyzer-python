"""Forecast transfer and interval coverage on independently recorded flight telemetry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .evaluation import prepare_splits
from .external_calibration import collection_days
from .external_sources import ALFA, CMU_DOI, NGAFID, alfa_sequences, read_alfa, read_ngafid
from .features import TARGETS, flight_features
from .measured_fuel import CIRRUS, read_cirrus_flight
from .models import (
    FORECAST_METHODS,
    ForecastModel,
    ModelBundle,
    fit_forecast_model,
    forecast_arrays,
    future_rows,
    load_model,
)
from .telemetry import UNITS, Flight, resample

CADENCES = (1, 5)
HORIZONS = (5, 15)
MAX_SAMPLE_AGE_S = 0.5
COVERAGE = 0.90
METHODS = ("selected", "persistence")


@dataclass
class FrozenForecast:
    model: ForecastModel | ModelBundle
    window_s: float
    selected: dict[str, str]
    widths: dict[str, dict[str, float]]


def _reference_models(
    model_path: Path, reference: Path, horizons: Path
) -> tuple[list[FrozenForecast], dict]:
    benchmark = json.loads(reference.read_text(encoding="utf-8"))
    horizon_study = json.loads(horizons.read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != benchmark["model_sha256"]:
        raise ValueError("The supplied model must match the synthetic benchmark checksum")
    bundle = load_model(model_path)
    if bundle.training_source != "synthetic" or bundle.horizon_s != HORIZONS[0]:
        raise ValueError("Supply the five-second synthetic reference model")
    split, manifest = prepare_splits(benchmark["config"])
    fingerprint = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        manifest != benchmark["manifest"]
        or fingerprint != horizon_study["reference_manifest_sha256"]
    ):
        raise ValueError(
            "The synthetic benchmark and horizon study require the same flight manifest"
        )
    if horizon_study["interval_nominal_coverage"] != COVERAGE:
        raise ValueError("Interval coverage must match the synthetic calibration study")
    records = {entry["seconds"]: entry["targets"] for entry in horizon_study["horizons"]}
    frozen = []
    for horizon in HORIZONS:
        settings = records[horizon]
        selected = {}
        widths = {}
        for target in TARGETS:
            methods = settings[target]["methods"]
            selected[target] = min(
                FORECAST_METHODS, key=lambda method: methods[method]["validation_mae"]
            )
            widths[target] = {
                label: methods[name]["interval_half_width"]
                for label, name in (("selected", selected[target]), ("persistence", "persistence"))
            }
        model: ForecastModel | ModelBundle
        if horizon == bundle.horizon_s:
            if selected != bundle.forecast_method or any(
                widths[k]["selected"] != v for k, v in bundle.interval_width.items()
            ):
                raise ValueError("Five-second validation settings differ from the supplied model")
            model = bundle
        else:
            model = fit_forecast_model(split["train"], horizon, seed=bundle.random_seed)
        frozen.append(FrozenForecast(model, bundle.window_s, selected, widths))
    return frozen, {
        "five_second_bundle_sha256": digest,
        "synthetic_manifest_sha256": fingerprint,
        "reference_config": benchmark["config"],
        "synthetic_horizon_record_sha256": hashlib.sha256(horizons.read_bytes()).hexdigest(),
        "reference_environment": benchmark["environment"],
    }


def recording_errors(
    flight: Flight, forecast: FrozenForecast, cadence_s: int, day: str
) -> pd.DataFrame:
    """Evaluate both methods on common observed pairs on a past-only regular clock."""
    grid = resample(flight, interval_s=cadence_s, max_age_s=MAX_SAMPLE_AGE_S)
    for channel in ("airspeed", "ground_speed"):
        if channel in grid:
            grid[channel] = grid[channel].mask(grid[channel].lt(0))
    times = grid.time.to_numpy()
    x = flight_features(grid, forecast.window_s)
    origin, target_row = future_rows(times, forecast.model.horizon_s)
    observations = grid.observation_time.to_numpy()
    records = []
    for target in forecast.selected:
        y = grid[target].to_numpy(dtype=float) if target in grid else np.full(len(grid), np.nan)
        predicted = forecast_arrays(
            forecast.model, x, times, target, method=forecast.selected[target]
        )[forecast.selected[target]][target_row]
        baseline = y[origin]
        records.append(
            pd.DataFrame(
                {
                    "target": target,
                    "flight_id": flight.flight_id,
                    "day": day,
                    "control": flight.metadata.get("label_status") == "provider"
                    and not flight.events,
                    "origin_available": np.isfinite(baseline),
                    "target_available": np.isfinite(y[target_row]),
                    "selected": predicted - y[target_row],
                    "persistence": baseline - y[target_row],
                    "elapsed": observations[target_row] - observations[origin],
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def _metrics(errors: np.ndarray, widths: np.ndarray) -> dict:
    finite = np.isfinite(errors) & np.isfinite(widths)
    if not finite.any():
        return {"rows": 0, "coverage": None, "mean_interval_width": None, "interval_score": None}
    return {
        "rows": int(finite.sum()),
        "coverage": float(np.mean(np.abs(errors[finite]) <= widths[finite])),
        "mean_interval_width": float(2 * np.mean(widths[finite])),
        "interval_score": float(
            np.mean(
                2 * widths[finite]
                + (2 / (1 - COVERAGE)) * np.maximum(0, np.abs(errors[finite]) - widths[finite])
            )
        ),
    }


def _score(rows: pd.DataFrame, widths: dict[str, float], recalibrate: bool) -> dict:
    common = rows[np.isfinite(rows.selected) & np.isfinite(rows.persistence)]
    elapsed = common.elapsed.to_numpy()
    result: dict = {
        "recordings_with_scheduled_pairs": int(rows.flight_id.nunique()),
        "clips_with_pairs": int(common.flight_id.nunique()),
        "scheduled_pairs": len(rows),
        "origin_available": int(rows.origin_available.sum()),
        "target_available": int(rows.target_available.sum()),
        "common_pairs": len(common),
        "actual_elapsed_range_s": [float(elapsed.min()), float(elapsed.max())]
        if len(elapsed)
        else None,
    }
    for method in METHODS:
        error = common[method].to_numpy(dtype=float)
        record = {
            "mae": float(np.abs(error).mean()) if len(error) else None,
            "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else None,
            "signed_bias": float(error.mean()) if len(error) else None,
            "frozen": _metrics(error, np.full(len(error), widths[method])),
        }
        if recalibrate:
            w = common["heldout_" + method].to_numpy(dtype=float)
            record["field_day_recalibrated"] = _metrics(error, w)
        result[method] = record
    return result


def interval_comparison(rows: pd.DataFrame, widths: dict[str, float], *, recalibrate: bool) -> dict:
    """Pool paired residuals, with other-day interval calibration from entire control clips."""
    if rows.groupby("flight_id").day.nunique().gt(1).any():
        raise ValueError("A recording cannot span evaluation groups")
    if not recalibrate:
        return {"all": _score(rows, widths, False)}
    rows = rows.copy()
    for method in METHODS:
        rows["heldout_" + method] = np.nan
    common = np.isfinite(rows.selected) & np.isfinite(rows.persistence)
    folds = {}
    for day in sorted(rows.day.unique()):
        test = rows.day == day
        calibration = rows.loc[~test & rows.control & common]
        half_widths = {}
        for method in METHODS:
            radius = (
                float(np.quantile(np.abs(calibration[method]), COVERAGE, method="higher"))
                if len(calibration)
                else None
            )
            rows.loc[test, "heldout_" + method] = np.nan if radius is None else radius
            half_widths[method] = radius
        folds[day] = {
            "calibration_clips": sorted(calibration.flight_id.unique()),
            "calibration_days": sorted(calibration.day.unique()),
            "calibration_pairs": len(calibration),
            "half_widths": half_widths,
            "held_out": _score(rows.loc[test], widths, True),
        }
    return {
        "all": _score(rows, widths, True),
        "control_clips": _score(rows[rows.control], widths, True),
        "fault_clips": _score(rows[~rows.control], widths, True),
        "folds": folds,
    }


def _source_results(
    flights: list[Flight], days: list[str], forecasts: list[FrozenForecast], recalibrate: bool
) -> list[dict]:
    runs = []
    for forecast in forecasts:
        for cadence in CADENCES:
            blocks = [
                recording_errors(f, forecast, cadence, d)
                for f, d in zip(flights, days, strict=True)
            ]
            errors = pd.concat(blocks, ignore_index=True)
            results = {}
            for target in TARGETS:
                if not any(target in f.frame for f in flights):
                    results[target] = {"available": False, "unit": UNITS[target]}
                    continue
                rows = errors[errors.target == target]
                results[target] = {
                    "available": True,
                    "unit": UNITS[target],
                    "selected_method": forecast.selected[target],
                    "synthetic_half_widths": forecast.widths[target],
                    **interval_comparison(rows, forecast.widths[target], recalibrate=recalibrate),
                }
            runs.append(
                {"cadence_s": cadence, "horizon_s": forecast.model.horizon_s, "targets": results}
            )
    return runs


def study(model_path: Path, cache: Path, reference: Path, horizons: Path) -> dict:
    forecasts, provenance = _reference_models(model_path, reference, horizons)
    measured = []
    excluded = []
    with ZipFile(ALFA.fetch(cache)) as archive:
        for name in alfa_sequences(archive):
            flight = read_alfa(archive, name)
            if flight.metadata["label_status"] == "provider":
                measured.append(flight)
            else:
                excluded.append(name)
    days, discrepancies = collection_days(measured)
    cessna, _ = read_ngafid(NGAFID.fetch(cache))
    cirrus = read_cirrus_flight(CIRRUS.fetch(cache))
    return {
        "protocol": "measured-forecast-cadence-v1",
        "nominal_coverage": COVERAGE,
        "maximum_prior_sample_age_s": MAX_SAMPLE_AGE_S,
        "cadences_s": list(CADENCES),
        "horizons_s": list(HORIZONS),
        **provenance,
        "alfa": {
            "source": CMU_DOI,
            "sha256": ALFA.sha256,
            "data_source": "measured",
            "altitude_reference": "MSL",
            "airspeed_reference": "MAVLink HUD airspeed, airframe dependent",
            "recordings": len(measured),
            "source_rows": sum(len(f.frame) for f in measured),
            "collection_days": sorted(set(days)),
            "recordings_by_day": {
                day: sorted(f.flight_id for f, d in zip(measured, days, strict=True) if d == day)
                for day in sorted(set(days))
            },
            "unknown_status_exclusions": excluded,
            "clock_discrepancies": discrepancies,
            "runs": _source_results(measured, days, forecasts, True),
        },
        "ngafid": {
            "source": NGAFID.url,
            "sha256": NGAFID.sha256,
            "data_source": "measured",
            "altitude_reference": "AGL",
            "airspeed_reference": "true",
            "negative_speed_samples": {
                k: int(cessna.frame[k].lt(0).sum()) for k in ("airspeed", "ground_speed")
            },
            "recordings": 1,
            "source_rows": len(cessna.frame),
            "flight_id": cessna.flight_id,
            "runs": _source_results([cessna], [cessna.flight_id], forecasts, False),
        },
        "cirrus": {
            "source": CIRRUS.url,
            "sha256": CIRRUS.sha256,
            "data_source": "measured",
            "altitude_reference": cirrus.metadata["altitude_reference"],
            "airspeed_reference": cirrus.metadata["airspeed_reference"],
            "recordings": 1,
            "source_rows": cirrus.metadata["source_rows"],
            "normalized_rows": len(cirrus.frame),
            "flight_id": cirrus.flight_id,
            "negative_speed_samples": {
                k: int(cirrus.frame[k].lt(0).sum()) for k in ("airspeed", "ground_speed")
            },
            "runs": _source_results([cirrus], [cirrus.flight_id], forecasts, False),
        },
    }
