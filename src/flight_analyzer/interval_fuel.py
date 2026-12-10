"""Expected interval fuel mass on the published Open Fuel Burn Dataset (PRC)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .external_sources import PublicFile

RECORD = "https://zenodo.org/records/19184662"
DIGESTS = {
    "flightlist_final": "4d67d4bd88081a9986c9327636467c2e99c7d6d6eafe070b0516a54cc2c64990",
    "flightlist_rank": "ce2807ad8adf8212c068eb6a1d73b3480a174ac6a167dab93d0bed4d356ceaaf",
    "flightlist_train": "70d4fbf0824e54a8657d3a87002a7dda98469dfd02c6c05bb2fdbdc83e5b5387",
    "fuel_final": "87fda164e39ba7faa7ae7e2ac39f7f7fd01fdb61f13d5af4edfa4f6b08be24f4",
    "fuel_rank": "25ac3903b7df7f97fd1dd1729a9383741422320bace33967aa7c8d23ec7edca4",
    "fuel_train": "c7f22a18659db2e3d47948ccde0c6ff2aa350db56aa0c987114d175ce411170d",
}
PUBLIC_FILES = {
    key: PublicFile(f"{key}.parquet", f"{RECORD}/files/{key}.parquet?download=1", digest)
    for key, digest in DIGESTS.items()
}
SPLITS = ("train", "rank", "final")
MODELS = ("global_rate", "aircraft_rate", "aircraft_elapsed_rate", "gradient_boosting")
# Minutes since recorded takeoff. These are elapsed-time bins, not flight phase labels.
ELAPSED_EDGES = (10, 25, 60, 120, 240, 480)
HORIZON_LABELS = ("5–10 min", ">10–20 min", ">20–40 min", ">40–60 min")


def _horizons(minutes):
    return pd.cut(minutes, [5, 10, 20, 40, 60], include_lowest=True, labels=HORIZON_LABELS)


def prepare_intervals(fuel: pd.DataFrame, flights: pd.DataFrame) -> pd.DataFrame:
    """Join independent interval labels and takeoff/type metadata; retain all rows for audit."""
    labels = fuel[["flight_id", "start", "end", "fuel_kg"]].copy()
    metadata = flights[["flight_id", "takeoff", "aircraft_type"]].copy()
    if labels.isna().any().any() or metadata.isna().any().any():
        raise ValueError("Incomplete PRC fuel label, aircraft type or time")
    if (
        metadata.flight_id.duplicated().any()
        or labels.duplicated(["flight_id", "start", "end"]).any()
        or set(labels.flight_id) != set(metadata.flight_id)
    ):
        raise ValueError(
            "PRC intervals require unique labels and matching complete flight metadata"
        )
    table = labels.merge(metadata, on="flight_id", validate="many_to_one")
    for field in ("start", "end", "takeoff"):
        table[field] = pd.to_datetime(table[field], errors="raise", utc=True)
    table["horizon_min"] = (table.end - table.start).dt.total_seconds() / 60
    table["elapsed_min"] = (table.start - table.takeoff).dt.total_seconds() / 60
    if (
        not np.isfinite(table.fuel_kg).all()
        or not np.isfinite(table[["horizon_min", "elapsed_min"]]).all().all()
        or (table.fuel_kg <= 0).any()
        or (table.horizon_min <= 0).any()
    ):
        raise ValueError("PRC labels must have finite positive mass and positive duration")
    return table


def partition(
    tables: dict[str, pd.DataFrame], splits: tuple[str, ...] = SPLITS
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Enforce complete-flight partitions and strict separation of observed label times."""
    kept, diagnostics = {}, {}
    seen: set[str] = set()
    for i, split in enumerate(splits):
        table = tables[split]
        ids = set(table.flight_id)
        if seen & ids:
            raise ValueError("Flight identifiers overlap across PRC partitions")
        seen |= ids
        purge_ids = set()
        if i + 1 < len(splits):
            boundary = tables[splits[i + 1]].start.min()
            purge_ids = set(table.loc[table.end >= boundary, "flight_id"])
        elif split == "rank":
            # Published start of the final partition. Serving never opens final labels.
            boundary = pd.Timestamp("2025-10-01", tz="UTC")
            purge_ids = set(table.loc[table.end >= boundary, "flight_id"])
        purged = table.flight_id.isin(purge_ids)
        duration_ok = table.horizon_min.between(5, 60)
        after_takeoff = table.elapsed_min >= 0
        eligible = table.loc[~purged & duration_ok & after_takeoff].reset_index(drop=True)
        if eligible.empty:
            raise ValueError(f"No eligible PRC intervals in {split}")
        kept[split] = eligible
        diagnostics[split] = {
            "source_intervals": len(table),
            "source_flights": len(ids),
            "below_5_min": int((table.horizon_min < 5).sum()),
            "above_60_min": int((table.horizon_min > 60).sum()),
            "start_before_takeoff": int((~after_takeoff).sum()),
            "boundary_flights_purged": len(purge_ids),
            "boundary_intervals_purged": int(purged.sum()),
            "eligible_intervals": len(eligible),
            "eligible_flights": int(eligible.flight_id.nunique()),
            "aircraft_types": int(eligible.aircraft_type.nunique()),
            "first_start_utc": eligible.start.min().isoformat(),
            "last_end_utc": eligible.end.max().isoformat(),
        }
    return kept, diagnostics


@dataclass
class IntervalFuelModel:
    """Frozen historical rates and gradient boosting, all fitted on training flights."""

    global_rate: float
    type_rates: dict
    elapsed_rates: dict
    type_codes: dict
    regressor: HistGradientBoostingRegressor

    @staticmethod
    def _inputs(frame: pd.DataFrame, codes: dict) -> np.ndarray:
        data = frame[["horizon_min", "elapsed_min"]].to_numpy(dtype=float)
        if (
            not np.isfinite(data).all()
            or (data[:, 1] < 0).any()
            or ((data[:, 0] < 5) | (data[:, 0] > 60)).any()
        ):
            raise ValueError(
                "Fuel estimates require a 5–60 minute horizon and nonnegative elapsed minutes"
            )
        return np.column_stack((frame.aircraft_type.map(codes).to_numpy(dtype=float), data))

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> IntervalFuelModel:
        if frame.empty or not np.isfinite(frame.fuel_kg).all() or (frame.fuel_kg <= 0).any():
            raise ValueError("Expected positive recorded training fuel masses")
        codes = {name: i for i, name in enumerate(sorted(frame.aircraft_type.unique()))}
        values = cls._inputs(frame, codes)
        elapsed_bin = np.searchsorted(ELAPSED_EDGES, values[:, 2], side="right")
        grouped = frame.assign(elapsed_bin=elapsed_bin).groupby(["aircraft_type", "elapsed_bin"])
        sums = grouped[["fuel_kg", "horizon_min"]].sum()
        rates = (sums.fuel_kg / sums.horizon_min)[grouped.flight_id.nunique() >= 5]
        types = frame.groupby("aircraft_type")[["fuel_kg", "horizon_min"]].sum()
        regressor = HistGradientBoostingRegressor(
            categorical_features=[0],
            max_iter=90,
            max_leaf_nodes=15,
            learning_rate=0.08,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        with threadpool_limits(1):
            regressor.fit(values, frame.fuel_kg)
        return cls(
            float(frame.fuel_kg.sum() / frame.horizon_min.sum()),
            (types.fuel_kg / types.horizon_min).to_dict(),
            rates.to_dict(),
            codes,
            regressor,
        )

    def predict(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """Predict kg using only aircraft type, known elapsed time and requested horizon."""
        values = self._inputs(frame, self.type_codes)
        horizon, elapsed = values[:, 1], values[:, 2]
        type_rates = frame.aircraft_type.map(self.type_rates).fillna(self.global_rate).to_numpy()
        bins = np.searchsorted(ELAPSED_EDGES, elapsed, side="right")
        rates = np.array(
            [
                self.elapsed_rates.get((t, b), rate)
                for t, b, rate in zip(frame.aircraft_type, bins, type_rates, strict=True)
            ]
        )
        with threadpool_limits(1):
            predicted = np.maximum(0, self.regressor.predict(values))
        # An unknown aircraft has no trained categorical mass profile.
        predicted = np.where(np.isnan(values[:, 0]), self.global_rate * horizon, predicted)
        return dict(
            zip(
                MODELS,
                (self.global_rate * horizon, type_rates * horizon, rates * horizon, predicted),
                strict=True,
            )
        )


def _metrics(frame, predicted):
    delta = predicted - frame.fuel_kg.to_numpy()
    return {
        "intervals": len(frame),
        "flights": int(frame.flight_id.nunique()),
        "mae_kg": float(np.mean(np.abs(delta))),
        "rmse_kg": float(np.sqrt(np.mean(delta**2))),
        "mean_error_kg": float(np.mean(delta)),
    }


@dataclass
class CalibratedIntervalFuel:
    model: IntervalFuelModel
    validation_metrics: dict
    selected: str
    pooled_half_width_kg: float
    calibration: dict
    ranges: dict

    @classmethod
    def fit(cls, train: pd.DataFrame, validation: pd.DataFrame) -> CalibratedIntervalFuel:
        if (
            set(train.flight_id) & set(validation.flight_id)
            or train.end.max() >= validation.start.min()
        ):
            raise ValueError(
                "Training and validation require separate flights and ordered label times"
            )
        model = IntervalFuelModel.fit(train)
        predictions = model.predict(validation)
        metrics = {name: _metrics(validation, y) for name, y in predictions.items()}
        selected = min(MODELS, key=lambda name: metrics[name]["rmse_kg"])
        absolute_error = (validation.fuel_kg - predictions[selected]).abs()
        pooled = float(np.quantile(absolute_error, 0.9, method="higher"))
        calibration = {}
        for label, group in validation.groupby(_horizons(validation.horizon_min), observed=True):
            enough = group.flight_id.nunique() >= 30
            width = (
                np.quantile(absolute_error.loc[group.index], 0.9, method="higher")
                if enough
                else pooled
            )
            calibration[str(label)] = {
                "validation_flights": int(group.flight_id.nunique()),
                "validation_intervals": len(group),
                "half_width_kg": float(width),
                "basis": "horizon" if enough else "pooled",
            }
        ranges = {}
        for aircraft_type, group in train.groupby("aircraft_type"):
            ranges[aircraft_type] = {
                col: [float(group[col].min()), float(group[col].max())]
                for col in ("elapsed_min", "horizon_min")
            }
        return cls(model, metrics, selected, pooled, calibration, ranges)

    def estimate(self, aircraft_type: str, elapsed_min: float, horizon_min: float) -> dict:
        """Estimate a specified interval inside this aircraft type's marginal training ranges."""
        aircraft_type = aircraft_type.strip().upper()
        if aircraft_type not in self.ranges:
            raise ValueError(
                f"Unknown aircraft type {aircraft_type!r}. Supported types: {', '.join(sorted(self.ranges))}"
            )
        bounds = self.ranges[aircraft_type]
        for name, value in (("elapsed_min", elapsed_min), ("horizon_min", horizon_min)):
            lo, hi = bounds[name]
            if not lo <= value <= hi:
                raise ValueError(
                    f"{name} for {aircraft_type} must be within observed training range [{lo:g}, {hi:g}]"
                )
        row = pd.DataFrame(
            [
                {
                    "aircraft_type": aircraft_type,
                    "elapsed_min": elapsed_min,
                    "horizon_min": horizon_min,
                }
            ]
        )
        forecasts = self.model.predict(row)
        estimate = float(forecasts[self.selected][0])
        band = str(_horizons([horizon_min])[0])
        info = self.calibration.get(
            band,
            {
                "basis": "pooled",
                "half_width_kg": self.pooled_half_width_kg,
                "validation_flights": 0,
                "validation_intervals": 0,
            },
        )
        width = info["half_width_kg"]
        return {
            "source_doi": "10.5281/zenodo.19184662",
            "target": "Estimated interval fuel burn (kg), calibrated against ACARS fuel-on-board differences",
            "aircraft_type": aircraft_type,
            "elapsed_since_takeoff_min": elapsed_min,
            "requested_horizon_min": horizon_min,
            "training_ranges": bounds,
            "selected_model": self.selected,
            "expected_interval_kg": estimate,
            "aircraft_historical_baseline_kg": float(forecasts["aircraft_rate"][0]),
            "empirical_90pct_lower_kg": max(0.0, estimate - width),
            "empirical_90pct_upper_kg": estimate + width,
            "validation_horizon_group": band,
            "calibration": info,
        }


def evaluate_intervals(tables: dict[str, pd.DataFrame]) -> dict:
    """Select on September flights, then evaluate once on October by flight and aircraft type."""
    sets, counts = partition(tables)
    train, rank, final = (sets[s] for s in SPLITS)
    fitted = CalibratedIntervalFuel.fit(train, rank)
    selected = fitted.selected
    width = fitted.pooled_half_width_kg
    predictions = fitted.model.predict(final)
    y = predictions[selected]
    final_metrics = {name: _metrics(final, p) for name, p in predictions.items()}
    by_type = {}
    for aircraft_type, group in final.groupby("aircraft_type", sort=True):
        idx = group.index.to_numpy()
        by_type[str(aircraft_type)] = {
            **_metrics(group, y[idx]),
            "seen_in_training": aircraft_type in fitted.model.type_codes,
            "aircraft_rate_mae_kg": _metrics(group, predictions["aircraft_rate"][idx])["mae_kg"],
        }
    by_horizon = {}
    for label, group in final.groupby(_horizons(final.horizon_min), observed=True):
        predicted = y[group.index.to_numpy()]
        half_width = fitted.calibration.get(str(label), {}).get("half_width_kg", width)
        by_horizon[str(label)] = {
            **_metrics(group, predicted),
            "validation_half_width_kg": half_width,
            "final_band_coverage": float(np.mean(np.abs(predicted - group.fuel_kg) <= half_width)),
        }
    return {
        "source_doi": "10.5281/zenodo.19184662",
        "attribution": "Junzi Sun, Enrico Spinielli and Martin Strohmeier (2026), Aircraft Fuel Burn Estimation Data Challenge",
        "license": "CC BY 4.0",
        "source_files_sha256": DIGESTS,
        "partitions": counts,
        "target": "Released interval fuel burn (kg) derived from ACARS fuel-on-board reports",
        "covariates": ["aircraft_type", "elapsed_min_since_takeoff", "requested_horizon_min"],
        "validation": fitted.validation_metrics,
        "selected_by_validation_rmse": selected,
        "final": final_metrics,
        "final_by_aircraft_type": by_type,
        "final_by_requested_horizon": by_horizon,
        "validation_90pct_absolute_error_kg": width,
        "validation_by_requested_horizon": fitted.calibration,
        "final_empirical_band_coverage": float(np.mean(np.abs(y - final.fuel_kg) <= width)),
        "final_macro_flight_mae_kg": float(
            pd.Series(np.abs(y - final.fuel_kg)).groupby(final.flight_id).mean().mean()
        ),
    }


def _read_splits(cache: Path, splits: tuple[str, ...]) -> dict:
    tables = {}
    for split in splits:
        fuel = pd.read_parquet(PUBLIC_FILES[f"fuel_{split}"].fetch(cache))
        flights = pd.read_parquet(PUBLIC_FILES[f"flightlist_{split}"].fetch(cache))
        tables[split] = prepare_intervals(fuel, flights)
    return tables


def benchmark_public_intervals(cache: Path) -> dict:
    return evaluate_intervals(_read_splits(cache, SPLITS))


def fit_public_interval_fuel(cache: Path) -> CalibratedIntervalFuel:
    """Fit the serving estimator using only pinned training and ranking inputs."""
    splits = ("train", "rank")
    eligible, _ = partition(_read_splits(cache, splits), splits)
    return CalibratedIntervalFuel.fit(eligible["train"], eligible["rank"])
