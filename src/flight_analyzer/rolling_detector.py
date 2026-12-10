"""Clock-based robust baseline for transient changes and sustained shifts within a flight phase."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import flight_features
from .models import INPUT_FIELDS, Sample, event_groups

# Floors in native feature units prevent sensor quantization or a constant local
# history from converting a tiny numerical difference into an unbounded score.
SCALE_FLOORS = {
    "airspeed": 1.0,
    "ground_speed": 1.0,
    "vertical_speed": 30.0,
    "pitch": 0.5,
    "roll": 0.5,
    "fuel_rate": 1.0,
    "speed_difference": 0.5,
    "pitch_path_difference": 0.5,
    "heading_change": 0.1,
    "vertical_disagreement": 40.0,
    "position_speed_error": 2.0,
}


@dataclass(frozen=True)
class RollingSettings:
    reference_s: float = 180.0
    recent_s: float = 30.0
    max_gap_s: float = 30.0
    min_reference: int = 6
    min_recent: int = 3

    def __post_init__(self):
        for value in (self.reference_s, self.recent_s, self.max_gap_s):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Rolling windows and maximum gap must be positive finite seconds")
        if any(type(n) is not int or n < 2 for n in (self.min_reference, self.min_recent)):
            raise ValueError("Rolling windows require at least two observations")


@dataclass(frozen=True)
class RollingCalibration:
    settings: RollingSettings
    threshold: float
    quantile: float
    flight_ids: list[str]
    normal_rows: int
    phase_model_sha256: str | None = None
    version: int = 1
    source: str = "unknown"

    def __post_init__(self):
        if self.version != 1 or not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Invalid rolling calibration version or threshold")
        if (
            not 0 < self.quantile < 1
            or type(self.normal_rows) is not int
            or self.normal_rows < 1
            or not isinstance(self.flight_ids, list)
            or not self.flight_ids
            or any(not isinstance(s, str) or not s for s in self.flight_ids)
            or len(set(self.flight_ids)) != len(self.flight_ids)
        ):
            raise ValueError(
                "Rolling calibration requires a quantile and normal validation evidence"
            )
        if self.source not in ("measured", "simulated", "synthetic", "unknown"):
            raise ValueError("Invalid rolling calibration source")
        if self.phase_model_sha256 is not None and not re.fullmatch(
            "[0-9a-f]{64}", self.phase_model_sha256
        ):
            raise ValueError(
                "The rolling calibration phase-model SHA-256 must contain 64 hex digits"
            )

    def as_dict(self):
        return asdict(self)


def load_calibration(path: Path, *, phase_model_sha256: str | None = None) -> RollingCalibration:
    """Read an exported calibration or benchmark and verify its phase predictor identity."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        spec = dict(data.get("calibration", data))
        settings = RollingSettings(**spec.pop("settings"))
        fitted = RollingCalibration(settings=settings, **spec)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Invalid rolling calibration document") from exc
    if fitted.phase_model_sha256 != phase_model_sha256:
        raise ValueError("Rolling calibration requires the same phase model used during validation")
    return fitted


def _block_evidence(values: pd.DataFrame, settings: RollingSettings) -> dict:
    # Extra query timestamps have no values. They allow exact historical-window
    # endpoints even when the input cadence is irregular or an endpoint is absent.
    recent_window = pd.Timedelta(seconds=settings.recent_s)
    cutoffs = values.index - recent_window
    query_index = values.index.union(cutoffs).sort_values()
    historical = values.reindex(query_index).rolling(
        pd.Timedelta(seconds=settings.reference_s), min_periods=settings.min_reference
    )

    def at_cutoff(statistic):
        return statistic.reindex(cutoffs).set_axis(values.index)

    reference = at_cutoff(historical.median())
    scale = at_cutoff(historical.quantile(0.75) - historical.quantile(0.25)) / 1.349
    scale = scale.clip(lower=pd.Series(SCALE_FLOORS), axis=1)
    recent = values.rolling(recent_window, min_periods=settings.min_recent).median()
    # Require a current reading so that stale or absent channels cannot keep an
    # event alive. The change in recent median emphasizes sustained offsets.
    recent = recent.where(values.notna())
    point_z = (values - reference) / scale
    drift_z = (recent - reference) / scale * np.sqrt(settings.min_recent)
    point = point_z.abs().to_numpy()
    drift = drift_z.abs().to_numpy()
    wins = np.nan_to_num(drift, nan=-1.0) > np.nan_to_num(point, nan=-1.0)
    combined = np.fmax(point, drift)
    finite = np.isfinite(combined)
    available = finite.sum(axis=1)
    column = np.where(finite, combined, -1.0).argmax(axis=1)
    rows = np.arange(len(values))
    winner = wins[rows, column]
    feature = values.columns.to_numpy(dtype=object)[column]
    component = np.where(winner, "recent_median", "point").astype(object)
    feature[available == 0] = None
    component[available == 0] = None
    observations = np.where(
        winner, recent.to_numpy()[rows, column], values.to_numpy()[rows, column]
    )
    return {
        "anomaly_score": np.where(available, combined[rows, column], np.nan),
        "rolling_available_channels": available,
        "rolling_feature": feature,
        "rolling_component": component,
        "rolling_observed": np.where(available, observations, np.nan),
        "rolling_expected": np.where(available, reference.to_numpy()[rows, column], np.nan),
        "rolling_scale": np.where(available, scale.to_numpy()[rows, column], np.nan),
    }


def rolling_evidence(frame, phases, settings: RollingSettings = RollingSettings()):
    """Compute scores without labels. Clear both windows at a phase boundary or recording gap."""
    x = flight_features(frame)
    time = frame.time.to_numpy(dtype=float)
    phases = np.asarray(phases, dtype=object)
    if phases.shape != time.shape or pd.isna(phases).any():
        raise ValueError("Rolling detection requires one inferred phase per row, including unknown")
    values = x[list(SCALE_FLOORS)].copy()
    values["vertical_speed"] = x.observed_vertical_speed
    values.index = pd.to_timedelta(time - time[0], unit="s")
    result = pd.DataFrame(
        {
            "phase": phases,
            "anomaly_score": np.nan,
            "rolling_available_channels": 0,
            "rolling_feature": pd.Series([None] * len(time), dtype=object),
            "rolling_component": pd.Series([None] * len(time), dtype=object),
            "rolling_observed": np.nan,
            "rolling_expected": np.nan,
            "rolling_scale": np.nan,
        }
    )
    cuts = np.flatnonzero((phases[1:] != phases[:-1]) | (np.diff(time) > settings.max_gap_s)) + 1
    for block in np.split(np.arange(len(time)), cuts):
        if phases[block[0]] == "unknown" or len(block) <= settings.min_reference:
            continue
        section = values.iloc[block].copy()
        for column in ("heading_change", "vertical_disagreement", "position_speed_error"):
            section.iloc[0, section.columns.get_loc(column)] = np.nan
        if pd.isna(section.vertical_speed.iloc[0]):
            section.iloc[0, section.columns.get_loc("pitch_path_difference")] = np.nan
        for column, data in _block_evidence(section, settings).items():
            result.loc[block, column] = data
    result.index = frame.index
    return result


def calibrate_rolling(
    validation: list[Sample],
    phases: list[np.ndarray],
    *,
    phase_model_sha256=None,
    source="unknown",
    settings: RollingSettings = RollingSettings(),
    quantile: float = 0.99,
):
    """Calibrate on complete reviewed normal validation flights, excluding all disturbed flights."""
    if not 0 < quantile < 1 or len({s.flight_id for s in validation}) != len(validation):
        raise ValueError("Calibration requires a valid quantile and distinct validation flights")
    ids, observations = [], []
    for sample, inferred in zip(validation, phases, strict=True):
        if sample.events:
            continue
        score = rolling_evidence(sample.frame, inferred, settings).anomaly_score.dropna()
        if len(score):
            ids.append(sample.flight_id)
            observations.extend(score.to_numpy())
    if not observations:
        raise ValueError("Rolling calibration requires scorable reviewed normal validation flights")
    return RollingCalibration(
        settings,
        float(np.quantile(observations, quantile)),
        quantile,
        ids,
        len(observations),
        phase_model_sha256,
        source=source,
    )


def analyze_rolling(frame: pd.DataFrame, flight_id: str, phases, calibration: RollingCalibration):
    """Return aligned scores, local reference evidence, availability and consecutive events."""
    rows = rolling_evidence(frame, phases, calibration.settings)
    rows["anomaly_threshold"] = calibration.threshold
    rows["anomaly_flag"] = rows.anomaly_score > calibration.threshold
    time = frame.time.to_numpy()
    events = []
    for indices in event_groups(time, rows.anomaly_flag.to_numpy(), calibration.settings.max_gap_s):
        peak = indices[np.argmax(rows.anomaly_score.to_numpy()[indices])]
        row = rows.iloc[peak]
        feature = row.rolling_feature
        fields = INPUT_FIELDS.get(feature, [feature])
        events.append(
            {
                "flight_id": flight_id,
                "start_s": float(time[indices[0]]),
                "end_s": float(time[indices[-1]]),
                "duration_s": float(time[indices[-1]] - time[indices[0]]),
                "peak_s": float(time[peak]),
                "phase": str(row.phase),
                "score": float(row.anomaly_score),
                "threshold": calibration.threshold,
                "fields": fields,
                "observed": {
                    k: float(frame[k].iloc[peak])
                    if k in frame and pd.notna(frame[k].iloc[peak])
                    else None
                    for k in fields
                },
                "observed_features": {feature: float(row.rolling_observed)},
                "expected": {feature: float(row.rolling_expected)},
                "feature_deviations": {feature: float(row.anomaly_score)},
                "component": row.rolling_component,
                "reference_scale": float(row.rolling_scale),
                "detector": "rolling_iqr",
            }
        )
    return rows, events
