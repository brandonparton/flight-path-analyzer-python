"""Retrospective phase transfer under missing recorder channels, with fresh synthetic test flights."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from .evaluation import _classification, prepare_splits
from .external_sources import NGAFID, PHASE_CROSSWALK, read_ngafid
from .external_validation import phase_transfer
from .features import PHASE_FEATURES, flight_features, rule_phases, supported
from .models import ModelBundle, Sample, load_model, phase_predictions, stabilize_phases

FRESH_TEST_SEED = 834201
PROJECTIONS = {
    "full": (),
    "no_throttle": ("throttle",),
    "no_throttle_or_airspeed": ("throttle", "airspeed"),
}
WITHOUT_THROTTLE = tuple(name for name in PHASE_FEATURES if name != "throttle")
MOTION = (
    "initial_field_height",
    "airspeed",
    "ground_speed",
    "vertical_speed",
    "vertical_speed_mean",
    "pitch",
    "ground_speed_change",
    "recent_min_ground_speed",
    "recent_max_ground_speed",
    "ground_flight_path_angle",
)


def motion_inputs(
    frame: pd.DataFrame, window_s: float, missing: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Construct past-only inputs. Infer departure-field height only from a slow initial fix."""
    clean = frame.drop(columns=list(missing), errors="ignore").copy()
    for name in ("ground_speed", "airspeed"):
        if name in clean:
            clean[name] = clean[name].mask(clean[name].lt(0))
    x = flight_features(clean, window_s)
    x["initial_field_height"] = x.altitude_from_start if x.ground_speed.iloc[0] <= 30 else np.nan
    indexed = pd.Series(x.ground_speed.to_numpy(), index=pd.to_timedelta(clean.time, unit="s"))
    recent = indexed.rolling(pd.Timedelta(seconds=window_s), min_periods=1)
    x["recent_min_ground_speed"] = recent.min().to_numpy()
    x["recent_max_ground_speed"] = recent.max().to_numpy()
    # Vertical and ground-referenced horizontal velocity must be in the same units.
    horizontal_fpm = x.ground_speed.where(x.ground_speed >= 25) * (6076.11549 / 60)
    x["ground_flight_path_angle"] = np.degrees(np.arctan2(x.vertical_speed, horizontal_fpm))
    return x


def motion_rules(x: pd.DataFrame) -> np.ndarray:
    """Fixed exploratory thresholds for the available ground, attitude, and vertical channels."""
    h, speed, rate = x.initial_field_height, x.ground_speed, x.vertical_speed
    takeoff = (
        (h < 150)
        & speed.between(8, 85)
        & (x.recent_min_ground_speed < 45)
        & ((x.ground_speed_change > 0.2) | (rate > 180))
    )
    landing = (h < 150) & (speed < 65) & (x.vertical_speed_mean < -100)
    taxi = (h < 75) & (speed < 25) & (rate.abs() < 100)
    approach = (h < 700) & (rate < -180) & (speed < 100)
    phases = np.select(
        [speed < 8, takeoff, landing, taxi, approach, rate > 180, rate < -180],
        ["ground", "takeoff", "landing", "ground", "approach", "climb", "descent"],
        default="cruise",
    ).astype(object)
    phases[~supported(x).to_numpy()] = "unknown"
    return phases


@dataclass
class Candidate:
    estimator: RandomForestClassifier
    fill: pd.Series

    def predict(self, x: pd.DataFrame, confirmation_s: float, window_s: float) -> np.ndarray:
        pred = self.estimator.predict(x[self.fill.index].fillna(self.fill)).astype(object)
        pred[~supported(x).to_numpy()] = "unknown"
        return stabilize_phases(pred, x.sample_gap_s.to_numpy(), confirmation_s, window_s)

    def description(self) -> dict:
        return {
            "training_fill": self.fill.to_dict(),
            "training_impurity_importance": dict(
                zip(self.fill.index, self.estimator.feature_importances_, strict=True)
            ),
        }


def fit_candidates(train: list[Sample], bundle: ModelBundle) -> dict[str, Candidate]:
    parts = [motion_inputs(s.frame, bundle.window_s, ("throttle",)) for s in train]
    inputs = pd.concat(parts, ignore_index=True)
    labels = np.concatenate([s.frame.flight_phase.to_numpy() for s in train])
    variants = {}
    for name, columns in {"no_throttle_forest": WITHOUT_THROTTLE, "motion_forest": MOTION}.items():
        features = inputs[list(columns)]
        fill = features.median().fillna(0)
        estimator = clone(bundle.phase_model).fit(features.fillna(fill), labels)
        variants[name] = Candidate(estimator, fill)
    return variants


def all_predictions(
    x: pd.DataFrame,
    bundle: ModelBundle,
    variants: dict[str, Candidate],
    *,
    reference_inputs: pd.DataFrame | None = None,
) -> dict:
    native = x if reference_inputs is None else reference_inputs
    return {
        "reference_rules": rule_phases(native),
        "reference_forest": phase_predictions(bundle, native),
        "motion_rules": motion_rules(x),
        **{
            name: variant.predict(x, bundle.confirmation_s, bundle.window_s)
            for name, variant in variants.items()
        },
    }


def score_synthetic(
    samples: list[Sample], bundle: ModelBundle, variants: dict[str, Candidate]
) -> dict:
    result = {}
    for name, missing in PROJECTIONS.items():
        forecasts: dict[str, list] = {}
        for sample in samples:
            features = motion_inputs(sample.frame, bundle.window_s, missing)
            for key, pred in all_predictions(features, bundle, variants).items():
                forecasts.setdefault(key, []).append(pred)
        result[name] = {key: _classification(samples, preds) for key, preds in forecasts.items()}
    return result


def study(model_path: Path, reference: Path, cache: Path) -> dict:
    reference_record = json.loads(reference.read_text(encoding="utf-8"))
    with model_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != reference_record["model_sha256"]:
        raise ValueError("Phase study requires a bundle matching its benchmark checksum")
    bundle = load_model(model_path)
    if bundle.training_source != "synthetic":
        raise ValueError("Phase transfer requires the synthetic reference model")
    config = reference_record["config"] | {"test_seed": FRESH_TEST_SEED}
    split, manifest = prepare_splits(config)
    if any(manifest[k] != reference_record["manifest"][k] for k in ("train", "validation")):
        raise ValueError("Reference training and validation flights must match")
    old = {f["seed"] for fold in reference_record["manifest"].values() for f in fold}
    if old.intersection(f["seed"] for f in manifest["test"]):
        raise ValueError("Fresh synthetic test seeds overlap the benchmark")
    candidates = fit_candidates(split["train"], bundle)
    synthetic = {k: score_synthetic(split[k], bundle, candidates) for k in ("validation", "test")}

    flight, reference_labels = read_ngafid(NGAFID.fetch(cache))
    inputs = motion_inputs(flight.frame, bundle.window_s)
    predictions = all_predictions(inputs, bundle, candidates)
    measured = {
        name: phase_transfer(reference_labels, pred, flight.frame.time.to_numpy())
        for name, pred in predictions.items()
    }
    return {
        "protocol": "measured-phase-transfer-v1",
        "model_sha256": digest,
        "source_environment": reference_record["environment"],
        "synthetic_config": config,
        "manifest": manifest,
        "training": {
            "number_of_flights": len(split["train"]),
            "rows": sum(len(s.frame) for s in split["train"]),
            "forest_parameters": bundle.phase_model.get_params(),
            "confirmation_s": bundle.confirmation_s,
            "candidates": {name: c.description() for name, c in candidates.items()},
        },
        "synthetic": synthetic,
        "measured": {
            "flight_id": flight.flight_id,
            "source_url": NGAFID.url,
            "source_sha256": NGAFID.sha256,
            "reference_support": reference_labels.value_counts().to_dict(),
            "crosswalk": PHASE_CROSSWALK,
            "height_reference": flight.metadata["altitude_reference"],
            "missing_throttle": "throttle" not in flight.frame,
            "negative_airspeed_excluded": int(flight.frame.airspeed.lt(0).sum()),
            "candidates": measured,
        },
    }
