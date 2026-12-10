"""Train and apply CPU models to a single, time-ordered flight at a time."""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, f1_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeRegressor

from .features import (
    ANOMALY_FEATURES,
    CHANNELS,
    PHASE_FEATURES,
    TARGETS,
    flight_features,
    rule_phases,
    supported,
)

MODEL_VERSION = 2
PHASES = ["ground", "takeoff", "climb", "cruise", "descent", "approach", "landing"]
FORECAST_FEATURES = list(PHASE_FEATURES) + ["fuel_rate", "fuel_rate_change", "roll"]
DETECTORS = ("phase_mad", "isolation_forest", "pca", "lof", "one_class_svm", "global_z", "phase_z")
# Numerical resolution floors in the engineered feature's units. The smallest
# plausible scale prevents constant training features from creating infinities.
SCALE_FLOOR = pd.Series(
    dict(
        zip(
            ANOMALY_FEATURES,
            [
                0.1,
                0.1,
                3,
                40,
                2,
                0.1,
                1,
                0.1,
                0.04,
                1,
                2,
                0.1,
                0.5,
                30,
                0.5,
                1,
                1,
                0.5,
                0.25,
                0.5,
            ],
            strict=True,
        )
    )
)
INPUT_FIELDS = {
    "airspeed_change": ["airspeed"],
    "ground_speed_change": ["ground_speed"],
    "vertical_acceleration": ["vertical_speed"],
    "vertical_disagreement": ["altitude", "vertical_speed"],
    "speed_difference": ["ground_speed", "airspeed"],
    "heading_change": ["heading"],
    "roll": ["roll"],
    "pitch_change": ["pitch"],
    "fuel_rate_change": ["fuel_rate"],
    "fuel_disagreement": ["fuel_rate", "fuel_kg"],
    "position_speed_error": ["latitude", "longitude", "ground_speed"],
    "airspeed_deviation": ["airspeed"],
    "vertical_speed_deviation": ["vertical_speed"],
    "fuel_rate_deviation": ["fuel_rate"],
    "roll_deviation": ["roll"],
    "track_heading_difference": ["latitude", "longitude", "heading"],
    "wind_change": ["airspeed", "ground_speed"],
    "pitch_deviation": ["pitch"],
    "pitch_path_difference": ["pitch", "vertical_speed", "airspeed"],
}


def future_rows(time: np.ndarray, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Match each target only to an earlier observation one physical horizon away."""
    time = np.asarray(time, dtype=float)
    if not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("Forecast horizon must be positive and finite")
    if time.ndim != 1 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Forecast times must be finite and strictly increasing")
    target = np.arange(1, len(time))
    # Search backward from the target so appending future observations cannot
    # alter a published forecast, even on irregular or very fine sample clocks.
    desired = time[target] - horizon_s
    right = np.minimum(np.searchsorted(time, desired), target - 1)
    left = np.maximum(right - 1, 0)
    left_error = np.abs((time[target] - time[left]) - horizon_s)
    right_error = np.abs((time[target] - time[right]) - horizon_s)
    origin = np.where(left_error < right_error, left, right)
    tolerance = min(1e-7, 1e-7 * horizon_s)
    matched = np.minimum(left_error, right_error) <= tolerance
    return origin[matched], target[matched]


@dataclass
class Sample:
    flight_id: str
    frame: pd.DataFrame
    x: pd.DataFrame
    events: list[dict]
    metadata: dict = field(default_factory=dict)

    @classmethod
    def prepare(cls, flight: dict, window_s: float) -> "Sample":
        frame = pd.DataFrame(flight["records"])
        return cls(
            flight["flight_id"],
            frame,
            flight_features(frame, window_s),
            flight.get("events", []),
            flight.get("metadata", {}),
        )

    @property
    def labels(self) -> np.ndarray:
        flags = np.zeros(len(self.frame), dtype=bool)
        for event in self.events:
            flags |= self.frame.time.between(event["start_s"], event["end_s"]).to_numpy()
        return flags


@dataclass
class ModelBundle:
    random_seed: int
    window_s: float
    horizon_s: float
    phase_model: RandomForestClassifier
    phase_fill: pd.Series
    centers: pd.DataFrame
    scales: pd.DataFrame
    forest: IsolationForest
    forecast_fill: pd.Series
    regressors: dict
    novelty_models: dict
    z_mean: pd.Series
    z_std: pd.Series
    phase_mean: pd.DataFrame
    phase_std: pd.DataFrame
    thresholds: dict[str, float] = field(default_factory=dict)
    detector: str = "phase_mad"
    interval_width: dict[str, float] = field(default_factory=dict)
    forecast_method: dict[str, str] = field(default_factory=dict)
    validation_ap: dict[str, float] = field(default_factory=dict)
    version: int = MODEL_VERSION
    sklearn_version: str = sklearn.__version__
    training_source: str = "synthetic"
    confirmation_s: float = 0.0
    phase_trials: list[dict] = field(default_factory=list)
    profile_thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    forecast_candidates: dict = field(default_factory=dict)
    forecast_means: dict = field(default_factory=dict)
    forecast_trials: dict = field(default_factory=dict)


def stabilize_phases(
    raw: np.ndarray, gaps: np.ndarray, seconds: float, max_gap: float
) -> np.ndarray:
    """Confirm changes with consecutive elapsed evidence within one recording."""
    result = raw.copy()
    active = pending = "unknown"
    elapsed = 0.0
    for i, (value, gap) in enumerate(zip(raw, gaps, strict=True)):
        if value == "unknown" or active == "unknown" or gap > max_gap:
            active = pending = value
            elapsed = 0.0
        elif value == active:
            pending, elapsed = active, 0.0
        else:
            elapsed = elapsed + gap if pending == value else 0.0
            pending = value
            if elapsed >= seconds:
                active = value
        result[i] = active
    return result


def phase_predictions(model: ModelBundle, x: pd.DataFrame, *, raw: bool = False) -> np.ndarray:
    values = model.phase_model.predict(x[list(PHASE_FEATURES)].fillna(model.phase_fill)).astype(
        object
    )
    values[~supported(x).to_numpy()] = "unknown"
    if raw or not model.confirmation_s:
        return values
    return stabilize_phases(values, x.sample_gap_s.to_numpy(), model.confirmation_s, model.window_s)


def phase_reference(raw: pd.DataFrame, phases: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    centers, scales = {}, {}
    for name in ["all", *PHASES]:
        rows = raw if name == "all" else raw.loc[phases == name]
        if rows.empty:
            continue
        center = rows.median()
        centers[name] = center
        scales[name] = (1.4826 * (rows - center).abs().median()).clip(lower=SCALE_FLOOR)
    return pd.DataFrame(centers).T, pd.DataFrame(scales).T


def standardized(x: pd.DataFrame, phases: np.ndarray, centers: pd.DataFrame, scales: pd.DataFrame):
    names = np.where(np.isin(phases, centers.index), phases, "all")
    mu = centers.reindex(names).fillna(centers.loc["all"]).set_axis(x.index)
    scale = scales.reindex(names).fillna(scales.loc["all"]).set_axis(x.index)
    return (x[centers.columns] - mu) / scale


def detection_scores(model: ModelBundle, x: pd.DataFrame, phases: np.ndarray, names=DETECTORS):
    z = standardized(x, phases, model.centers, model.scales)
    # Zero is the known phase median in this standardized space.
    values = z.fillna(0)
    coverage = z.drop(columns="missing_after_observation").count(axis=1)
    scores = {}
    for name in names:
        required = 2 if name in {"global_z", "phase_mad", "phase_z"} else 6
        if name == "global_z":
            score = ((x[model.z_mean.index] - model.z_mean) / model.z_std).abs().max(axis=1)
        elif name == "phase_mad":
            score = z.abs().max(axis=1)
        elif name == "phase_z":
            score = standardized(x, phases, model.phase_mean, model.phase_std).abs().max(axis=1)
        elif name == "pca":
            estimator = model.novelty_models[name]
            reconstruction = estimator.inverse_transform(estimator.transform(values))
            score = ((values - reconstruction) ** 2).mean(axis=1)
        else:
            estimator = model.forest if name == "isolation_forest" else model.novelty_models[name]
            score = -estimator.score_samples(values.to_numpy() if name == "lof" else values)
        scores[name] = np.where(
            (coverage >= required) | (x.missing_after_observation > 0), score, np.nan
        )
    return scores, z


@dataclass
class ForecastModel:
    horizon_s: float
    regressors: dict
    forecast_fill: pd.Series
    forecast_candidates: dict
    forecast_means: dict


FORECAST_METHODS = ("persistence", "training_mean", "ridge", "decision_tree", "gradient_boosting")


def observed_target(x: pd.DataFrame, target: str) -> pd.Series:
    """Evaluate and originate forecasts from observed target values only."""
    return x["observed_vertical_speed"] if target == "vertical_speed" else x[target]


def fit_forecast_model(samples: list[Sample], horizon_s: float, *, seed: int = 0) -> ForecastModel:
    """Fit direct horizon-specific increments, with predictors available at the origin."""
    if not samples or not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("Forecast training requires flights and a positive finite horizon")
    origins, deltas, observations = [], [], []
    for sample in samples:
        ix, iy = future_rows(sample.frame.time.to_numpy(), horizon_s)
        origins.append(sample.x.iloc[ix][FORECAST_FEATURES])
        channels = np.column_stack([observed_target(sample.x, target) for target in TARGETS])
        deltas.append(channels[iy] - channels[ix])
        observations.append(channels)
    inputs = pd.concat(origins, ignore_index=True)
    changes = np.concatenate(deltas)
    raw = np.concatenate(observations)
    fill = inputs.median().fillna(0)
    design = inputs.fillna(fill)
    regressors, candidates, means = {}, {}, {}
    for i, target in enumerate(TARGETS):
        mask = np.isfinite(changes[:, i])
        if mask.sum() < 3:
            continue
        means[target] = float(np.nanmean(raw[:, i]))
        predictors, response = design.loc[mask], changes[mask, i]
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
        regressors[target] = reg.fit(predictors, response)
        candidates[target] = {
            "decision_tree": DecisionTreeRegressor(
                max_depth=6, min_samples_leaf=8, random_state=seed
            ),
            "gradient_boosting": GradientBoostingRegressor(
                n_estimators=32, max_depth=2, min_samples_leaf=8, random_state=seed
            ),
        }
        for estimator in candidates[target].values():
            estimator.fit(predictors, response)
    return ForecastModel(horizon_s, regressors, fill, candidates, means)


def forecast_arrays(
    model: ModelBundle | ForecastModel,
    x: pd.DataFrame,
    time: np.ndarray,
    target: str,
    *,
    method: str | None = None,
):
    ix, iy = future_rows(time, model.horizon_s)
    methods = (
        ("persistence", "ridge")
        if getattr(model, "version", MODEL_VERSION) == 1
        else FORECAST_METHODS
    )
    predictions = {k: np.full(len(time), np.nan) for k in ((method,) if method else methods)}
    if target not in model.regressors or not len(ix):
        return predictions
    baseline = observed_target(x, target).to_numpy()[ix]
    design = x[FORECAST_FEATURES].iloc[ix].fillna(model.forecast_fill)
    for name, values in predictions.items():
        if name == "persistence":
            values[iy] = baseline
        elif name == "training_mean":
            values[iy] = np.where(np.isfinite(baseline), model.forecast_means[target], np.nan)
        else:
            estimator = (
                model.regressors[target]
                if name == "ridge"
                else model.forecast_candidates[target][name]
            )
            values[iy] = baseline + estimator.predict(design)
    return predictions


def transition_counts(time, truth, predictions, tolerance_s=15):
    """Maximum one-to-one matches by destination within the clock tolerance."""
    true_ix = np.flatnonzero(truth[1:] != truth[:-1]) + 1
    pred_ix = np.flatnonzero(predictions[1:] != predictions[:-1]) + 1
    candidates: dict[str, deque[float]] = defaultdict(deque)
    for i in pred_ix:
        candidates[predictions[i]].append(time[i])
    matches = 0
    for j in true_ix:
        queue = candidates[truth[j]]
        while queue and queue[0] < time[j] - tolerance_s:
            queue.popleft()
        # Earliest compatible prediction preserves later candidates for subsequent
        # transitions into the same phase during circuits or go-arounds.
        if queue and queue[0] <= time[j] + tolerance_s:
            queue.popleft()
            matches += 1
    return matches, len(true_ix), len(pred_ix)


def select_phase_model(train_x, train_y, validation, fill, trees, seed, window_s):
    """Rank a fixed grid by validation row macro F1 and transition F1."""
    cols = list(PHASE_FEATURES)
    truth = np.concatenate([s.frame.flight_phase for s in validation])
    best_score = -1.0
    trials = []
    for leaf in (3, 8):
        classifier = RandomForestClassifier(
            n_estimators=trees,
            max_depth=12,
            min_samples_leaf=leaf,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        ).fit(train_x, train_y)
        raw = []
        for s in validation:
            pred = classifier.predict(s.x[cols].fillna(fill)).astype(object)
            pred[~supported(s.x).to_numpy()] = "unknown"
            raw.append(pred)
        for confirmation in (0, 5, 10):
            predictions = [
                stabilize_phases(p, s.x.sample_gap_s.to_numpy(), confirmation, window_s)
                for p, s in zip(raw, validation, strict=True)
            ]
            macro = float(
                f1_score(
                    truth,
                    np.concatenate(predictions),
                    labels=PHASES,
                    average="macro",
                    zero_division=0,
                )
            )
            counts = [
                transition_counts(s.frame.time.to_numpy(), s.frame.flight_phase.to_numpy(), p)
                for p, s in zip(predictions, validation, strict=True)
            ]
            matches, boundaries, proposed = np.sum(counts, axis=0)
            transition = float(2 * matches / max(boundaries + proposed, 1))
            score = 0.65 * macro + 0.35 * transition
            trials.append(
                dict(
                    min_samples_leaf=leaf,
                    confirmation_s=confirmation,
                    macro_f1=macro,
                    transition_f1_15s=transition,
                    objective=score,
                )
            )
            if score > best_score:
                best_score, selected, selected_seconds = score, classifier, confirmation
    return selected, selected_seconds, trials


def fit_model(
    train: list[Sample],
    validation: list[Sample],
    *,
    seed: int,
    window_s: float,
    horizon_s: float,
    normal_quantile: float = 0.99,
    trees: int = 80,
) -> ModelBundle:
    """Fit only on clean training flights; calibrate using independent validation flights."""
    ids = [s.flight_id for s in train + validation]
    if not train or not validation or len(set(ids)) != len(ids):
        raise ValueError("training and validation require unique, disjoint flight IDs")
    if any(s.events for s in train):
        raise ValueError("training requires normal flights without injected events")
    if not 0 < normal_quantile < 1 or horizon_s <= 0:
        raise ValueError("invalid threshold quantile or forecast horizon")
    x = pd.concat([s.x for s in train], ignore_index=True)
    y = np.concatenate([s.frame.flight_phase.to_numpy() for s in train])
    cols = list(PHASE_FEATURES)
    phase_fill = x[cols].median().fillna(0)
    classifier, confirmation, phase_trials = select_phase_model(
        x[cols].fillna(phase_fill), y, validation, phase_fill, trees, seed, window_s
    )
    phases = []
    for sample in train:
        raw_phase = classifier.predict(sample.x[cols].fillna(phase_fill)).astype(object)
        raw_phase[~supported(sample.x).to_numpy()] = "unknown"
        phases.append(
            stabilize_phases(raw_phase, sample.x.sample_gap_s.to_numpy(), confirmation, window_s)
        )
    fitted_phases = np.concatenate(phases)
    centers, scales = phase_reference(x[list(ANOMALY_FEATURES)], fitted_phases)
    z = standardized(x, fitted_phases, centers, scales)
    forest = IsolationForest(
        n_estimators=trees, random_state=seed, max_samples=min(256, len(x)), n_jobs=1
    )
    forest.fit(z.fillna(0))
    subset = z.fillna(0).sample(n=min(1200, len(z)), random_state=seed)
    novelty_models = {
        "pca": PCA(n_components=0.9, svd_solver="full").fit(z.fillna(0)),
        "lof": LocalOutlierFactor(n_neighbors=min(20, len(subset) - 1), novelty=True).fit(
            subset.to_numpy()
        ),
        "one_class_svm": OneClassSVM(nu=0.025, gamma="scale").fit(subset),
    }
    forecasts = fit_forecast_model(train, horizon_s, seed=seed)
    raw = x[list(ANOMALY_FEATURES)]
    means = raw.groupby(fitted_phases).mean()
    stds = raw.groupby(fitted_phases).std(ddof=0).clip(lower=SCALE_FLOOR, axis=1)
    means.loc["all"] = raw.mean()
    stds.loc["all"] = raw.std(ddof=0).clip(lower=SCALE_FLOOR)
    model = ModelBundle(
        seed,
        window_s,
        horizon_s,
        classifier,
        phase_fill,
        centers,
        scales,
        forest,
        forecasts.forecast_fill,
        forecasts.regressors,
        novelty_models,
        means.loc["all"],
        stds.loc["all"],
        means,
        stds,
    )
    model.confirmation_s = confirmation
    model.phase_trials = phase_trials
    model.forecast_candidates = forecasts.forecast_candidates
    model.forecast_means = forecasts.forecast_means
    labels = np.concatenate([s.labels for s in validation])
    scores = [detection_scores(model, s.x, phase_predictions(model, s.x))[0] for s in validation]
    for name in DETECTORS:
        score = np.concatenate([result[name] for result in scores])
        mask = np.isfinite(score)
        clean = score[mask & ~labels]
        if not len(clean):
            continue
        model.thresholds[name] = float(np.quantile(clean, normal_quantile))
        model.validation_ap[name] = (
            float(average_precision_score(labels[mask], score[mask]))
            if np.any(labels[mask])
            else 0.0
        )
    # Pool unknown or weakly represented aircraft types. Never calibrate thresholds
    # on the flight being analyzed, even when its distribution changes.
    profiles = dict.fromkeys(s.metadata.get("aircraft_type") for s in validation)
    for profile in profiles:
        if not isinstance(profile, str) or not profile:
            continue
        group = [i for i, s in enumerate(validation) if s.metadata.get("aircraft_type") == profile]
        if len(group) < 2:
            continue
        for name in model.thresholds:
            clean = np.concatenate([scores[i][name][~validation[i].labels] for i in group])
            clean = clean[np.isfinite(clean)]
            if len(clean) >= 100:
                model.profile_thresholds.setdefault(profile, {})[name] = float(
                    np.quantile(clean, normal_quantile)
                )
    if not model.validation_ap:
        raise ValueError("validation needs scorable normal telemetry")
    model.detector = max(model.validation_ap, key=lambda name: model.validation_ap[name])
    for target in forecasts.regressors:
        errors: dict[str, list] = {name: [] for name in FORECAST_METHODS}
        for s in validation:
            predictions = forecast_arrays(model, s.x, s.frame.time.to_numpy(), target)
            for method, predicted in predictions.items():
                residual = np.abs(observed_target(s.x, target).to_numpy() - predicted)
                errors[method].extend(residual[np.isfinite(residual) & ~s.labels].tolist())
        if errors["ridge"]:
            method = min(errors, key=lambda k: np.mean(errors[k]))
            model.forecast_trials[target] = {
                k: {
                    "validation_mae": float(np.mean(v)),
                    "interval_half_width": float(np.quantile(v, 0.90)),
                    "pairs": len(v),
                }
                for k, v in errors.items()
            }
            model.forecast_method[target] = method
            model.interval_width[target] = float(np.quantile(errors[method], 0.90))
    return model


def event_groups(time: np.ndarray, flags: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    flagged = np.flatnonzero(flags)
    if not len(flagged):
        return []
    split = (np.diff(flagged) != 1) | (np.diff(time[flagged]) > max_gap_s)
    return list(np.split(flagged, np.flatnonzero(split) + 1))


def group_events(frame, flight_id, result, z, model, features):
    time = frame.time.to_numpy()
    events = []
    for indices in event_groups(time, result.anomaly_flag.to_numpy(), model.window_s):
        peak = indices[np.argmax(result.anomaly_score.to_numpy()[indices])]
        phase = str(result.phase.iloc[peak])
        contribution = z.iloc[peak].abs().dropna().nlargest(3)
        contribution = contribution[contribution > 0]
        fields = list(
            dict.fromkeys(field for k in contribution.index for field in INPUT_FIELDS.get(k, []))
        )
        if "missing_after_observation" in contribution:
            recent = frame.iloc[:peak].loc[lambda data: data.time >= time[peak] - model.window_s]
            fields.extend(
                k
                for k in frame
                if k in CHANNELS
                and pd.isna(frame[k].iloc[peak])
                and k not in fields
                and recent[k].notna().any()
            )
        observed = {
            k: (float(frame[k].iloc[peak]) if pd.notna(frame[k].iloc[peak]) else None)
            for k in fields
            if k in frame
        }
        reference = (
            model.centers.loc[phase] if phase in model.centers.index else model.centers.loc["all"]
        )
        if model.detector == "global_z":
            reference = model.z_mean
        elif model.detector == "phase_z":
            reference = model.phase_mean.loc[phase if phase in model.phase_mean.index else "all"]
        events.append(
            {
                "flight_id": flight_id,
                "start_s": float(time[indices[0]]),
                "end_s": float(time[indices[-1]]),
                "duration_s": float(time[indices[-1]] - time[indices[0]]),
                "phase": phase,
                "score": float(result.anomaly_score.iloc[peak]),
                "threshold": float(result.anomaly_threshold.iloc[peak]),
                "peak_s": float(time[peak]),
                "fields": fields,
                "observed": observed,
                "observed_features": {k: float(features[k].iloc[peak]) for k in contribution.index},
                "expected": {
                    k: float(reference[k]) for k in contribution.index if pd.notna(reference[k])
                },
                "feature_deviations": contribution.to_dict(),
                "detector": model.detector,
            }
        )
    return events


def threshold_for(model: ModelBundle, detector: str, aircraft_type: str | None = None) -> float:
    profiles = getattr(model, "profile_thresholds", {})
    return profiles.get(aircraft_type, {}).get(detector, model.thresholds[detector])


def analyze(
    frame: pd.DataFrame,
    flight_id: str,
    model: ModelBundle | None = None,
    *,
    aircraft_type: str | None = None,
):
    """Produce aligned predictions and grouped events, retaining every source observation."""
    x = flight_features(frame, model.window_s if model else 30)
    result = pd.DataFrame(index=frame.index)
    result["phase"] = phase_predictions(model, x) if model else rule_phases(x)
    result["anomaly_score"] = np.nan
    result["anomaly_flag"] = False
    result["anomaly_threshold"] = np.nan
    for target in TARGETS:
        for col in (
            f"expected_{target}",
            f"{target}_lower",
            f"{target}_upper",
            f"{target}_residual",
        ):
            result[col] = np.nan
    if model is None:
        return result, []
    scores, z = detection_scores(model, x, result.phase.to_numpy(), (model.detector,))
    if model.detector == "global_z":
        z = (x[model.z_mean.index] - model.z_mean) / model.z_std
    elif model.detector == "phase_z":
        z = standardized(x, result.phase.to_numpy(), model.phase_mean, model.phase_std)
    result["anomaly_score"] = scores[model.detector]
    result["anomaly_threshold"] = threshold_for(model, model.detector, aircraft_type)
    result["anomaly_flag"] = result.anomaly_score > result.anomaly_threshold
    for target, method in model.forecast_method.items():
        forecast = forecast_arrays(model, x, frame.time.to_numpy(), target, method=method)[method]
        result[f"expected_{target}"] = forecast
        result[f"{target}_residual"] = observed_target(x, target) - forecast
        result[f"{target}_lower"] = forecast - model.interval_width[target]
        result[f"{target}_upper"] = forecast + model.interval_width[target]
    return result, group_events(frame, flight_id, result, z, model, x)


def save_model(model: ModelBundle, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> ModelBundle:
    """Load a locally trained, trusted bundle. Joblib deserialization can execute code."""
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle) or bundle.version not in (1, MODEL_VERSION):
        raise ValueError("incompatible model bundle; retrain the current experiment")
    if bundle.sklearn_version != sklearn.__version__:
        raise ValueError("scikit-learn version mismatch; retrain in the current environment")
    return bundle
