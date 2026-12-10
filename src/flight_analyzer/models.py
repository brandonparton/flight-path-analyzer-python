"""Train and apply CPU models to a single, time-ordered flight at a time."""

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .features import (
    ANOMALY_FEATURES,
    CHANNELS,
    PHASE_FEATURES,
    TARGETS,
    flight_features,
    rule_phases,
    supported,
)

MODEL_VERSION = 1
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
}


def future_rows(time: np.ndarray, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return origin/target index pairs with the specified clock-time separation."""
    desired = time + horizon_s
    target = np.searchsorted(time, desired - 1e-7)
    origin = np.flatnonzero(target < len(time))
    exact = np.isclose(time[target[origin]], desired[origin], atol=1e-7, rtol=0)
    origin = origin[exact]
    return origin, target[origin]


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


def phase_predictions(model: ModelBundle, x: pd.DataFrame) -> np.ndarray:
    values = model.phase_model.predict(x[list(PHASE_FEATURES)].fillna(model.phase_fill)).astype(
        object
    )
    values[~supported(x).to_numpy()] = "unknown"
    return values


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
    return (x[list(ANOMALY_FEATURES)] - mu) / scale


def detection_scores(model: ModelBundle, x: pd.DataFrame, phases: np.ndarray, names=DETECTORS):
    z = standardized(x, phases, model.centers, model.scales)
    # Zero is the known phase median in this standardized space.
    values = z.fillna(0)
    coverage = z.drop(columns="missing_after_observation").count(axis=1)
    scores = {}
    for name in names:
        required = 2 if name in {"global_z", "phase_mad", "phase_z"} else 6
        if name == "global_z":
            score = ((x[list(ANOMALY_FEATURES)] - model.z_mean) / model.z_std).abs().max(axis=1)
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


def fit_forecast_model(samples: list[Sample], horizon_s: float) -> ForecastModel:
    """Fit only the forecast estimators using exact origin and target time pairs."""
    if not samples or not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("Forecast training requires flights and a positive finite horizon")
    origins, deltas = [], []
    for sample in samples:
        ix, iy = future_rows(sample.frame.time.to_numpy(), horizon_s)
        origins.append(sample.x.iloc[ix][FORECAST_FEATURES])
        # The learner forecasts increments, which keeps absolute cruise level and
        # the simulator's two distinct fuel-rate scales out of the intercept.
        deltas.append(
            sample.x.iloc[iy][list(TARGETS)].to_numpy()
            - sample.x.iloc[ix][list(TARGETS)].to_numpy()
        )
    inputs = pd.concat(origins, ignore_index=True)
    changes = np.concatenate(deltas)
    fill = inputs.median().fillna(0)
    regressors = {}
    for i, target in enumerate(TARGETS):
        mask = np.isfinite(changes[:, i])
        if mask.sum() >= 3:
            reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
            regressors[target] = reg.fit(inputs.loc[mask].fillna(fill), changes[mask, i])
    return ForecastModel(horizon_s, regressors, fill)


def forecast_arrays(
    model: ModelBundle | ForecastModel, x: pd.DataFrame, time: np.ndarray, target: str
):
    ix, iy = future_rows(time, model.horizon_s)
    baseline = np.full(len(time), np.nan)
    predicted = baseline.copy()
    if target in model.regressors and len(ix):
        baseline[iy] = x[target].to_numpy()[ix]
        delta = model.regressors[target].predict(
            x[FORECAST_FEATURES].iloc[ix].fillna(model.forecast_fill)
        )
        predicted[iy] = baseline[iy] + delta
    return {"persistence": baseline, "ridge": predicted}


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
    classifier = RandomForestClassifier(
        n_estimators=trees,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    classifier.fit(x[cols].fillna(phase_fill), y)
    phases = classifier.predict(x[cols].fillna(phase_fill))
    centers, scales = phase_reference(x[list(ANOMALY_FEATURES)], phases)
    z = standardized(x, phases, centers, scales)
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
    forecasts = fit_forecast_model(train, horizon_s)
    raw = x[list(ANOMALY_FEATURES)]
    means = raw.groupby(phases).mean()
    stds = raw.groupby(phases).std(ddof=0).clip(lower=SCALE_FLOOR, axis=1)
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
    if not model.validation_ap:
        raise ValueError("validation needs scorable normal telemetry")
    model.detector = max(model.validation_ap, key=lambda name: model.validation_ap[name])
    for target in forecasts.regressors:
        errors: dict[str, list] = {"persistence": [], "ridge": []}
        for s in validation:
            predictions = forecast_arrays(model, s.x, s.frame.time.to_numpy(), target)
            for method, predicted in predictions.items():
                residual = np.abs(s.x[target].to_numpy() - predicted)
                errors[method].extend(residual[np.isfinite(residual) & ~s.labels].tolist())
        if errors["ridge"]:
            method = min(errors, key=lambda k: np.mean(errors[k]))
            model.forecast_method[target] = method
            model.interval_width[target] = float(np.quantile(errors[method], 0.90))
    return model


def event_groups(time: np.ndarray, flags: np.ndarray, max_gap_s: float) -> list[np.ndarray]:
    flagged = np.flatnonzero(flags)
    if not len(flagged):
        return []
    split = (np.diff(flagged) != 1) | (np.diff(time[flagged]) > max_gap_s)
    return list(np.split(flagged, np.flatnonzero(split) + 1))


def group_events(frame, flight_id, result, z, model):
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
                "peak_s": float(time[peak]),
                "fields": fields,
                "observed": observed,
                "expected": {
                    k: float(reference[k]) for k in contribution.index if pd.notna(reference[k])
                },
                "feature_deviations": contribution.to_dict(),
                "detector": model.detector,
            }
        )
    return events


def analyze(frame: pd.DataFrame, flight_id: str, model: ModelBundle | None = None):
    """Produce aligned predictions and grouped events, retaining every source observation."""
    x = flight_features(frame, model.window_s if model else 30)
    result = pd.DataFrame(index=frame.index)
    result["phase"] = phase_predictions(model, x) if model else rule_phases(x)
    result["anomaly_score"] = np.nan
    result["anomaly_flag"] = False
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
        z = (x[list(ANOMALY_FEATURES)] - model.z_mean) / model.z_std
    elif model.detector == "phase_z":
        z = standardized(x, result.phase.to_numpy(), model.phase_mean, model.phase_std)
    result["anomaly_score"] = scores[model.detector]
    result["anomaly_flag"] = result.anomaly_score > model.thresholds[model.detector]
    for target, method in model.forecast_method.items():
        forecast = forecast_arrays(model, x, frame.time.to_numpy(), target)[method]
        result[f"expected_{target}"] = forecast
        result[f"{target}_residual"] = x[target] - forecast
        result[f"{target}_lower"] = forecast - model.interval_width[target]
        result[f"{target}_upper"] = forecast + model.interval_width[target]
    return result, group_events(frame, flight_id, result, z, model)


def save_model(model: ModelBundle, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> ModelBundle:
    """Load a locally trained, trusted bundle. Joblib deserialization can execute code."""
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle) or bundle.version != MODEL_VERSION:
        raise ValueError("incompatible model bundle; retrain the current experiment")
    if bundle.sklearn_version != sklearn.__version__:
        raise ValueError("scikit-learn version mismatch; retrain in the current environment")
    return bundle
