"""Reproducible, whole-flight experiments and held-out metrics."""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import stat
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import PHASE_FEATURES, TARGETS, rule_phases, supported
from .models import (
    PHASES,
    Sample,
    analyze,
    detection_scores,
    event_groups,
    fit_model,
    forecast_arrays,
    load_model,
    observed_target,
    phase_predictions,
    save_model,
    stabilize_phases,
    threshold_for,
    transition_counts,
)
from .simulation import generate_flight

DEFAULT_CONFIG: dict[str, Any] = {
    "train_flights": 32,
    "validation_flights": 12,
    "test_flights": 18,
    "seed": 9841,
    "test_seed": 29841,
    "window_s": 30,
    "horizon_s": 5,
    "step_s": 5,
    "trees": 80,
    "normal_quantile": 0.99,
}
EXPERIMENT_VERSION = 2


def flight_content_digest(flight: dict) -> str:
    """Hash ordered observations, labels, event parameters and generator metadata."""

    def canonical(value):
        if isinstance(value, float):
            rounded = round(value, 7)
            return int(rounded) if rounded.is_integer() else rounded
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        return value

    payload = json.dumps(canonical(flight), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prepare_splits(config):
    """Separate seed streams and whole flight IDs. Plateau is test-only."""
    splits, manifest = {}, {}
    seed_cursor = config["seed"]
    for split in ("train", "validation", "test"):
        if split == "test":
            seed_cursor = config["test_seed"]
            if (
                seed_cursor
                < config["seed"] + config["train_flights"] + config["validation_flights"]
            ):
                raise ValueError("test seed range must start after the train and validation seeds")
        flights, rows = [], []
        count = config[f"{split}_flights"]
        if not isinstance(count, int) or count < 2:
            raise ValueError(f"{split} needs at least two flights")
        for i in range(count):
            seed = seed_cursor + i
            route = ("valley", "coastal")[(i // 2) % 2]
            if split == "test" and (i // 2) % 2 == 0:
                route = "plateau"
            profile = ("trainer", "commuter")[i % 2]
            # Independent, deterministic durations break reliance on elapsed mission time.
            duration = int(np.random.default_rng(seed).integers(150, 500)) * 5
            flight = generate_flight(
                seed,
                profile=profile,
                duration_s=duration,
                step_s=config["step_s"],
                route=route,
                anomalies=split != "train" and i % 5 != 0,
            )
            s = Sample.prepare(flight, config["window_s"])
            flights.append(s)
            rows.append(
                {
                    "flight_id": s.flight_id,
                    "seed": seed,
                    "profile": profile,
                    "route": route,
                    "duration_s": duration,
                    "rows": len(s.frame),
                    "events": len(s.events),
                    "content_sha256": flight_content_digest(flight),
                }
            )
        splits[split], manifest[split] = flights, rows
        seed_cursor += count
    return splits, manifest


def _classification(samples, predictions):
    truth = np.concatenate([s.frame.flight_phase.to_numpy() for s in samples])
    pred = np.concatenate(predictions)
    labels = PHASES + (["unknown"] if (pred == "unknown").any() else [])
    report = classification_report(truth, pred, labels=PHASES, output_dict=True, zero_division=0)
    # Match each true labeled boundary to one predicted boundary of same destination phase.
    matched = total_true = total_pred = 0
    for sample, predicted in zip(samples, predictions, strict=True):
        t = sample.frame.time.to_numpy()
        y = sample.frame.flight_phase.to_numpy()
        matches, boundaries, proposed = transition_counts(t, y, predicted)
        matched += matches
        total_true += boundaries
        total_pred += proposed
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": report["macro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "per_class": {k: report[k] for k in PHASES},
        "labels": labels,
        "confusion_matrix": confusion_matrix(truth, pred, labels=labels).tolist(),
        "transition_recall_15s": matched / max(total_true, 1),
        "transition_precision_15s": matched / max(total_pred, 1),
    }


def _curve(x, y, points=81):
    indices = np.unique(np.linspace(0, len(x) - 1, min(len(x), points), dtype=int))
    return {"x": x[indices].tolist(), "y": y[indices].tolist()}


def _detection(samples, predictions, threshold, max_gap_s, per_flight=None):
    truth = np.concatenate([s.labels for s in samples])
    scores = np.concatenate(predictions)
    valid = np.isfinite(scores)
    y, score = truth[valid], scores[valid]
    thresholds = per_flight if per_flight is not None else [threshold] * len(samples)
    row_thresholds = np.repeat(thresholds, [len(s.frame) for s in samples])
    flags = score > row_thresholds[valid]
    rankable = len(np.unique(y)) == 2
    precision = recall = fpr = tpr = np.array([])
    if rankable:
        precision, recall, _ = precision_recall_curve(y, score)
        fpr, tpr, _ = roc_curve(y, score)
    # Point recall includes unscored positives as missed observations.
    all_flags = scores > row_thresholds
    false_events = predicted_count = 0
    delays = []
    totals: Counter = Counter()
    hits: Counter = Counter()
    for sample, series, cutoff in zip(samples, predictions, thresholds, strict=True):
        time = sample.frame.time.to_numpy()
        flagged = series > cutoff
        for group in event_groups(time, flagged, max_gap_s):
            predicted_count += 1
            false_events += int(not sample.labels[group].any())
        for event in sample.events:
            inside = (time >= event["start_s"]) & (time <= event["end_s"])
            category = event["category"]
            totals[category] += 1
            detected = time[inside & flagged]
            if len(detected):
                hits[category] += 1
                delays.append(float(detected[0] - event["start_s"]))
    hours = sum((s.frame.time.iloc[-1] - s.frame.time.iloc[0]) / 3600 for s in samples)
    return {
        "precision": float(precision_score(truth, all_flags, zero_division=0)),
        "recall": float(recall_score(truth, all_flags, zero_division=0)),
        "f1": float(f1_score(truth, all_flags, zero_division=0)),
        "average_precision": float(average_precision_score(y, score)) if rankable else None,
        "pr_auc": float(auc(recall, precision)) if rankable else None,
        "roc_auc": float(auc(fpr, tpr)) if rankable else None,
        "false_positive_rate": float(np.mean(flags[~y])) if (~y).any() else None,
        "false_alarms_per_flight_hour": false_events / hours,
        "false_events": false_events,
        "test_hours": float(hours),
        "predicted_events": predicted_count,
        "labeled_events": totals.total(),
        "detected_events": len(delays),
        "event_detection_rate": len(delays) / max(totals.total(), 1),
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
        "by_category": {k: {"detected": hits[k], "events": v} for k, v in sorted(totals.items())},
        "scored_rows": int(valid.sum()),
        "threshold": threshold,
        "precision_recall_curve": _curve(recall, precision),
        "roc_curve": _curve(fpr, tpr),
    }


def _forecast_metrics(actual, predicted, width):
    mask = np.isfinite(actual) & np.isfinite(predicted)
    y, pred = actual[mask], predicted[mask]
    if not len(y):
        return {"rows": 0}
    error = y - pred
    counts, edges = np.histogram(error, bins=24)
    return {
        "rows": len(y),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 and np.var(y) > 0 else None,
        "interval_coverage": float(np.mean(np.abs(error) <= width)) if width is not None else None,
        "residual_histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
    }


def evaluate(model, train, test):
    """Score a fitted bundle and its training-only supervised comparators."""
    cols = list(PHASE_FEATURES)
    x = pd.concat([s.x[cols] for s in train]).fillna(model.phase_fill)
    y = np.concatenate([s.frame.flight_phase.to_numpy() for s in train])
    variants = {
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=28, max_depth=2, random_state=model.random_seed
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=4, random_state=model.random_seed
        ),
    }
    predicted_phases = [phase_predictions(model, s.x) for s in test]
    raw_phases = [phase_predictions(model, s.x, raw=True) for s in test]
    phase = {
        "rules": _classification(test, [rule_phases(s.x) for s in test]),
        "random_forest": _classification(test, raw_phases),
        "random_forest_confirmed_5s": _classification(
            test,
            [
                stabilize_phases(p, s.x.sample_gap_s.to_numpy(), 5, model.window_s)
                for p, s in zip(raw_phases, test, strict=True)
            ],
        ),
        "random_forest_deployed": _classification(test, predicted_phases),
    }
    if model.version == 1:
        del variants["gradient_boosting"]
        del phase["random_forest_confirmed_5s"], phase["random_forest_deployed"]
    for name, estimator in variants.items():
        estimator.fit(x, y)
        class_predictions = []
        for s in test:
            pred = estimator.predict(s.x[cols].fillna(model.phase_fill)).astype(object)
            pred[~supported(s.x).to_numpy()] = "unknown"
            class_predictions.append(pred)
        phase[name] = _classification(test, class_predictions)
    scores = [
        detection_scores(model, s.x, p)[0] for s, p in zip(test, predicted_phases, strict=True)
    ]
    detection = {
        name: _detection(
            test,
            [p[name] for p in scores],
            model.thresholds[name],
            model.window_s,
            [threshold_for(model, name, s.metadata.get("aircraft_type")) for s in test],
        )
        for name in model.thresholds
    }
    subgroups: dict[str, dict] = {}
    for field in ("route", "aircraft_type"):
        groups = [s.metadata.get(field, "unknown") for s in test]
        for value in sorted(set(groups)):
            indices = [i for i, v in enumerate(groups) if v == value]
            subset = [test[i] for i in indices]
            y_phase = np.concatenate([s.frame.flight_phase.to_numpy() for s in subset])
            pred_phase = np.concatenate([predicted_phases[i] for i in indices])
            group = {
                "flights": len(subset),
                "rows": len(y_phase),
                "phase_macro_f1": float(
                    f1_score(y_phase, pred_phase, labels=PHASES, average="macro", zero_division=0)
                ),
            }
            if sum(len(s.events) for s in subset):
                subset_metrics = _detection(
                    subset,
                    [scores[i][model.detector] for i in indices],
                    model.thresholds[model.detector],
                    model.window_s,
                    [
                        threshold_for(model, model.detector, s.metadata.get("aircraft_type"))
                        for s in subset
                    ],
                )
                group.update(
                    {
                        k: subset_metrics[k]
                        for k in (
                            "event_detection_rate",
                            "labeled_events",
                            "average_precision",
                            "false_alarms_per_flight_hour",
                        )
                    }
                )
            subgroups.setdefault(field, {})[value] = group
    forecast = {}
    for target in TARGETS:
        if target not in model.forecast_method:
            continue
        actual = np.concatenate([observed_target(s.x, target).to_numpy() for s in test])
        forecasts = [forecast_arrays(model, s.x, s.frame.time.to_numpy(), target) for s in test]
        predictions = {name: np.concatenate([f[name] for f in forecasts]) for name in forecasts[0]}
        if "training_mean" not in predictions:  # Historic version 1 bundles
            mean = float(pd.concat([s.x[target] for s in train]).mean())
            predictions["training_mean"] = np.where(
                np.isfinite(predictions["persistence"]), mean, np.nan
            )
        forecast[target] = {
            name: _forecast_metrics(
                actual,
                pred,
                getattr(model, "forecast_trials", {})
                .get(target, {})
                .get(name, {})
                .get(
                    "interval_half_width",
                    model.interval_width[target] if name == model.forecast_method[target] else None,
                ),
            )
            for name, pred in predictions.items()
        }
        residuals = np.abs(actual - predictions[model.forecast_method[target]])
        valid = np.isfinite(residuals)
        labels = np.concatenate([s.labels for s in test])
        forecast[target]["residual_anomaly_average_precision"] = (
            float(average_precision_score(labels[valid], residuals[valid]))
            if np.any(labels[valid])
            else None
        )
    metrics = {
        "classification": phase,
        "anomaly": detection,
        "forecast": forecast,
        "subgroups": subgroups,
    }
    if model.version >= 2:
        metrics["pooled_threshold_comparison"] = _detection(
            test,
            [p[model.detector] for p in scores],
            model.thresholds[model.detector],
            model.window_s,
        )
    return metrics


def _regular_entry(path, *, directory=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    return expected(info.st_mode) and not reparse


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_experiment_destination(directory: Path) -> None:
    """Protect prior outputs and finish a model-only run left by a stopped publisher."""
    directory = Path(directory).resolve()
    model = directory / "model.joblib"
    report = directory / "benchmark.json"
    if not os.path.lexists(model) and not os.path.lexists(report):
        return
    if os.path.lexists(model) and not os.path.lexists(report) and _regular_entry(model):
        for stage in directory.glob(".flight-run-*"):
            staged_model = stage / model.name
            staged_report = stage / report.name
            guard = stage / "publisher.sqlite3"
            try:
                if not _regular_entry(stage, directory=True) or not all(
                    _regular_entry(path) for path in (staged_model, staged_report, guard)
                ):
                    continue
                if not staged_model.samefile(model) or guard.stat().st_nlink != 1:
                    continue
                # The owner holds this OS-backed SQLite lock only while linking
                # the two final files. A process exit automatically releases it.
                with closing(
                    sqlite3.connect(guard.as_uri() + "?mode=rw", uri=True, timeout=0)
                ) as lock:
                    marker = lock.execute(
                        "SELECT stage, model_digest, report_digest FROM flight_publication"
                    ).fetchall()
                    if len(marker) != 1 or marker[0][0] != stage.name:
                        continue
                    lock.execute("BEGIN IMMEDIATE")
                    if os.path.lexists(report):
                        break
                    if (_file_digest(model), _file_digest(staged_report)) != marker[0][1:]:
                        raise ValueError(
                            "Interrupted experiment files differ from the publisher's recorded checksums"
                        )
                    os.link(staged_report, report)
            except (FileNotFoundError, sqlite3.DatabaseError):
                continue
            # Only files from the verified, abandoned stage belong to us.
            for path in (staged_model, staged_report, guard):
                path.unlink(missing_ok=True)
            if not any(stage.iterdir()):
                stage.rmdir()
            raise FileExistsError(
                f"Recovered the completed experiment at {directory}; choose a new output directory"
            )
    raise FileExistsError(
        f"Choose a new directory to preserve the existing experiment at {directory}"
    )


def _publish_experiment(directory: Path, model, result) -> None:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".flight-run-") as workspace:
        stage = Path(workspace)
        staged_model = stage / "model.joblib"
        staged_report = stage / "benchmark.json"
        save_model(model, staged_model)
        result["model_sha256"] = _file_digest(staged_model)
        staged_report.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        model_path = directory / staged_model.name
        report_path = directory / staged_report.name
        with closing(sqlite3.connect(stage / "publisher.sqlite3")) as lock:
            lock.execute(
                "CREATE TABLE flight_publication (stage TEXT, model_digest TEXT, report_digest TEXT)"
            )
            lock.execute(
                "INSERT INTO flight_publication VALUES (?, ?, ?)",
                (stage.name, result["model_sha256"], _file_digest(staged_report)),
            )
            lock.commit()
            lock.execute("BEGIN IMMEDIATE")
            try:
                os.link(staged_model, model_path)
                os.link(staged_report, report_path)
            except BaseException:
                # All bytes and the digest were staged before the claim. Never
                # remove a final model if its corresponding report was linked.
                if (
                    model_path.exists()
                    and model_path.samefile(staged_model)
                    and (not report_path.exists() or not report_path.samefile(staged_report))
                ):
                    model_path.unlink()
                raise


def run_experiment(output_dir: Path, config_path: Path | None = None) -> dict:
    """Train, calibrate, score and serialize one registered synthetic experiment."""
    check_experiment_destination(output_dir)
    config = DEFAULT_CONFIG.copy()
    if config_path is not None:
        overrides = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        if not isinstance(overrides, dict) or (set(overrides) - set(config)):
            raise ValueError("configuration contains unknown experiment settings")
        config.update(overrides)
    start = perf_counter()
    splits, manifest = prepare_splits(config)
    return run_prepared_experiment(output_dir, config, splits, manifest, perf_counter() - start)


def run_prepared_experiment(
    output_dir, config, splits, manifest, preparation_s, *, dataset="synthetic", kind="generated"
):
    """Fit and score pre-partitioned flights with the same benchmark protocol."""
    check_experiment_destination(output_dir)
    fit_start = perf_counter()
    m = fit_model(
        splits["train"],
        splits["validation"],
        seed=config["seed"],
        window_s=config["window_s"],
        horizon_s=config["horizon_s"],
        normal_quantile=config["normal_quantile"],
        trees=config["trees"],
    )
    m.training_source = dataset
    score_start = perf_counter()
    metrics = evaluate(m, splits["train"], splits["test"])
    end = perf_counter()

    latency = []
    for s in splits["test"]:
        clock = perf_counter()
        analyze(s.frame, s.flight_id, m, aircraft_type=s.metadata.get("aircraft_type"))
        latency.append((perf_counter() - clock) * 1000)
    result = {
        "dataset": dataset,
        "experiment_kind": kind,
        "experiment_version": EXPERIMENT_VERSION,
        "model_version": m.version,
        "config": config,
        "manifest": manifest,
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "splits": {
            k: {
                "flights": len(v),
                "rows": sum(len(s.frame) for s in v),
                "labeled_events": sum(len(s.events) for s in v),
            }
            for k, v in splits.items()
        },
        "selected_detector": m.detector,
        "validation_average_precision": m.validation_ap,
        "aircraft_type_thresholds": m.profile_thresholds,
        "phase_validation_trials": m.phase_trials,
        "phase_configuration": {
            "min_samples_leaf": m.phase_model.min_samples_leaf,
            "confirmation_s": m.confirmation_s,
            "objective": "0.65 * macro F1 + 0.35 * 15-second transition F1 on validation flights",
        },
        "forecast_validation_trials": m.forecast_trials,
        "forecast_method": m.forecast_method,
        "interval_half_width": m.interval_width,
        "phase_importance": dict(
            zip(PHASE_FEATURES, m.phase_model.feature_importances_, strict=True)
        ),
        "timing": {
            "preparation_s": preparation_s,
            "training_and_calibration_s": score_start - fit_start,
            "evaluation_s": end - score_start,
            "median_analysis_ms_per_test_flight": float(np.median(latency)),
            "raw_frame_bytes": int(
                sum(s.frame.memory_usage(deep=True).sum() for v in splits.values() for s in v)
            ),
        },
        **metrics,
    }
    _publish_experiment(output_dir, m, result)
    return result


def evaluate_saved(directory: Path) -> dict:
    """Regenerate the recorded flights and evaluate a trusted local model artifact."""
    directory = Path(directory)
    record = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    if record.get("experiment_kind") == "curated":
        raise ValueError("Curated re-evaluation requires the original input manifest")
    if record.get("experiment_version") != EXPERIMENT_VERSION:
        raise ValueError(
            "Experiment version lacks compatible flight content digests; train a new run for verified evaluation"
        )
    artifact = directory / "model.joblib"
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != record["model_sha256"]:
        raise ValueError("model checksum differs from the experiment record")
    splits, manifest = prepare_splits(record["config"])
    if manifest != record["manifest"]:
        raise ValueError("regenerated flight manifest differs from the experiment record")
    return evaluate(load_model(artifact), splits["train"], splits["test"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    run_experiment(args.output, args.config)
    print(f"Wrote {args.output / 'benchmark.json'} and {args.output / 'model.joblib'}")


if __name__ == "__main__":
    main()
