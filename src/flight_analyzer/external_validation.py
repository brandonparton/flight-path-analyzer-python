"""Zero-shot evaluation against independently published phase and fault labels."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from .evaluation import _detection, _forecast_metrics
from .external_sources import (
    ALFA,
    CMU_DOI,
    NGAFID,
    PHASE_CROSSWALK,
    RIT_REPO,
    RIT_REVISION,
    alfa_sequences,
    read_alfa,
    read_ngafid,
)
from .features import flight_features, rule_phases
from .models import (
    PHASES,
    ModelBundle,
    Sample,
    detection_scores,
    event_groups,
    forecast_arrays,
    load_model,
    phase_predictions,
    transition_counts,
)
from .telemetry import UNITS


def phase_transfer(reference: pd.Series, predicted: np.ndarray, time: np.ndarray) -> dict:
    """Score only explicitly comparable classes; keep unmatched predictions in the matrix."""
    mapped = reference.map(PHASE_CROSSWALK)
    mask = mapped.notna().to_numpy()
    classes = list(PHASE_CROSSWALK.values())
    truth, pred = mapped[mask].to_numpy(), predicted[mask]
    breakdown = classification_report(
        truth, pred, labels=classes, output_dict=True, zero_division=0
    )
    all_outputs = PHASES + ["unknown"]
    confusion = [
        [int(np.sum((truth == actual) & (pred == output))) for output in all_outputs]
        for actual in classes
    ]
    # A retained phase on one side of an unmapped interval is not adjacent to
    # the phase on the other side. Count transitions inside each continuous span.
    indices = np.flatnonzero(mask)
    blocks = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    counts = np.zeros(3, dtype=int)
    for block in blocks:
        if len(block):
            counts += transition_counts(
                time[block], mapped.iloc[block].to_numpy(), predicted[block]
            )
    matched, actual, proposed = map(int, counts)
    return {
        "comparable_rows": len(pred),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": breakdown["macro avg"]["f1-score"],
        "per_class": {k: breakdown[k] for k in classes},
        "matrix_truth": classes,
        "matrix_prediction": all_outputs,
        "confusion_matrix": confusion,
        "unmapped_reference_predictions": pd.Series(predicted[~mask]).value_counts().to_dict(),
        "transitions": {
            "matched": matched,
            "actual": actual,
            "proposed": proposed,
            "tolerance_s": 15,
            "recall": matched / actual if actual else None,
            "precision": matched / proposed if proposed else None,
        },
    }


def score_ngafid(model: ModelBundle, path: Path) -> dict:
    flight, reference = read_ngafid(path)
    x = flight_features(flight.frame, model.window_s)
    t = flight.frame.time.to_numpy()
    phase = {
        name: phase_transfer(reference, pred, t)
        for name, pred in {"rules": rule_phases(x), "trained": phase_predictions(model, x)}.items()
    }
    forecast: dict[str, dict] = {}
    for target, selected in model.forecast_method.items():
        if target not in flight.frame:
            continue
        # Evaluate against the logged/derived external target, never an imputed target.
        actual = flight.frame[target].to_numpy()
        forecast[target] = {"unit": UNITS[target], "selected": selected, "methods": {}}
        for method in dict.fromkeys(("persistence", selected)):
            prediction = forecast_arrays(model, x, t, target, method=method)[method]
            width = model.interval_width[target] if method == selected else None
            forecast[target]["methods"][method] = _forecast_metrics(actual, prediction, width)
    return {
        "flight_id": flight.flight_id,
        "rows": len(reference),
        "source_url": NGAFID.url,
        "source_revision": RIT_REVISION,
        "source_sha256": NGAFID.sha256,
        "license": RIT_REPO + "/blob/" + RIT_REVISION + "/LICENSE",
        "label_source": "Researcher manual per-second labels with aviation expert input",
        "reference_support": reference.value_counts().to_dict(),
        "crosswalk": PHASE_CROSSWALK,
        "excluded_phase": "en_route",
        "phase": phase,
        "forecast_horizon_s": model.horizon_s,
        "altitude_reference": "AGL",
        "forecast": forecast,
    }


def onset_alerts(sample: Sample, scores: np.ndarray, threshold: float, max_gap_s: float) -> dict:
    """An alarm already active before a fault cannot count as a new onset detection."""
    time = sample.frame.time.to_numpy()
    runs = event_groups(time, scores > threshold, max_gap_s)
    starts = np.array([time[r[0]] for r in runs])
    onset = sample.events[0]["start_s"] if sample.events else None
    subsequent = starts[starts >= onset] if onset is not None else np.array([])
    return {
        "sequence": sample.flight_id,
        "rows": len(time),
        "fault_family": sample.events[0]["category"] if sample.events else None,
        "onset_s": onset,
        "duration_s": float(time[-1] - time[0]),
        "scored_rows": int(np.isfinite(scores).sum()),
        "alarms": len(runs),
        "pre_onset_alarms": int((starts < onset).sum()) if onset is not None else len(runs),
        "first_new_alert_delay_s": float(subsequent[0] - onset) if len(subsequent) else None,
    }


def alfa_predictions(
    model: ModelBundle, path: Path
) -> tuple[list[Sample], dict[str, list], list[str]]:
    detectors = tuple(dict.fromkeys([model.detector, "isolation_forest", "phase_mad"]))
    scores: dict[str, list] = {key: [] for key in detectors}
    samples, excluded = [], []
    with ZipFile(path) as archive:
        for name in alfa_sequences(archive):
            flight = read_alfa(archive, name)
            if flight.metadata["label_status"] == "unknown":
                excluded.append(name)
                continue
            x = flight_features(flight.frame, model.window_s)
            result, _ = detection_scores(model, x, phase_predictions(model, x), detectors)
            for key in detectors:
                scores[key].append(result[key])
            samples.append(Sample(name, flight.frame, x, flight.events, flight.metadata))
    return samples, scores, excluded


def score_alfa(model: ModelBundle, path: Path) -> dict:
    samples, scores, excluded = alfa_predictions(model, path)
    output = {}
    for key in scores:
        threshold = model.thresholds[key]
        stats = _detection(samples, scores[key], threshold, model.window_s)
        details = [
            onset_alerts(f, s, threshold, model.window_s)
            for f, s in zip(samples, scores[key], strict=True)
        ]
        delays = [
            d["first_new_alert_delay_s"]
            for d in details
            if d["first_new_alert_delay_s"] is not None
        ]
        normal_s = sum(
            d["onset_s"] if d["onset_s"] is not None else d["duration_s"] for d in details
        )
        pre = sum(d["pre_onset_alarms"] for d in details)
        stats["new_alarm_after_onset"] = {
            "detected_sequences": len(delays),
            "fault_sequences": sum(bool(s.events) for s in samples),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "pre_onset_alarm_starts": pre,
            "normal_observation_hours": normal_s / 3600,
            "pre_onset_alarm_starts_per_normal_hour": pre * 3600 / normal_s,
        }
        stats["sequences"] = details
        output[key] = stats
    return {
        "doi": CMU_DOI,
        "source_sha256": ALFA.sha256,
        "license": "CC BY 4.0",
        "sequences": len(samples),
        "rows": sum(len(s.frame) for s in samples),
        "fault_sequences": sum(bool(s.events) for s in samples),
        "excluded_no_ground_truth": excluded,
        "fault_rows": int(sum(s.labels.sum() for s in samples)),
        "deployed_detector": model.detector,
        "threshold_policy": "Frozen global synthetic validation thresholds for this unseen aircraft type",
        "detectors": output,
    }


def benchmark_external(model_path: Path, cache: Path) -> dict:
    """Fetch pinned inputs and score a trusted synthetic-trained model without fitting."""
    model = load_model(model_path)
    if model.training_source != "synthetic":
        raise ValueError("External transfer benchmark requires a synthetic-trained model")
    with model_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "protocol": "independent-transfer-v1",
        "model_file_sha256": digest,
        "model_version": model.version,
        "training_source": model.training_source,
        "random_seed": model.random_seed,
        "sklearn_version": model.sklearn_version,
        "ngafid": score_ngafid(model, NGAFID.fetch(cache)),
        "alfa": score_alfa(model, ALFA.fetch(cache)),
    }
