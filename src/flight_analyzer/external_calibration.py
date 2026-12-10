"""Retrospective ALFA operating-point study using complete field-day holdouts."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .external_sources import ALFA, CMU_DOI
from .external_validation import alfa_predictions, onset_alerts
from .models import Sample, load_model
from .telemetry import Flight


def collection_days(samples: list[Sample] | list[Flight]) -> tuple[list[str], dict[str, list[str]]]:
    # Retain entire provider-named field campaigns even when the ROS clock
    # disagrees. Also reject any recorded UTC date split between two folds.
    assigned: dict[str, str] = {}
    groups, discrepancies = [], {}
    for flight in samples:
        match = re.fullmatch(r"carbonZ_(\d{4}-\d\d-\d\d)-.+", flight.flight_id)
        if not match:
            raise ValueError("Missing ALFA provider collection date")
        provider = match[1]
        stamps = pd.to_datetime(flight.frame.timestamp, utc=True, format="ISO8601")
        days = sorted(d.isoformat() for d in stamps.dt.date.unique())
        for day in days:
            if assigned.setdefault(day, provider) != provider:
                raise ValueError("A recorded UTC date would span two calibration folds")
        if days != [provider]:
            discrepancies[flight.flight_id] = days
        groups.append(provider)
    return groups, discrepancies


def control_quantiles(samples: list[Sample], scores: list, days: list[str]) -> dict:
    """Choose one cutoff per held-out date using complete clean clips on other dates."""
    if not (len(samples) == len(scores) == len(days)):
        raise ValueError("ALFA scores and field days must align with the samples")
    folds = {}
    for held_out in sorted(set(days)):
        controls = [
            i
            for i, (sample, day) in enumerate(zip(samples, days, strict=True))
            if day != held_out and not sample.events
        ]
        values = np.concatenate([scores[i] for i in controls]) if controls else np.array([])
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError("Each held-out date requires scored control data on other dates")
        folds[held_out] = {
            "threshold": float(np.quantile(values, 0.99)),
            "calibration_days": sorted({days[i] for i in controls}),
            "calibration_controls": [samples[i].flight_id for i in controls],
            "scored_calibration_rows": len(values),
            "held_out_sequences": [
                s.flight_id for s, d in zip(samples, days, strict=True) if d == held_out
            ],
        }
    return folds


def operating_point(samples, scores, cutoffs, max_gap_s):
    control_rows = control_positives = control_alarms = fault_count = 0
    control_hours = 0.0
    delays = []
    for sample, series, cutoff in zip(samples, scores, cutoffs, strict=True):
        details = onset_alerts(sample, series, cutoff, max_gap_s)
        if sample.events:
            fault_count += 1
            if details["first_new_alert_delay_s"] is not None:
                delays.append(details["first_new_alert_delay_s"])
        else:
            control_rows += details["scored_rows"]
            control_positives += int(np.sum(np.isfinite(series) & (series > cutoff)))
            control_alarms += details["alarms"]
            control_hours += details["duration_s"] / 3600
    return {
        "control_scored_rows": control_rows,
        "control_flagged_rows": control_positives,
        "control_fpr": control_positives / control_rows if control_rows else None,
        "control_exposure_hours": control_hours,
        "control_alarm_starts": control_alarms,
        "control_alarm_starts_per_hour": control_alarms / control_hours if control_hours else None,
        "fault_sequences": fault_count,
        "new_post_onset_alarms": len(delays),
        "event_recall": len(delays) / fault_count if fault_count else None,
        "median_delay_s": float(np.median(delays)) if delays else None,
    }


def calibrate_alfa(model_path: Path, cache: Path) -> dict:
    model = load_model(model_path)
    if model.training_source != "synthetic":
        raise ValueError("Calibration study requires a synthetic-trained model")
    samples, all_scores, excluded = alfa_predictions(model, ALFA.fetch(cache))
    days, discrepancies = collection_days(samples)
    results = {}
    for name, scores in all_scores.items():
        folds = control_quantiles(samples, scores, days)
        frozen = [model.thresholds[name]] * len(samples)
        calibrated = [folds[day]["threshold"] for day in days]
        for date, info in folds.items():
            rows = [i for i, day in enumerate(days) if day == date]
            for label, cutoffs in [("frozen", frozen), ("recalibrated", calibrated)]:
                info[label] = operating_point(
                    [samples[i] for i in rows],
                    [scores[i] for i in rows],
                    [cutoffs[i] for i in rows],
                    model.window_s,
                )
        results[name] = {
            "folds": folds,
            "frozen_threshold": model.thresholds[name],
            "frozen": operating_point(samples, scores, frozen, model.window_s),
            "recalibrated": operating_point(samples, scores, calibrated, model.window_s),
        }
    with model_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "protocol": "alfa-leave-field-day-out-v1",
        "study_type": "retrospective recalibration",
        "source": CMU_DOI,
        "data_sha256": ALFA.sha256,
        "model_sha256": digest,
        "quantile": 0.99,
        "group": "Provider collection date with observed UTC dates kept disjoint across folds",
        "timestamp_discrepancies": discrepancies,
        "field_days": sorted(set(days)),
        "excluded_unlabeled": excluded,
        "detectors": results,
    }
