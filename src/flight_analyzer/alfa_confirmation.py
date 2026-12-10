"""Elapsed-time alarm confirmation on measured ALFA sequences grouped by field day."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .external_calibration import collection_days, control_quantiles, operating_point
from .external_sources import ALFA, CMU_DOI
from .external_validation import alfa_predictions
from .models import Sample, event_groups, load_model

CONFIRMATION_SECONDS = (0.0, 0.5, 1.0, 2.0)
MAX_GAP_SECONDS = 1.0


def _confirmed(
    time: np.ndarray, flags: np.ndarray, seconds: float, gap_s: float
) -> list[tuple[int, int]]:
    """Return onset and first causal issue index for each uninterrupted qualifying run."""
    alerts = []
    for group in event_groups(time, flags, gap_s):
        start = int(group[0])
        offset = np.searchsorted(time[group], time[start] + seconds)
        if offset < len(group):
            alerts.append((start, int(group[offset])))
    return alerts


def sequence_result(
    sample: Sample, scores: np.ndarray, threshold: float, seconds: float, gap_s: float
) -> dict:
    time = sample.frame.time.to_numpy(dtype=float)
    scores = np.asarray(scores, dtype=float)
    if (
        time.ndim != 1
        or not len(time)
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
        or scores.shape != time.shape
        or not np.isfinite([threshold, seconds, gap_s]).all()
        or seconds < 0
        or gap_s <= 0
    ):
        raise ValueError(
            "Expected aligned finite increasing times, a finite threshold, positive gap and nonnegative confirmation"
        )
    finite = np.isfinite(scores)
    diffs = np.diff(time)
    supported_s = float(diffs[finite[:-1] & finite[1:] & (diffs <= gap_s)].sum())
    alerts = _confirmed(time, finite & (scores > threshold), seconds, gap_s)
    starts = np.array([time[a] for a, _ in alerts])
    notices = np.array([time[b] for _, b in alerts])
    result = {
        "flight_id": sample.flight_id,
        "rows": len(time),
        "scored_rows": int(finite.sum()),
        "duration_s": float(time[-1] - time[0]),
        "score_supported_s": supported_s,
        "confirmed_starts": len(notices),
    }
    if not sample.events:
        return result
    if len(sample.events) != 1:
        raise ValueError(
            "ALFA sequence evaluation expects one provider interval per affected sequence"
        )
    event = sample.events[0]
    onset, end = event["start_s"], event["end_s"]
    if not time[0] <= onset <= end <= time[-1]:
        raise ValueError("ALFA reference interval falls outside its recording")
    in_fault = (time >= onset) & (time <= end)
    post = (notices >= onset) & (notices <= end)
    fresh = post & (starts >= onset)
    delays = notices[fresh] - onset
    eligible = bool(_confirmed(time, finite & in_fault, seconds, gap_s))
    result.update(
        {
            "fault_family": event["category"],
            "onset_s": onset,
            "end_s": end,
            "pre_onset_s": float(onset - time[0]),
            "pre_onset_starts": int((notices < onset).sum()),
            "post_onset_rows": int(in_fault.sum()),
            "post_onset_scored_rows": int((finite & in_fault).sum()),
            "eligible_for_new_post_onset_start": eligible,
            "post_onset_notices": int(post.sum()),
            "notices_from_pre_onset_runs": int((post & (starts < onset)).sum()),
            "new_post_onset_starts": int(fresh.sum()),
            "first_new_alert_delay_s": float(delays[0]) if len(delays) else None,
        }
    )
    return result


def summarize(sequences: list[dict]) -> dict:
    controls = [r for r in sequences if "onset_s" not in r]
    faults = [r for r in sequences if "onset_s" in r]
    full_s = sum(r["duration_s"] for r in controls)
    score_s = sum(r["score_supported_s"] for r in controls)
    alarms = sum(r["confirmed_starts"] for r in controls)
    pre = sum(r["pre_onset_starts"] for r in faults)
    normal_s = full_s + sum(r["pre_onset_s"] for r in faults)
    delays = [
        r["first_new_alert_delay_s"] for r in faults if r["first_new_alert_delay_s"] is not None
    ]
    eligible = sum(r["eligible_for_new_post_onset_start"] for r in faults)
    return {
        "control_clips": len(controls),
        "control_rows": sum(r["rows"] for r in controls),
        "control_scored_rows": sum(r["scored_rows"] for r in controls),
        "control_exposure_hours": full_s / 3600,
        "control_score_supported_hours": score_s / 3600,
        "control_alert_starts": alarms,
        "control_alert_starts_per_recorded_hour": alarms * 3600 / full_s if full_s else None,
        "fault_clips": len(faults),
        "eligible_fault_clips": eligible,
        "fault_clips_with_post_onset_scores": sum(r["post_onset_scored_rows"] > 0 for r in faults),
        "fault_clips_detected": len(delays),
        "fault_clips_missed": len(faults) - len(delays),
        "missed_eligible_clips": eligible - len(delays),
        "recall_all": len(delays) / len(faults) if faults else None,
        "recall_eligible": len(delays) / eligible if eligible else None,
        "fault_clips_with_any_post_onset_notice": sum(r["post_onset_notices"] > 0 for r in faults),
        "post_onset_notices_from_pre_onset_runs": sum(
            r["notices_from_pre_onset_runs"] for r in faults
        ),
        "pre_onset_alert_starts_in_fault_clips": pre,
        "combined_normal_exposure_hours": normal_s / 3600,
        "combined_normal_alert_starts_per_hour": (alarms + pre) * 3600 / normal_s
        if normal_s
        else None,
        "median_detected_delay_s": float(np.median(delays)) if delays else None,
        "p90_detected_delay_s": float(np.quantile(delays, 0.9)) if delays else None,
    }


def study(model_path: Path, cache: Path, prior_path: Path) -> dict:
    prior_bytes = prior_path.read_bytes()
    prior = json.loads(prior_bytes)
    with model_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        prior["protocol"] != "alfa-leave-field-day-out-v1"
        or prior["data_sha256"] != ALFA.sha256
        or prior["model_sha256"] != digest
        or prior["quantile"] != 0.99
    ):
        raise ValueError("Supply the registered ALFA calibration result for this data and model")
    bundle = load_model(model_path)
    if bundle.training_source != "synthetic":
        raise ValueError("The registered detector must be synthetic-trained")
    samples, scores, excluded = alfa_predictions(bundle, ALFA.fetch(cache))
    days, discrepancies = collection_days(samples)
    detectors = {}
    for name, series in scores.items():
        folds = control_quantiles(samples, series, days)
        registered = prior["detectors"][name]
        for date, fold in folds.items():
            if any(
                not identifier.endswith("_no_failure")
                for identifier in fold["calibration_controls"]
            ):
                raise ValueError("ALFA calibration may use only designated no-failure controls")
            if any(fold[k] != registered["folds"][date][k] for k in fold):
                raise ValueError("Control folds and thresholds must reproduce the registered study")
        cutoffs = [folds[d]["threshold"] for d in days]
        reference = operating_point(samples, series, cutoffs, bundle.window_s)
        if reference != registered["recalibrated"]:
            raise ValueError(
                "The calibrated comparator did not reproduce its registered operating point"
            )
        policies = []
        for seconds in CONFIRMATION_SECONDS:
            details = [
                sequence_result(s, values, cutoff, seconds, MAX_GAP_SECONDS)
                for s, values, cutoff in zip(samples, series, cutoffs, strict=True)
            ]
            policies.append(
                {
                    "confirmation_s": seconds,
                    "all": summarize(details),
                    "by_day": {
                        d: summarize([r for r, day in zip(details, days, strict=True) if day == d])
                        for d in sorted(set(days))
                    },
                    "sequences": details,
                }
            )
        detectors[name] = {
            "calibration_folds": folds,
            "registered_without_confirmation": reference,
            "policies": policies,
        }
    return {
        "protocol": "alfa-causal-alert-confirmation-v1",
        "source": CMU_DOI,
        "data_sha256": ALFA.sha256,
        "registered_calibration_sha256": hashlib.sha256(prior_bytes).hexdigest(),
        "model_sha256": digest,
        "primary_detector": bundle.detector,
        "registered_max_gap_s": bundle.window_s,
        "max_gap_s": MAX_GAP_SECONDS,
        "confirmation_s": list(CONFIRMATION_SECONDS),
        "control_quantile": 0.99,
        "field_days": sorted(set(days)),
        "timestamp_discrepancies": discrepancies,
        "excluded_unknown_status": excluded,
        "detectors": detectors,
    }
