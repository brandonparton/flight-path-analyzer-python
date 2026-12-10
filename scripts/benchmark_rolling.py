"""Calibrate a phase-aware rolling detector on normal validation flights and evaluate fresh holdouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flight_analyzer.evaluation import _detection, flight_content_digest, prepare_splits
from flight_analyzer.models import (
    Sample,
    detection_scores,
    event_groups,
    load_model,
    phase_predictions,
    threshold_for,
)
from flight_analyzer.rolling_detector import analyze_rolling, calibrate_rolling
from flight_analyzer.simulation import generate_flight


def sustained(seed, window_s):
    samples, manifest = [], []
    for i in range(16):
        duration = (40, 90, 150, 220)[(i // 2) % 4]
        severity = (0.6, 1.0, 1.6, 2.0)[(i // 4 + i % 2) % 4]
        direction = (-1, 1)[(i // 2 + i % 2) % 2]
        events = [
            {
                "category": kind,
                "start_s": start,
                "end_s": start + duration,
                "severity": severity,
                "direction": sign,
            }
            for kind, start, sign in (
                ("sensor_drift", 450, direction),
                ("pitch_excursion", 1150, -direction),
            )
        ]
        flight = generate_flight(
            seed + i,
            duration_s=1800,
            step_s=5,
            profile=("trainer", "commuter")[i % 2],
            route=("plateau", "coastal")[(i // 2) % 2],
            injections=events,
        )
        sample = Sample.prepare(flight, window_s)
        samples.append(sample)
        manifest.append(
            {
                "flight_id": sample.flight_id,
                "rows": len(sample.frame),
                "seed": seed + i,
                "events": flight["events"],
                "content_sha256": flight_content_digest(flight),
            }
        )
    return samples, manifest


def category_outcomes(samples, series, cutoffs, max_gap):
    totals: dict[str, dict] = {}
    for s, scores, cutoff in zip(samples, series, cutoffs, strict=True):
        time = s.frame.time.to_numpy()
        flagged = scores > cutoff
        groups = event_groups(time, flagged, max_gap)
        starts = np.array([time[g[0]] for g in groups])
        for event in s.events:
            start, end, kind = event["start_s"], event["end_s"], event["category"]
            summary = totals.setdefault(
                kind,
                {
                    "events": 0,
                    "with_score": 0,
                    "overlap_hits": 0,
                    "new_onsets": 0,
                    "onset_delays_s": [],
                },
            )
            inside = (time >= start) & (time <= end)
            new = starts[(starts >= start) & (starts <= end)]
            summary["events"] += 1
            summary["with_score"] += int(np.isfinite(scores[inside]).any())
            summary["overlap_hits"] += int(flagged[inside].any())
            if len(new):
                summary["new_onsets"] += 1
                summary["onset_delays_s"].append(float(new[0] - start))
    for summary in totals.values():
        delays = summary.pop("onset_delays_s")
        summary["median_new_onset_delay_s"] = float(np.median(delays)) if delays else None
    return totals


def comparison(model, rolling, samples):
    phases = [phase_predictions(model, s.x) for s in samples]
    baseline = [
        detection_scores(model, s.x, p, (model.detector,))[0][model.detector]
        for s, p in zip(samples, phases, strict=True)
    ]
    adaptive = [
        analyze_rolling(s.frame, s.flight_id, p, rolling)[0].anomaly_score.to_numpy()
        for s, p in zip(samples, phases, strict=True)
    ]
    cutoffs = [
        threshold_for(model, model.detector, s.metadata.get("aircraft_type")) for s in samples
    ]
    common = [np.isfinite(a) & np.isfinite(b) for a, b in zip(baseline, adaptive, strict=True)]
    metrics = {}
    for name, values, default, thresholds in (
        (model.detector, baseline, model.thresholds[model.detector], cutoffs),
        ("rolling_iqr", adaptive, rolling.threshold, [rolling.threshold] * len(samples)),
    ):
        full = _detection(samples, values, default, model.window_s, thresholds)
        shared = [np.where(mask, score, np.nan) for mask, score in zip(common, values, strict=True)]
        matched = _detection(samples, shared, default, model.window_s, thresholds)
        metrics[name] = {
            "all_rows": full,
            "same_available_rows": {
                k: matched[k]
                for k in (
                    "scored_rows",
                    "average_precision",
                    "precision",
                    "recall",
                    "event_detection_rate",
                    "false_alarms_per_flight_hour",
                )
            },
            "by_category": category_outcomes(samples, values, thresholds, model.window_s),
        }
    return {"flights": len(samples), "rows": sum(len(s.frame) for s in samples), "metrics": metrics}


def study(directory: Path):
    reference = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    artifact = directory / "model.joblib"
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != reference["model_sha256"] or reference.get("experiment_kind") != "generated":
        raise ValueError("Study requires a matching synthetic reference model and benchmark")
    config = dict(reference["config"])
    if config["test_seed"] + config["test_flights"] > 69841 or config["test_flights"] != 18:
        raise ValueError(
            "Use the registered 18-flight reference to preserve independent test seeds"
        )
    config["test_seed"] = 69841
    splits, manifest = prepare_splits(config)
    if any(manifest[k] != reference["manifest"][k] for k in ("train", "validation")):
        raise ValueError("Training or validation membership differs from the reference")
    model = load_model(artifact)
    validation = splits["validation"]
    calibration = calibrate_rolling(
        validation,
        [phase_predictions(model, s.x) for s in validation],
        phase_model_sha256=digest,
        source="synthetic",
    )
    targeted, targeted_manifest = sustained(69871, model.window_s)
    return {
        "study": "Rolling phase-aware IQR threshold on independent synthetic flights",
        "dataset": "synthetic",
        "reference_detector": model.detector,
        "calibration": calibration.as_dict(),
        "test_manifest": {"mixed": manifest["test"], "sustained": targeted_manifest},
        "mixed": comparison(model, calibration, splits["test"]),
        "sustained": comparison(model, calibration, targeted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {
        (args.experiment / k).resolve() for k in ("benchmark.json", "model.joblib")
    }:
        parser.error("Choose a separate output for the rolling study")
    output = study(args.experiment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
