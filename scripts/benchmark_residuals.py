"""Evaluate forecast-residual fusion on a fresh synthetic cohort with fixed validation calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from flight_analyzer.evaluation import _detection, prepare_splits
from flight_analyzer.models import analyze, load_model


def channels(sample, model):
    """Put residual channels on comparable units using normal-validation 90% error widths."""
    rows, _ = analyze(
        sample.frame, sample.flight_id, model, aircraft_type=sample.metadata.get("aircraft_type")
    )
    residuals = {
        target: rows[f"{target}_residual"].abs() / width
        for target, width in model.interval_width.items()
        if np.isfinite(width) and width > 0
    }
    magnitude = pd.DataFrame(residuals, index=rows.index).max(axis=1).to_numpy()
    margin = (rows.anomaly_score - rows.anomaly_threshold).to_numpy()
    valid = np.isfinite(margin) & np.isfinite(magnitude)
    return np.where(valid, margin, np.nan), np.where(valid, magnitude, np.nan)


def calibrate(samples, scores):
    normal = ~np.concatenate([s.labels for s in samples])
    margins, peaks = [np.concatenate(v)[normal] for v in zip(*scores, strict=True)]
    finite = np.isfinite(margins) & np.isfinite(peaks)
    if not finite.any():
        raise ValueError(
            "Calibration requires normal observations with both detector and forecast evidence"
        )
    levels = np.quantile(peaks[finite], [0.5, 0.9, 0.99])
    base_levels = np.quantile(margins[finite], [0.5, 0.9])
    base_scale, residual_scale = base_levels[1] - base_levels[0], levels[1] - levels[0]
    if min(base_scale, residual_scale) <= 0:
        raise ValueError("Calibration requires variation in both score distributions")
    combined = np.maximum(
        margins[finite] / base_scale, (peaks[finite] - levels[2]) / residual_scale
    )
    return {
        "detector_scale": float(base_scale),
        "residual_scale": float(residual_scale),
        "residual_cutoff": float(levels[2]),
        "fusion_cutoff": float(np.quantile(combined, 0.99)),
        "normal_validation_rows": int(finite.sum()),
    }


def study(directory: Path, test_seed: int = 49841):
    benchmark = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    artifact = directory / "model.joblib"
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if benchmark.get("experiment_kind") != "generated" or digest != benchmark["model_sha256"]:
        raise ValueError("Study requires a matched synthetic reference model and benchmark")
    config = dict(benchmark["config"])
    if test_seed < config["test_seed"] + config["test_flights"]:
        raise ValueError("Use a new test seed range after the original held-out cohort")
    config["test_seed"] = test_seed
    splits, manifest = prepare_splits(config)
    if any(manifest[k] != benchmark["manifest"][k] for k in ("train", "validation")):
        raise ValueError("Original training or validation flights have changed")
    model = load_model(artifact)
    calibration = calibrate(
        splits["validation"], [channels(s, model) for s in splits["validation"]]
    )
    test = splits["test"]
    margins, peaks = zip(*(channels(s, model) for s in test), strict=True)
    fused = [
        np.maximum(
            base / calibration["detector_scale"],
            (err - calibration["residual_cutoff"]) / calibration["residual_scale"],
        )
        for base, err in zip(margins, peaks, strict=True)
    ]
    comparisons = {
        "detector_margin": (margins, 0.0),
        "forecast_residual_max": (peaks, calibration["residual_cutoff"]),
        "maximum_fusion": (fused, calibration["fusion_cutoff"]),
    }
    return {
        "study": "Forecast residual fusion on independent synthetic flights",
        "dataset": "synthetic",
        "reference_model_sha256": digest,
        "reference_detector": model.detector,
        "reference_horizon_s": model.horizon_s,
        "test_manifest": manifest["test"],
        "calibration": calibration,
        "metrics": {
            k: _detection(test, scores, cutoff, model.window_s)
            for k, (scores, cutoff) in comparisons.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--test-seed", type=int, default=49841)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {
        (args.experiment / name).resolve() for name in ("benchmark.json", "model.joblib")
    }:
        parser.error("Choose a separate output path for the residual study")
    result = study(args.experiment, args.test_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
