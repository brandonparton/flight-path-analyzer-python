"""Compare operational and exploratory phase assignments on a local recording."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .evaluation import flight_content_digest
from .features import flight_features, supported
from .models import ModelBundle, Sample, load_model
from .output import write_text
from .phase_transfer_study import (
    MOTION,
    WITHOUT_THROTTLE,
    Candidate,
    all_predictions,
    fit_candidates,
    motion_inputs,
)
from .simulation import generate_flight
from .telemetry import Flight, load_flight

PHASE_CHANNELS = ("altitude", "ground_speed", "airspeed", "vertical_speed", "pitch", "throttle")
CACHE_VERSION = 1


def configure(parser: argparse.ArgumentParser) -> None:
    from .cli import _input

    _input(parser)
    parser.add_argument(
        "output", type=Path, help="New sample-aligned .csv or interactive offline .html"
    )
    parser.add_argument(
        "--model", required=True, type=Path, help="Trusted, locally trained synthetic model.joblib"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Synthetic benchmark.json, defaults to the file next to the model",
    )
    parser.add_argument(
        "--candidate-cache",
        type=Path,
        help="New or trusted local .joblib file for reusable fitted comparison forests",
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fit_training_record(bundle: ModelBundle, reference: dict) -> dict[str, Candidate]:
    # Only regenerate training observations. The recording being analyzed and all validation
    # and test flights are outside this fit.
    train = []
    for row in reference["manifest"]["train"]:
        flight = generate_flight(
            row["seed"],
            profile=row["profile"],
            route=row["route"],
            duration_s=row["duration_s"],
            step_s=reference["config"]["step_s"],
            anomalies=False,
        )
        if (
            flight["flight_id"] != row["flight_id"]
            or flight_content_digest(flight) != row["content_sha256"]
        ):
            raise ValueError(
                "The current generator does not reproduce the reference training manifest"
            )
        train.append(Sample.prepare(flight, bundle.window_s))
    if not train:
        raise ValueError("The synthetic benchmark has no training flights")
    return fit_candidates(train, bundle)


def _load_cache(path: Path, identity: dict) -> dict[str, Candidate]:
    try:
        record = joblib.load(path)
    except (
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        pickle.UnpicklingError,
    ) as exc:
        raise ValueError("Unreadable phase candidate cache. Select a new path to rebuild") from exc
    variants = record.get("variants") if isinstance(record, dict) else None
    specs = {"no_throttle_forest": WITHOUT_THROTTLE, "motion_forest": MOTION}
    if (
        not isinstance(record, dict)
        or record.get("identity") != identity
        or not isinstance(variants, dict)
        or set(variants) != set(specs)
    ):
        raise ValueError("Phase candidate cache does not match the reference or feature version")
    for name, columns in specs.items():
        candidate = variants[name]
        if (
            not isinstance(candidate, Candidate)
            or not isinstance(candidate.fill, pd.Series)
            or tuple(candidate.fill.index) != columns
            or not np.isfinite(candidate.fill).all()
            or tuple(getattr(candidate.estimator, "feature_names_in_", ())) != columns
        ):
            raise ValueError("Invalid feature or fill schema in the fitted phase candidate cache")
    return variants


def _get_candidates(bundle: ModelBundle, reference: dict, path: Path | None, identity: dict):
    if path is not None and path.exists():
        return _load_cache(path, identity), "loaded"
    variants = _fit_training_record(bundle, reference)
    if path is None:
        return variants, "fitted_in_memory"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        joblib.dump({"identity": identity, "variants": variants}, staging, compress=3)
        try:
            os.link(staging, path)
        except FileExistsError:
            return _load_cache(path, identity), "loaded"
    finally:
        staging.unlink(missing_ok=True)
    return variants, "created"


def comparison_rows(
    flight: Flight, bundle: ModelBundle, variants: dict[str, Candidate]
) -> pd.DataFrame:
    # Allow only the six physical input channels and the recording clock. Parsed provider
    # annotations and optional arbitrary input columns never enter the feature matrix or export.
    frame = flight.frame.loc[:, [k for k in ("time", *PHASE_CHANNELS) if k in flight.frame]]
    native = flight_features(frame, bundle.window_s)
    motion = motion_inputs(frame, bundle.window_s)
    predictions = all_predictions(motion, bundle, variants, reference_inputs=native)
    rows = pd.DataFrame(
        {
            "flight_id": flight.flight_id,
            "data_source": flight.source,
            "source_time_s": frame.time,
            "elapsed_s": frame.time - frame.time.iloc[0],
            "sample_gap_s": frame.time.diff(),
            "timestamp_utc": flight.frame["timestamp"] if "timestamp" in flight.frame else pd.NA,
            "reference_inputs_supported": supported(native),
            "motion_inputs_supported": supported(motion),
        }
    )
    provenance = flight.metadata["provenance"]
    for channel in PHASE_CHANNELS:
        valid = motion.observed_vertical_speed if channel == "vertical_speed" else motion[channel]
        rows[channel + "_available"] = valid.notna()
        rows[channel + "_provenance"] = provenance.get(channel, "unavailable")
    rows["vertical_rate_evidence"] = np.select(
        [motion.observed_vertical_speed.notna(), motion.altitude_change.notna()],
        ["source_channel", "calculated_from_altitude"],
        default="unavailable",
    )
    for method, values in predictions.items():
        rows[method] = values
    comparable = rows.reference_inputs_supported & rows.motion_inputs_supported
    for ref in ("reference_rules", "reference_forest"):
        rows["motion_forest_disagrees_with_" + ref] = (
            (rows.motion_forest != rows[ref]).where(comparable, pd.NA).astype("boolean")
        )
    return rows


def run(args: argparse.Namespace) -> dict:
    from .cli import _distinct

    reference_path = args.reference or args.model.with_name("benchmark.json")
    cache = args.candidate_cache
    suffix = args.output.suffix.lower()
    if suffix not in {".csv", ".html"} or (cache and cache.suffix.lower() != ".joblib"):
        raise ValueError(
            "Use .csv or .html for the comparison and .joblib for an optional candidate cache"
        )
    _distinct(args.output, args.input, args.model, reference_path, cache)
    if args.output.exists():
        raise FileExistsError(f"Destination already exists: {args.output}")
    if cache:
        _distinct(cache, args.input, args.model, reference_path)
    file_digest = _sha256(args.input)
    flight = load_flight(
        args.input,
        source=args.source,
        flight_id=args.flight_id,
        sheet=args.sheet,
        expected_sha256=file_digest,
    )
    ref_bytes = reference_path.read_bytes()
    reference = json.loads(ref_bytes)
    model_digest = _sha256(args.model)
    if (
        not isinstance(reference, dict)
        or reference.get("dataset") != "synthetic"
        or reference.get("model_sha256") != model_digest
    ):
        raise ValueError("Supply the matching synthetic benchmark.json for this phase model")
    bundle = load_model(args.model)
    if bundle.training_source != "synthetic":
        raise ValueError(
            "Experimental phase comparison requires a synthetic-trained reference model"
        )
    identity = {
        "feature_version": CACHE_VERSION,
        "sklearn": bundle.sklearn_version,
        "model_sha256": model_digest,
        "benchmark_sha256": hashlib.sha256(ref_bytes).hexdigest(),
    }
    variants, cache_status = _get_candidates(bundle, reference, cache, identity)
    rows = comparison_rows(flight, bundle, variants)
    rows["input_file_sha256"] = file_digest
    rows["raw_source_sha256"] = flight.metadata["raw_sha256"]
    rows["model_sha256"] = model_digest
    rows["benchmark_sha256"] = identity["benchmark_sha256"]
    rows["phase_comparison_version"] = CACHE_VERSION
    if "worksheet" in flight.metadata:
        rows["worksheet"] = flight.metadata["worksheet"]
    for name in ("altitude_reference", "airspeed_reference"):
        rows[name] = flight.metadata.get(name, "unknown")
    if suffix == ".html":
        from .phase_comparison_plot import comparison_html

        contents = comparison_html(flight, rows)
    else:
        contents = rows.to_csv(index=False, lineterminator="\n")
    write_text(args.output, contents, exclusive=True)
    return {
        "output": str(args.output),
        "flight_id": flight.flight_id,
        "source": flight.source,
        "status": "experimental_phase_comparison",
        "samples": len(rows),
        "motion_supported": int(rows.motion_inputs_supported.sum()),
        "comparable_samples": int(rows.motion_forest_disagrees_with_reference_forest.notna().sum()),
        "motion_forest_vs_reference_forest_disagreements": int(
            rows.motion_forest_disagrees_with_reference_forest.sum()
        ),
        "candidate_cache": cache_status,
        "identity": identity,
    }
