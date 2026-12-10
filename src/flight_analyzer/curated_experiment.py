"""Train or re-evaluate using a local manifest of independently labeled flights."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .evaluation import DEFAULT_CONFIG, EXPERIMENT_VERSION, evaluate, run_prepared_experiment
from .features import CHANNELS, flight_features
from .models import PHASES, Sample, load_model
from .telemetry import Flight, load_flight

TRAIN_SETTINGS = ("seed", "trees", "window_s", "horizon_s", "normal_quantile")
SPLITS = ("train", "validation", "test")


def _identity(entry, flight: Flight, *keys: str) -> str | None:
    supplied = []
    for name in keys:
        for source in (entry, flight.metadata, flight.metadata.get("envelope_fields", {})):
            if not isinstance(source, dict):
                raise ValueError("Envelope metadata must be an object to resolve flight identity")
            if name in source:
                supplied.append(source[name])
        if name in flight.frame:
            supplied.extend(flight.frame[name].dropna())
    if any(not isinstance(value, str) or not value.strip() for value in supplied):
        raise ValueError(f"{keys[0]} must be a nonempty string")
    values = {value.strip() for value in supplied}
    if len(values) > 1:
        raise ValueError(f"Conflicting {keys[0]} values for {flight.flight_id}")
    return next(iter(values), None)


def _check_aircraft_intervals(intervals: dict) -> None:
    # Running maximum by partition catches nested intervals as well as adjacent overlaps.
    for aircraft, spans in intervals.items():
        latest: dict[str, pd.Timestamp] = {}
        for start, end, split in sorted(spans):
            if any(other != split and previous >= start for other, previous in latest.items()):
                raise ValueError(
                    f"Overlapping UTC flight intervals for aircraft {aircraft} across splits"
                )
            latest[split] = max(end, latest.get(split, end))


def _labels(events, time: pd.Series) -> list[dict]:
    if not isinstance(events, list):
        raise ValueError(
            "Each manifest flight requires an explicit events array, including [] for a reviewed normal flight"
        )
    checked = []
    for event in events:
        if (
            not isinstance(event, dict)
            or not isinstance(event.get("category"), str)
            or not event["category"].strip()
        ):
            raise ValueError("Each annotated event requires a nonempty category")
        bounds = [event.get(k) for k in ("start_s", "end_s")]
        if any(
            isinstance(x, bool) or not isinstance(x, (float, int)) or not np.isfinite(x)
            for x in bounds
        ):
            raise ValueError("Event start_s and end_s must be finite seconds")
        start, end = float(event["start_s"]), float(event["end_s"])
        if not time.iloc[0] <= start <= end <= time.iloc[-1] or not time.between(start, end).any():
            raise ValueError("Event bounds must fall inside the flight and cover an observation")
        checked.append(
            {"category": event["category"], "start_s": float(start), "end_s": float(end)}
        )
    return sorted(checked, key=lambda row: (row["start_s"], row["end_s"], row["category"]))


def _fingerprint(flight: Flight) -> str:
    # Strip filenames, IDs, phase labels and a constant time offset so relabeling
    # or exporting a recording to another container cannot create a holdout.
    values = flight.frame.reindex(columns=list(CHANNELS)).astype(float)
    values["time"] = flight.frame.time - flight.frame.time.iloc[0]
    hashes = pd.util.hash_pandas_object(values, index=False)
    return hashlib.sha256(hashes.to_numpy(dtype="<u8").tobytes()).hexdigest()


def _settings(spec):
    options = spec.get("config", {})
    if not isinstance(options, dict) or set(options) - set(TRAIN_SETTINGS):
        raise ValueError(f"Supported training settings are {', '.join(TRAIN_SETTINGS)}")
    config = {k: options.get(k, DEFAULT_CONFIG[k]) for k in TRAIN_SETTINGS}
    for k in ("seed", "trees"):
        if type(config[k]) is not int or config[k] < (1 if k == "trees" else 0):
            raise ValueError(f"Invalid integer setting {k}")
    for k in ("window_s", "horizon_s", "normal_quantile"):
        if type(config[k]) not in (float, int) or not np.isfinite(config[k]) or config[k] <= 0:
            raise ValueError(f"Invalid positive setting {k}")
    if config["normal_quantile"] >= 1:
        raise ValueError("normal_quantile must fall strictly between zero and one")
    return config


def prepare_manifest(manifest_path: Path):
    manifest_path = Path(manifest_path)
    spec = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(spec, dict) or spec.get("dataset") not in (
        "measured",
        "synthetic",
        "simulated",
    ):
        raise ValueError("Manifest must declare dataset as measured, simulated or synthetic")
    if not isinstance(spec.get("splits"), dict) or set(spec["splits"]) != set(SPLITS):
        raise ValueError("Manifest requires train, validation and test splits")
    dataset = spec["dataset"]
    config = _settings(spec)
    identifiers: set[str] = set()
    paths: set[Path] = set()
    raw_hashes: set[str] = set()
    normalized_hashes: set[str] = set()
    parent_splits: dict[str, str] = {}
    intervals: dict[str, list] = defaultdict(list)
    splits: dict[str, list[Sample]] = {}
    record: dict[str, list[dict]] = {}
    for split in SPLITS:
        entries = spec["splits"][split]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Split {split} needs an array of flights")
        samples, records = [], []
        for entry in entries:
            if not isinstance(entry, dict) or any(
                not isinstance(entry.get(k), str) or not entry[k].strip()
                for k in ("flight_id", "path")
            ):
                raise ValueError("Every flight needs an explicit flight_id and local path")
            identifier = entry["flight_id"]
            path = (manifest_path.parent / entry["path"]).resolve()
            if identifier in identifiers or path in paths:
                raise ValueError(
                    "Duplicate flight identifier or input path across manifest entries"
                )
            flight = load_flight(path, flight_id=identifier)
            parent = _identity(entry, flight, "parent_flight_id", "sortie_id")
            if parent is None:
                raise ValueError(
                    f"{identifier} needs parent_flight_id or sortie_id for whole-flight splitting"
                )
            if parent_splits.setdefault(parent, split) != split:
                raise ValueError(f"Parent flight {parent} appears in multiple splits")
            aircraft = _identity(entry, flight, "aircraft_id")
            if aircraft is not None and "timestamp" in flight.frame:
                utc = flight.frame.timestamp
                intervals[aircraft.casefold()].append((utc.iloc[0], utc.iloc[-1], split))
            if flight.source in ("synthetic", "measured", "simulated") and flight.source != dataset:
                raise ValueError("Flight source conflicts with the declared dataset provenance")
            provenance = set(flight.metadata["provenance"].values())
            if (dataset == "measured" and "synthetic" in provenance) or (
                dataset != "measured" and "measured" in provenance
            ):
                raise ValueError("Conflicting synthetic and measured provenance in experiment")
            frame = flight.frame
            if "flight_phase" not in frame or not frame.flight_phase.isin(PHASES).all():
                raise ValueError(f"{identifier} requires a reference flight_phase on every row")
            if len(frame) < 2:
                raise ValueError("Experiment flights need at least two observations")
            events = _labels(entry.get("events"), frame.time)
            if flight.events and events != _labels(flight.events, frame.time):
                raise ValueError(f"{identifier} manifest labels conflict with embedded events")
            if split == "train" and events:
                raise ValueError("Training flights must be labeled normal")
            raw = flight.metadata["raw_sha256"]
            if not isinstance(raw, str) or len(raw) != 64:
                raise ValueError("Invalid source digest in normalized flight")
            fingerprint = _fingerprint(flight)
            if raw in raw_hashes or fingerprint in normalized_hashes:
                raise ValueError(
                    "Duplicate source digest or normalized telemetry across manifest entries"
                )
            identifiers.add(identifier)
            paths.add(path)
            raw_hashes.add(raw)
            normalized_hashes.add(fingerprint)
            samples.append(
                Sample(
                    identifier,
                    frame,
                    flight_features(frame, config["window_s"]),
                    events,
                    flight.metadata,
                )
            )
            records.append(
                {
                    "flight_id": identifier,
                    "parent_flight_id": parent,
                    "aircraft_id": aircraft,
                    "source": flight.source,
                    "rows": len(frame),
                    "raw_sha256": raw,
                    "telemetry_sha256": fingerprint,
                    "events": events,
                    "phase_sha256": hashlib.sha256(
                        json.dumps(frame.flight_phase.tolist()).encode()
                    ).hexdigest(),
                }
            )
        labels = np.concatenate([s.labels for s in samples])
        if split in ("validation", "test") and (not labels.any() or labels.all()):
            raise ValueError(f"{split} requires both normal and labeled anomalous observations")
        splits[split], record[split] = samples, records
    _check_aircraft_intervals(intervals)
    if len({phase for s in splits["train"] for phase in s.frame.flight_phase.unique()}) < 2:
        raise ValueError("Supervised model comparison requires at least two training phases")
    return dataset, config, splits, record


def run_curated(manifest_path: Path, output: Path, *, reevaluate: bool = False):
    output = Path(output)
    start = perf_counter()
    dataset, config, splits, manifest = prepare_manifest(manifest_path)
    model_path = output / "model.joblib"
    result_path = output / "benchmark.json"
    if reevaluate:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("experiment_version") != EXPERIMENT_VERSION:
            raise ValueError(
                "Experiment version lacks compatible parent-flight records; retrain with sortie identifiers"
            )
        if (
            result.get("experiment_kind") != "curated"
            or result.get("manifest") != manifest
            or result.get("config") != config
            or result.get("dataset") != dataset
        ):
            raise ValueError(
                "Inputs, labels, split, provenance or settings differ from the saved curated run"
            )
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != result["model_sha256"]:
            raise ValueError("Model checksum differs from the curated experiment")
        return evaluate(load_model(model_path), splits["train"], splits["test"])
    if model_path.exists() or result_path.exists():
        raise FileExistsError("Choose a new directory for the curated training run")
    return run_prepared_experiment(
        output, config, splits, manifest, perf_counter() - start, dataset=dataset, kind="curated"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Verify inputs and score the existing trusted local model",
    )
    args = parser.parse_args()
    try:
        metrics = run_curated(args.manifest, args.output, reevaluate=args.evaluate)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Experiment error: {exc}\n")
    if args.evaluate:
        print(json.dumps(metrics, allow_nan=False))
    else:
        print(f"Wrote {args.output / 'benchmark.json'} and {args.output / 'model.joblib'}")


if __name__ == "__main__":
    main()
