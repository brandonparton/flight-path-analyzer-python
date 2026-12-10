"""Repeat the installed ingestion and model pipeline on a user-selected recording."""

from pathlib import Path
from platform import python_version, system
from statistics import median
from time import perf_counter

from .models import analyze, load_model
from .telemetry import load_flight


def benchmark(
    path: Path,
    *,
    model_path: Path | None,
    repeat: int,
    flight_id: str | None,
    source: str | None,
    sheet: str | None,
) -> dict:
    if not 1 <= repeat <= 100:
        raise ValueError("Choose between 1 and 100 benchmark repetitions")
    model = load_model(model_path) if model_path else None
    observations = []
    for _ in range(repeat):
        start = perf_counter()
        flight = load_flight(path, flight_id=flight_id, source=source, sheet=sheet)
        loaded = perf_counter()
        rows, events = analyze(
            flight.frame,
            flight.flight_id,
            model,
            aircraft_type=flight.metadata.get("aircraft_type"),
        )
        finished = perf_counter()
        observations.append({"ingest_s": loaded - start, "inference_s": finished - loaded})
    return {
        "flight_id": flight.flight_id,
        "source": flight.source,
        "raw_sha256": flight.metadata["raw_sha256"],
        "rows": len(rows),
        "source_bytes": path.stat().st_size,
        "normalized_dataframe_bytes": int(flight.frame.memory_usage(index=True, deep=True).sum()),
        "scored_rows": int(rows.anomaly_score.notna().sum()),
        "events": len(events) if rows.anomaly_score.notna().any() else None,
        "model_version": model.version if model else None,
        "python": python_version(),
        "platform": system(),
        "method": "Single process, repeated reads with OS caching permitted. Model loading excluded. Dataframe memory is retained storage.",
        "repetitions": observations,
        "median_s": {name: median(o[name] for o in observations) for name in observations[0]},
    }
