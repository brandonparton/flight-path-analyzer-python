"""Measure complete single-flight imports and Parquet export on a deterministic fixture."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow

from flight_analyzer.telemetry import Flight, load_flight, save_parquet


def timed_reads(path: Path, repeats: int) -> tuple[Flight, list[float]]:
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        flight = load_flight(path, source="synthetic")
        durations.append(perf_counter() - start)
    return flight, durations


def benchmark(rows: int, repeats: int) -> dict:
    if rows < 1 or repeats < 1:
        raise ValueError("rows and repeats must both be positive")
    with TemporaryDirectory() as directory:
        csv = Path(directory) / "throughput.csv"
        parquet = csv.with_suffix(".parquet")
        fixture = pd.DataFrame(
            {
                "time": np.arange(rows),
                "ground_speed": np.linspace(100.0, 140.0, rows),
                "fuel": np.linspace(90.0, 70.0, rows),
            }
        )
        fixture.to_csv(csv, index=False, lineterminator="\n")
        flight, csv_times = timed_reads(csv, repeats)
        start = perf_counter()
        save_parquet(flight, parquet)
        write_s = perf_counter() - start
        restored, parquet_times = timed_reads(parquet, repeats)
        pd.testing.assert_frame_equal(flight.frame, restored.frame)
        return {
            "fixture": "Synthetic numeric throughput fixture with linear speed and fuel channels",
            "rows": rows,
            "repeats": repeats,
            "scope": "Wall time for local reads including SHA-256, validation, units and quality. OS cache was allowed.",
            "environment": {
                "system": platform.system(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "pyarrow": pyarrow.__version__,
            },
            "raw_sha256": flight.metadata["raw_sha256"],
            "csv_bytes": csv.stat().st_size,
            "parquet_bytes": parquet.stat().st_size,
            "dataframe_bytes": int(restored.frame.memory_usage(deep=True).sum()),
            "csv_reads_s": csv_times,
            "parquet_reads_s": parquet_times,
            "median_csv_read_s": median(csv_times),
            "median_parquet_read_s": median(parquet_times),
            "parquet_write_s": write_s,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, help="write JSON to this file (default: stdout)")
    args = parser.parse_args()
    try:
        report = json.dumps(benchmark(args.rows, args.repeats), indent=2, allow_nan=False) + "\n"
    except ValueError as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
