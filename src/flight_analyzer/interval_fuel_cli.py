"""Estimate fuel consumption for a requested transport-aircraft interval from PRC research data."""

import argparse
import json
from pathlib import Path

from .interval_fuel import fit_public_interval_fuel


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Directory for four verified training and validation Parquet files",
    )
    parser.add_argument(
        "--aircraft-type", required=True, help="ICAO designator in the training set, e.g. A320"
    )
    parser.add_argument(
        "--elapsed-min",
        type=float,
        required=True,
        help="Known elapsed minutes since takeoff at interval start",
    )
    parser.add_argument(
        "--horizon-min",
        type=float,
        required=True,
        help="Requested interval length in minutes, between 5 and 60",
    )


def run(args: argparse.Namespace) -> dict:
    fitted = fit_public_interval_fuel(args.cache)
    return fitted.estimate(args.aircraft_type, args.elapsed_min, args.horizon_min)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    configure(parser)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
