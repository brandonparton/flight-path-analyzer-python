"""Evaluate a frozen synthetic-trained model on published, independently labeled flights."""

import argparse
import json
from pathlib import Path

from flight_analyzer.external_validation import benchmark_external
from flight_analyzer.output import write_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted locally trained joblib")
    parser.add_argument("--cache", type=Path, required=True, help="Local download directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination benchmark JSON")
    args = parser.parse_args()
    result = benchmark_external(args.model, args.cache)
    write_text(args.output, json.dumps(result, allow_nan=False, indent=2) + "\n", exclusive=True)
    print(
        f"Scored {result['ngafid']['rows']} phase-labeled rows and {result['alfa']['sequences']} ALFA sequences in {args.output}"
    )


if __name__ == "__main__":
    main()
