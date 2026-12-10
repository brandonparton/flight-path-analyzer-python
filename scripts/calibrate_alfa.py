"""Cross-fit detector thresholds on ALFA controls from other collection dates."""

import argparse
import json
from pathlib import Path

from flight_analyzer.external_calibration import calibrate_alfa
from flight_analyzer.output import write_text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate_alfa(args.model, args.cache)
    write_text(args.output, json.dumps(result, allow_nan=False, indent=2) + "\n", exclusive=True)
    print(f"Scored {len(result['field_days'])} held-out dates in {args.output}")


if __name__ == "__main__":
    main()
