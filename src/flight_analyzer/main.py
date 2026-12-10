import argparse
import logging
from pathlib import Path

import pandas as pd

from flight_analyzer.charts import create_charts, telemetry_figure
from flight_analyzer.flight_path import create_flight_path, flight_path_figure
from flight_analyzer.loader import load_data
from flight_analyzer.validator import validate_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """

    parser = argparse.ArgumentParser(description="Flight telemetry analyzer")

    parser.add_argument(
        "file",
        help="Telemetry JSON filename located in the data folder",
    )

    parser.add_argument("--html-dir", type=Path, help="Write both standalone figures to a folder")
    return parser.parse_args()


def main() -> int:
    """
    Run analysis, returning 1 for input errors and 0 for success.
    """

    args = parse_arguments()

    try:
        logging.info("Loading telemetry data...")

        data = load_data(args.file)

        logging.info(
            "Loaded %s telemetry records",
            len(data),
        )

        df = pd.DataFrame(data)

        logging.info("Validating telemetry format...")
        validate_dataframe(df)

    except (OSError, ValueError) as error:
        logging.error("%s", error)
        return 1

    if args.html_dir is not None:
        args.html_dir.mkdir(parents=True, exist_ok=True)
        flight_path_figure(df).write_html(args.html_dir / "trajectory.html")
        telemetry_figure(df).write_html(args.html_dir / "telemetry.html")
        return 0

    logging.info("Generating 3D flight path...")
    create_flight_path(df)

    logging.info("Generating telemetry charts...")
    create_charts(df)

    logging.info("Analysis complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
