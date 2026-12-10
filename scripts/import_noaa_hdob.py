"""Normalize a local HDOB flight segment or fetch the pinned public Beryl sample."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from flight_analyzer.hdob import load_hdob
from flight_analyzer.telemetry import save_parquet

SAMPLE_URL = "https://www.nhc.noaa.gov/archive/recon/2024/AHONT1/AHONT1-KWBC.202407041139.txt"
SAMPLE_SHA256 = "972933cc045ba28ed5ee29482f7b8b337f1111e339f91b85cb27d8c68a264f58"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Existing single-bulletin ASCII file")
    source.add_argument("--download-to", type=Path, help="New local file for the pinned sample")
    parser.add_argument("--output", type=Path, required=True, help="New normalized Parquet file")
    args = parser.parse_args()
    try:
        path = args.input
        if args.download_to is not None:
            path = args.download_to
            with urlopen(SAMPLE_URL, timeout=30) as stream:
                data = stream.read(8192)
            if hashlib.sha256(data).hexdigest() != SAMPLE_SHA256:
                raise ValueError("Provider bytes differ from the recorded Beryl sample")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        flight = load_hdob(path)
        if flight.metadata["raw_sha256"] == SAMPLE_SHA256:
            flight.metadata["source_url"] = SAMPLE_URL
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_parquet(flight, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(
        json.dumps(
            {
                "flight_id": flight.flight_id,
                "source": flight.source,
                "raw_sha256": flight.metadata["raw_sha256"],
                "quality": flight.quality,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
