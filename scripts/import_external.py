"""Convert an independently published recording for use in the local flight analyzer."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from flight_analyzer.external_sources import ALFA, alfa_sequences, export_public_flight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="Local checksum-verified download directory"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list-alfa", help="List public ALFA sequence identifiers")
    ngafid = commands.add_parser("ngafid", help="Import Cessna flight 53438")
    ngafid.add_argument("output", type=Path)
    alfa = commands.add_parser("alfa", help="Import one ALFA sequence")
    alfa.add_argument("sequence")
    alfa.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "list-alfa":
        with ZipFile(ALFA.fetch(args.cache)) as archive:
            print("\n".join(alfa_sequences(archive)))
        return
    try:
        flight = export_public_flight(
            args.cache, args.output, alfa_sequence=getattr(args, "sequence", None)
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{flight.flight_id}: {len(flight.frame)} observations written to {args.output}")


if __name__ == "__main__":
    main()
