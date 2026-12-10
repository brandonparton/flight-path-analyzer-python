"""Command-line entry points for offline research workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

from .evaluation import evaluate_saved, run_experiment
from .history import FlightLibrary
from .models import load_model
from .output import write_text
from .reporting import analyze_flight, export_report, figure_html, infer_recording
from .simulation import PROFILES, ROUTES, generate_flight
from .telemetry import load_flight, save_parquet


def _model_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, help="Trusted, locally trained model.joblib")


def _input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="Single-flight JSON, CSV, Parquet or XLSX path")
    parser.add_argument("--sheet", help="Worksheet name for multi-sheet Excel workbooks")
    parser.add_argument("--flight-id", help="Flight identifier for input without an ID")
    parser.add_argument("--source", help="Source declaration for unlabeled input, e.g. simulated")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="flight-intel", description="Offline flight telemetry research"
    )
    commands = root.add_subparsers(dest="command", required=True)
    from .interval_fuel_cli import configure as configure_interval_fuel
    from .phase_compare_cli import configure as configure_phase_compare
    from .review_cli import register_reviews

    register_reviews(commands, _input)
    configure_phase_compare(
        commands.add_parser(
            "compare-phases", help="Compare experimental phase assignments on a local recording"
        )
    )
    configure_interval_fuel(
        commands.add_parser(
            "estimate-fuel", help="Estimate interval fuel mass using historical aircraft records"
        )
    )
    gen = commands.add_parser("generate", help="Generate a labeled synthetic flight")
    gen.add_argument("output", type=Path, help="Destination .json file")
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--profile", choices=list(PROFILES), default="trainer")
    gen.add_argument("--route", choices=list(ROUTES), default="valley")
    gen.add_argument("--duration", type=int, default=1800, metavar="SECONDS")
    gen.add_argument("--step", type=int, default=5, metavar="SECONDS")
    disturbances = gen.add_mutually_exclusive_group()
    disturbances.add_argument("--clean", action="store_true", help="Generate an undisturbed flight")
    disturbances.add_argument("--events", type=int, help="Number of random disturbances, default 3")
    disturbances.add_argument(
        "--injections", type=Path, help="File containing explicit synthetic event specifications"
    )
    gen.add_argument("--climb-factor", type=float, default=1.0)
    gen.add_argument("--descent-factor", type=float, default=1.0)
    gen.add_argument("--cruise-height-ft", type=float)
    gen.add_argument("--wind-kt", type=float)
    gen.add_argument("--fuel-multiplier", type=float, default=1.0)
    _input(commands.add_parser("validate", help="Inspect input quality and normalized metadata"))
    ingest = commands.add_parser("import", help="Archive a normalized flight as Parquet")
    _input(ingest)
    ingest.add_argument("output", type=Path)
    garmin = commands.add_parser(
        "import-garmin", help="Convert a native Garmin recorder CSV with fuel telemetry to Parquet"
    )
    garmin.add_argument("input", type=Path)
    garmin.add_argument("output", type=Path)
    garmin.add_argument("--flight-id", help="Flight identifier, defaults to the filename stem")
    garmin.add_argument("--aircraft-type", help="Declared aircraft type for historical comparison")
    garmin.add_argument("--aircraft-id", help="Declared airframe identifier")
    garmin.add_argument("--route", help="Route identifier shared by comparable flights")
    garmin.add_argument(
        "--gallon-standard",
        choices=["us_liquid", "imperial"],
        help="Recorder volume convention when independently known",
    )
    garmin.add_argument(
        "--source",
        choices=["unknown", "measured", "simulated", "synthetic"],
        default="unknown",
        help="Provenance of the recording",
    )

    for name, help_text in [
        ("train", "Train and benchmark on synthetic or manifest-listed labeled flights"),
        ("evaluate", "Reproduce the held-out metrics for a saved run"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("directory", type=Path, help="Local experiment directory")
        inputs = sub.add_mutually_exclusive_group()
        inputs.add_argument(
            "--manifest", type=Path, help="Curated labeled flights with fixed splits"
        )
        if name == "train":
            inputs.add_argument("--config", type=Path, help="Synthetic experiment configuration")
    perf = commands.add_parser("performance", help="Render charts from an executed benchmark")
    perf.add_argument("benchmark", type=Path)
    perf.add_argument("output", type=Path)
    perf.add_argument(
        "--open", action="store_true", help="Open the saved HTML in the local browser"
    )
    for name, help_text in [
        ("analyze", "Print the flight summary as JSON"),
        ("detect", "Print grouped anomaly events"),
        ("report", "Export an HTML, PDF, CSV or JSON report"),
        ("archive", "Add a flight to a searchable local collection"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        _input(sub)
        _model_option(sub)
        sub.add_argument(
            "--rolling-calibration",
            type=Path,
            help="Use fixed phase-aware rolling thresholds calibrated for this phase model or rules",
        )
        if name == "report":
            sub.add_argument("output", type=Path)
            sub.add_argument(
                "--open", action="store_true", help="Open the saved HTML in the local browser"
            )
        if name == "archive":
            sub.add_argument("directory", type=Path)
    for name in ["search", "compare"]:
        sub = commands.add_parser(
            name,
            help="Filter a local collection" if name == "search" else "Compare historical flights",
        )
        sub.add_argument("directory", type=Path)
        sub.add_argument("--aircraft-type")
        sub.add_argument("--route")
        sub.add_argument("--source")
        sub.add_argument("--min-duration", type=float)
        sub.add_argument("--max-duration", type=float)
        sub.add_argument("--phase", help="Require observed time assigned to the specified phase")
        if name == "compare":
            sub.add_argument(
                "--flight-id",
                action="append",
                help="Select an ID, repeat to compare multiple flights",
            )
            sub.add_argument(
                "--baseline",
                metavar="FLIGHT_ID",
                help="Compare a selected flight to matched peers, excluding itself",
            )
            sub.add_argument("--output", type=Path, help="Standalone HTML or PDF dashboard")
            sub.add_argument(
                "--open", action="store_true", help="Open the saved HTML in the local browser"
            )
    perf_input = commands.add_parser(
        "benchmark", help="Measure import and inference on a local recording"
    )
    _input(perf_input)
    _model_option(perf_input)
    perf_input.add_argument("--repeat", type=int, default=3)
    perf_input.add_argument("--output", type=Path, help="Optional JSON timing record")
    desktop = commands.add_parser("desktop", help="Launch the native offline collection browser")
    desktop.add_argument("directory", type=Path, help="Local flight library directory")
    _model_option(desktop)
    return root


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, allow_nan=False)


def _distinct(output: Path, *inputs: Path | None) -> None:
    for path in inputs:
        if path is not None and (
            path.resolve() == output.resolve()
            or (output.exists() and path.exists() and output.samefile(path))
        ):
            raise ValueError("Output must be separate from input data and model files")


def _dashboard(output: Path, title: str, figures: list, detail: str) -> None:
    markup = figure_html(title, figures, detail)
    if output.suffix.lower() == ".pdf":
        from .pdf_export import export_pdf

        export_pdf(markup, output)
    else:
        write_text(output, markup)


def _collection(args: argparse.Namespace) -> object:
    if not (args.directory / "flights.sqlite3").is_file():
        raise ValueError("Collection does not exist; add a flight with archive first")
    library = FlightLibrary(args.directory)
    rows = library.search(
        aircraft_type=args.aircraft_type,
        route=args.route,
        source=args.source,
        phase=args.phase,
        min_duration_s=args.min_duration,
        max_duration_s=args.max_duration,
    )
    if args.command == "search":
        return rows
    if args.flight_id:
        selected = library.compare(args.flight_id)
        visible = {row["flight_id"] for row in rows}
        rows = [row for row in selected if row["flight_id"] in visible]
    from .fleet_plots import baseline_figure, collection_figure, phase_comparison_figure

    fleet = library.fleet(rows)
    similarity = library.similarity(rows)
    phase_comparison = library.phase_comparison(rows, args.phase) if args.phase else None
    baseline = library.baseline(args.baseline, rows) if args.baseline else None
    if args.output:
        if args.output.suffix.lower() not in {".html", ".pdf"}:
            raise ValueError("Comparison dashboard requires an .html or .pdf output path")
        _dashboard(
            args.output,
            "Historical flight comparison",
            [
                library.figure(rows),
                library.comparison_figure(rows),
                collection_figure(fleet, similarity),
            ]
            + ([baseline_figure(baseline)] if baseline is not None else [])
            + ([phase_comparison_figure(phase_comparison)] if phase_comparison is not None else []),
            f"{len(rows)} selected flights. Pooled profiles and clusters use comparable cohorts.",
        )
    return {
        "flights": rows,
        "similarity": similarity,
        "fleet": fleet,
        **({"phase_comparison": phase_comparison} if phase_comparison is not None else {}),
        **({"baseline": baseline} if baseline is not None else {}),
    }


def run(args: argparse.Namespace) -> object:
    command = args.command
    if command == "compare-phases":
        from .phase_compare_cli import run as compare_phases

        return compare_phases(args)
    if command == "estimate-fuel":
        from .interval_fuel_cli import run as estimate_interval_fuel

        return estimate_interval_fuel(args)
    if command == "import-garmin":
        from .measured_fuel import read_garmin_log

        batch = read_garmin_log(
            args.input,
            flight_id=args.flight_id or args.input.stem,
            source=args.source,
            metadata={
                k: getattr(args, k)
                for k in ("aircraft_type", "aircraft_id", "route", "gallon_standard")
                if getattr(args, k)
            },
        )
        save_parquet(batch, args.output)
        return {
            "flight_id": batch.flight_id,
            "source": batch.source,
            "rows": len(batch.frame),
            "output": str(args.output),
        }
    if command == "review":
        from .review_cli import run_review

        return run_review(args)
    if command == "benchmark":
        from .benchmark import benchmark as measure_flight

        if args.output:
            _distinct(args.output, args.input, args.model)
            if args.output.suffix.lower() != ".json":
                raise ValueError("Benchmark output requires a .json filename")
        result = measure_flight(
            args.input,
            model_path=args.model,
            repeat=args.repeat,
            flight_id=args.flight_id,
            source=args.source,
            sheet=args.sheet,
        )
        if args.output:
            write_text(args.output, _json(result))
        return result
    if command == "desktop":
        from .desktop import launch

        launch(args.directory, args.model)
        return {"directory": str(args.directory)}
    if command == "generate":
        if args.output.suffix.lower() != ".json":
            raise ValueError("Synthetic flight output requires a .json filename")
        if args.output.exists():
            raise FileExistsError(f"Destination already exists: {args.output}")
        flight = generate_flight(
            args.seed,
            profile=args.profile,
            route=args.route,
            duration_s=args.duration,
            step_s=args.step,
            anomalies=not args.clean,
            event_count=args.events if args.events is not None else 3,
            climb_factor=args.climb_factor,
            descent_factor=args.descent_factor,
            injections=json.loads(args.injections.read_text(encoding="utf-8"))
            if args.injections
            else None,
            cruise_height_ft=args.cruise_height_ft,
            wind_kt=args.wind_kt,
            fuel_multiplier=args.fuel_multiplier,
        )
        write_text(args.output, _json(flight), exclusive=True)
        return {
            "flight_id": flight["flight_id"],
            "rows": len(flight["records"]),
            "output": str(args.output),
        }
    if command in ("train", "evaluate") and args.manifest:
        from .curated_experiment import run_curated

        return run_curated(args.manifest, args.directory, reevaluate=command == "evaluate")
    if command == "train":
        result = run_experiment(args.directory, args.config)
        return {
            "splits": result["splits"],
            "detector": result["selected_detector"],
            "directory": str(args.directory),
        }
    if command == "evaluate":
        return evaluate_saved(args.directory)
    if command == "performance":
        from .performance import benchmark_figures

        if args.output.suffix.lower() not in {".html", ".pdf"}:
            raise ValueError("Model dashboard requires an .html or .pdf output path")
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        _dashboard(
            args.output,
            "Model evaluation",
            benchmark_figures(benchmark),
            f"Held-out {benchmark['dataset']} flights. Run settings and split membership are in the benchmark JSON.",
        )
        return {"output": str(args.output)}
    if command in ("search", "compare"):
        return _collection(args)

    batch = load_flight(args.input, flight_id=args.flight_id, source=args.source, sheet=args.sheet)
    if command == "validate":
        return {
            "flight_id": batch.flight_id,
            "source": batch.source,
            "metadata": batch.metadata,
            "quality": batch.quality,
        }
    if command == "import":
        if args.output.suffix.lower() != ".parquet":
            raise ValueError("Normalized archive requires a .parquet filename")
        save_parquet(batch, args.output)
        return {"flight_id": batch.flight_id, "output": str(args.output)}
    model = load_model(args.model) if args.model else None
    digest = None
    if args.model:
        with args.model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rolling = None
    if args.rolling_calibration:
        from .rolling_detector import load_calibration

        rolling = load_calibration(args.rolling_calibration, phase_model_sha256=digest)
    if command == "detect" and model is None and rolling is None:
        raise ValueError("detect requires --model or a rules-based --rolling-calibration")
    if command == "archive":
        library = FlightLibrary(args.directory)
        if model is None and rolling is None:
            return library.add(batch)
        info, aligned, events = infer_recording(batch, model, digest, rolling)
        return library.add(
            batch,
            phases=aligned.phase,
            events=events if aligned.anomaly_score.notna().any() else None,
            scored=aligned.anomaly_score.notna(),
            analysis_model=info,
        )
    report, aligned = analyze_flight(batch, model, artifact_sha256=digest, rolling=rolling)
    if command == "analyze":
        return report
    if command == "detect":
        return {k: report[k] for k in ("flight_id", "source", "model", "scored_rows", "events")}
    _distinct(args.output, args.input, args.model, args.rolling_calibration)
    export_report(batch, report, aligned, args.output)
    return {"flight_id": batch.flight_id, "output": str(args.output)}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        launch = getattr(args, "open", False)
        if launch and (args.output is None or args.output.suffix.lower() != ".html"):
            raise ValueError("--open requires an HTML output path")
        print(_json(run(args)))
        if launch and not webbrowser.open(args.output.resolve().as_uri()):
            print(f"Open the saved report at {args.output.resolve()}", file=sys.stderr)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        print(f"flight-intel: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
