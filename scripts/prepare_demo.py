"""Reproduce the standalone flight, collection and evaluation reports for the README gallery."""

import argparse
import hashlib
import json
from pathlib import Path

from flight_analyzer.evaluation import run_experiment
from flight_analyzer.history import FlightLibrary
from flight_analyzer.models import load_model
from flight_analyzer.performance import benchmark_figures
from flight_analyzer.reporting import analyze_flight, export_report, figure_html
from flight_analyzer.simulation import generate_flight
from flight_analyzer.telemetry import load_flight


def prepare(directory: Path, experiment: Path | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if experiment is None:
        experiment = directory / "experiment"
        if not (experiment / "benchmark.json").exists():
            run_experiment(experiment)
    benchmark = json.loads((experiment / "benchmark.json").read_text(encoding="utf-8"))
    artifact = experiment / "model.joblib"
    with artifact.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != benchmark["model_sha256"]:
            raise ValueError("Demo model checksum differs from the experiment record")
    model = load_model(artifact)
    library = FlightLibrary(directory / "library")
    for i, seed in enumerate([108, 301, 302, 303, 304, 305, 306, 307]):
        scenario = generate_flight(
            seed, duration_s=1800 if i == 0 else 900 + 180 * i, event_count=8 if i == 0 else 3
        )
        path = directory / ("example.json" if i == 0 else f"flight-{seed}.json")
        material = json.dumps(scenario, ensure_ascii=True, allow_nan=False)
        if path.exists() and path.read_text(encoding="utf-8") != material:
            raise FileExistsError(f"Different input exists at {path}")
        path.write_text(material, encoding="utf-8")
        flight = load_flight(path)
        report, rows = analyze_flight(flight, model, artifact_sha256=benchmark["model_sha256"])
        scored = rows.anomaly_score.notna()
        library.add(
            flight,
            phases=rows.phase,
            events=report["events"] if scored.any() else None,
            scored=scored,
            analysis_model=report["model"],
        )
        if i == 0:
            for suffix in ("html", "csv", "json"):
                export_report(flight, report, rows, directory / f"flight-report.{suffix}")
    selection = library.search(source="synthetic", aircraft_type="trainer", route="valley")
    (directory / "collection.html").write_text(
        figure_html(
            "Historical flight comparison",
            [
                library.figure(selection),
                library.comparison_figure(selection),
                library.fleet_figure(selection),
                library.baseline_figure(selection[0]["flight_id"], selection),
            ],
            f"{len(selection)} synthetic trainer flights on the valley route.",
        ),
        encoding="utf-8",
    )
    (directory / "evaluation.html").write_text(
        figure_html(
            "Model evaluation",
            benchmark_figures(benchmark),
            f"{benchmark['splits']['test']['flights']} held-out {benchmark['dataset']} flights. Each chart uses the recorded experiment results.",
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--experiment", type=Path, help="Existing local trusted experiment directory"
    )
    args = parser.parse_args()
    prepare(args.directory, args.experiment)
