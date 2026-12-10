"""Standalone, offline interval editor for independent telemetry review."""

import json
from pathlib import Path

from plotly.offline import get_plotlyjs

from .annotations import compare_reviews, review_recording_identity, validate_review
from .output import write_text
from .reporting import _asset, _script_json
from .simulation import PHASES
from .telemetry import UNITS, Flight


def review_html(
    flight: Flight,
    review: dict,
    *,
    reference_reviews: tuple[dict, dict] | None = None,
) -> str:
    """Embed only canonical measurements and the current reviewer's draft."""
    validate_review(flight, review)
    if review["adjudication"] is not None:
        raise ValueError("Adjudicated reviews are sealed. Open an independent draft to edit.")
    # Old sidecars can contain a provider's verbatim source declaration.
    # Keep the original artifact intact when reopening it in the offline editor.
    visible_review = {**review, "recording": review_recording_identity(review["recording"])}
    channels = [
        k for k in UNITS if k != "time" and k in flight.frame and flight.frame[k].notna().any()
    ]
    values = {
        k: json.loads(flight.frame[k].to_json(orient="values", double_precision=15))
        for k in channels
    }
    # Preserve float64 time round-trips for the reviewer's selected sample boundaries.
    payload = {
        "flight_id": flight.flight_id,
        "source": visible_review["recording"]["source"],
        "time": flight.frame.time.astype(float).tolist(),
        "channels": values,
        "evidence_channels": [k for k in UNITS if k in flight.frame],
        "units": {k: UNITS[k] for k in channels},
        "phases": PHASES,
        "median_interval_s": flight.quality.get("median_interval_s"),
        "review": visible_review,
    }
    if reference_reviews is not None:
        left, right = reference_reviews
        agreement = compare_reviews(flight, left, right)
        if review["parent_flight_id"] != left["parent_flight_id"]:
            raise ValueError("The decision and source reviews must name the same parent flight")
        payload["references"] = [
            {k: item[k] for k in ("reviewer", "phases", "events", "event_coverage")}
            for item in reference_reviews
        ]
        payload["agreement"] = agreement
    return (
        _asset("review.html")
        .replace("<!--STYLE-->", _asset("report.css") + _asset("review.css"))
        .replace("<!--PLOTLY-->", get_plotlyjs())
        .replace("<!--SCRIPT-->", _asset("review.js"))
        .replace("<!--PAYLOAD-->", _script_json(payload))
    )


def write_editor(
    flight: Flight,
    review: dict,
    path: Path,
    *,
    reference_reviews: tuple[dict, dict] | None = None,
) -> None:
    if path.suffix.lower() != ".html":
        raise ValueError("The offline review editor requires an .html destination")
    write_text(
        path,
        review_html(flight, review, reference_reviews=reference_reviews),
        exclusive=True,
    )
