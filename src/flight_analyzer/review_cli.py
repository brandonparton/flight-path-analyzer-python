"""Command-line workflow for blind review, independent comparison and adjudication."""

import argparse
import json
from pathlib import Path

from .annotations import (
    adjudicate_review,
    compare_reviews,
    export_review,
    load_review,
    new_review,
    save_review,
)
from .output import write_text
from .review_interface import write_editor
from .telemetry import load_flight


def register_reviews(commands, add_input) -> None:
    group = commands.add_parser(
        "review", help="Annotate a flight, compare independent reviews and export reference labels"
    )
    modes = group.add_subparsers(dest="action", required=True)
    reserve = modes.add_parser("reserve", help="Lock parent-mission splits before reference review")
    reserve.add_argument("candidates", type=Path)
    reserve.add_argument("output", type=Path)
    reserve.add_argument("--seed", type=int, required=True)
    reserve.add_argument("--validation-parents", type=int, required=True)
    reserve.add_argument("--test-parents", type=int, required=True)
    manifest = modes.add_parser(
        "manifest",
        help="Build a curated training manifest from the reserved missions and adjudicated archives",
    )
    manifest.add_argument("reservation", type=Path)
    manifest.add_argument("output", type=Path)
    manifest.add_argument("exports", type=Path, nargs="+")
    for action, help_text in (
        ("start", "Create a standalone blind annotation editor"),
        ("resume", "Reopen a saved independent review"),
        ("check", "Validate one review against the source recording"),
        ("compare", "Measure agreement and list disagreements between independent reviews"),
        ("reconcile", "Open two independent reviews side by side to prepare a decision"),
        ("adjudicate", "Seal a human decision with its two source reviews"),
        ("export", "Export a complete adjudicated recording to a new Parquet file"),
    ):
        sub = modes.add_parser(action, help=help_text)
        add_input(sub)
        if action in ("resume", "check", "export"):
            sub.add_argument("review", type=Path, help="Downloaded or sealed review JSON")
        if action == "adjudicate":
            sub.add_argument("decision", type=Path, help="Independently saved adjudicator decision")
        if action in ("compare", "adjudicate", "reconcile"):
            sub.add_argument("left", type=Path)
            sub.add_argument("right", type=Path)
        if action in ("start", "resume", "reconcile", "adjudicate", "export"):
            sub.add_argument("output", type=Path)
        if action in ("start", "reconcile"):
            sub.add_argument(
                "--reviewer", required=True, help="Reviewer identifier or study pseudonym"
            )
        if action == "start":
            sub.add_argument(
                "--parent",
                required=True,
                help="Original sortie identifier (use the same value across its clips)",
            )
        if action == "compare":
            sub.add_argument("--output", type=Path, help="Optional new .json agreement record")
        if action == "reconcile":
            sub.add_argument("--draft", type=Path, help="Resume an existing adjudicator draft")
        if action in ("start", "resume", "reconcile"):
            sub.add_argument(
                "--open", action="store_true", help="Open the generated local HTML editor"
            )


def run_review(args: argparse.Namespace) -> dict:
    if args.action in ("reserve", "manifest"):
        from .review_cohort import materialize_manifest, reserve_cohort

        if args.action == "reserve":
            return reserve_cohort(
                args.candidates,
                args.output,
                seed=args.seed,
                validation_parents=args.validation_parents,
                test_parents=args.test_parents,
            )
        return materialize_manifest(args.reservation, args.exports, args.output)
    flight = load_flight(args.input, flight_id=args.flight_id, source=args.source, sheet=args.sheet)
    mode = args.action
    if mode in ("start", "resume", "check", "export"):
        draft = (
            new_review(flight, args.parent, args.reviewer)
            if mode == "start"
            else load_review(flight, args.review)
        )
        if mode == "check":
            return {
                "flight_id": flight.flight_id,
                "parent_flight_id": draft["parent_flight_id"],
                "reviewer": draft["reviewer"],
                "phase_intervals": len(draft["phases"]),
                "reviewed_event_intervals": len(draft["event_coverage"]),
                "event_intervals": len(draft["events"]),
                "adjudicated": draft["adjudication"] is not None,
            }
        if mode == "export":
            return export_review(flight, draft, args.output)
        write_editor(flight, draft, args.output)
    else:
        left, right = load_review(flight, args.left), load_review(flight, args.right)
        if mode == "adjudicate":
            decision = load_review(flight, args.decision)
            final = adjudicate_review(flight, decision, left, right)
            save_review(flight, final, args.output)
        else:
            if mode == "compare":
                agreement = compare_reviews(flight, left, right)
                if args.output:
                    if args.output.suffix.lower() != ".json":
                        raise ValueError("Use a .json path for the agreement record")
                    write_text(
                        args.output,
                        json.dumps(agreement, indent=2, allow_nan=False),
                        exclusive=True,
                    )
                return agreement
            draft = (
                load_review(flight, args.draft)
                if args.draft
                else new_review(flight, left["parent_flight_id"], args.reviewer)
            )
            if (
                draft["reviewer"] != args.reviewer
                or draft["parent_flight_id"] != left["parent_flight_id"]
            ):
                raise ValueError(
                    "Decision draft must match the specified reviewer and parent flight"
                )
            write_editor(flight, draft, args.output, reference_reviews=(left, right))
    return {"flight_id": flight.flight_id, "output": str(args.output)}
