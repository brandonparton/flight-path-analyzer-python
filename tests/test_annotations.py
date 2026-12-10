import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pandas as pd
import pytest

from flight_analyzer.annotations import (
    adjudicate_review,
    compare_reviews,
    export_review,
    load_review,
    new_review,
    save_review,
    validate_review,
)
from flight_analyzer.curated_experiment import prepare_manifest
from flight_analyzer.telemetry import load_flight, normalize_flight, save_parquet


def recording(tmp_path, name="sample", offset=0):
    records = [
        {
            "time": t,
            "altitude": offset + t**2,
            "airspeed": 90 + offset + t / 100,
            "pitch": t / 20,
            "flight_phase": "landing",
            "source_flight_phase": "original",
        }
        for t in (10, 13, 14, 20, 23, 29, 38, 40)
    ]
    raw = tmp_path / (name + ".json")
    raw.write_text(
        json.dumps(
            {
                "source": "measured",
                "flight_id": name,
                "records": records,
                "events": [{"start_s": 20, "end_s": 20, "category": "source_flag"}],
            }
        )
    )
    return load_flight(raw)


@pytest.fixture
def flight(tmp_path):
    return recording(tmp_path)


def interval(a, b, **extra):
    return {"start_s": a, "end_s": b, **extra}


def review(flight, reviewer):
    doc = new_review(flight, flight.flight_id, reviewer)
    doc["phases"] = [
        interval(10, 14, phase="ground"),
        interval(20, 40, phase="climb", evidence=["pitch"]),
    ]
    doc["event_coverage"] = [interval(10, 40)]
    return doc


def test_empty_is_unreviewed_and_review_publication_is_exclusive(tmp_path, flight):
    a = new_review(flight, "parent", "one")
    b = new_review(flight, "parent", "two")
    assert not a["phases"] and not a["events"] and not a["event_coverage"]
    assert a["recording"]["raw_sha256"] == flight.metadata["raw_sha256"]
    blank = compare_reviews(flight, a, b)
    assert blank["phases"]["joint_rows"] == blank["events"]["jointly_reviewed_rows"] == 0
    assert blank["phases"]["agreement"] is blank["phases"]["cohen_kappa"] is None
    assert blank["events"]["positive_agreement"] is None
    path = tmp_path / "review.json"

    def publish(who):
        try:
            save_review(flight, who, path)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(publish, (a, b))) == [False, True]
    assert load_review(flight, path) in (a, b)
    with pytest.raises(ValueError, match="json filename"):
        save_review(flight, a, tmp_path / "file.txt")
    path.write_text('{"version":1,"version":1}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_review(flight, path)


def test_recording_clock_sheet_and_source_attribution(tmp_path):
    book = tmp_path / "data.xlsx"
    with pd.ExcelWriter(book) as writer:
        for sheet in ("one", "two"):
            pd.DataFrame({"time": [0, 3], "altitude": [25, 26]}).to_excel(
                writer, index=False, sheet_name=sheet
            )
    one = load_flight(book, sheet="one")
    two = load_flight(book, sheet="two")
    draft = new_review(one, "sortie", "A")
    # Browser JSON serializers write integer-valued times without a decimal point.
    draft["recording"]["first_s"] = 0
    draft["recording"]["last_s"] = 3
    validate_review(one, draft)
    assert one.metadata["raw_sha256"] == two.metadata["raw_sha256"]
    with pytest.raises(ValueError, match="recording differs"):
        validate_review(two, draft)
    dest = tmp_path / "normalized.parquet"
    save_parquet(one, dest)
    validate_review(load_flight(dest), draft)
    one.frame.loc[1, "time"] = 2.0
    with pytest.raises(ValueError, match="recording differs"):
        validate_review(one, draft)


def test_hidden_source_is_bound_even_for_the_same_original_bytes(flight):
    flight.source = "Fixture provider / cohort B"
    clean = new_review(flight, flight.flight_id, "scripted")
    assert clean["recording"]["source"] == "unknown"
    assert clean["recording"]["source_sha256"] == hashlib.sha256(flight.source.encode()).hexdigest()
    legacy = deepcopy(clean)
    legacy["recording"].pop("source_sha256")
    legacy["recording"]["source"] = flight.source
    validate_review(flight, legacy)
    changed = deepcopy(clean)
    changed["recording"].pop("source_sha256")
    with pytest.raises(ValueError, match="recording differs"):
        validate_review(flight, changed)
    flight.source = "Fixture provider / cohort A"
    for review in (clean, legacy):
        with pytest.raises(ValueError, match="recording differs"):
            validate_review(flight, review)


def test_legacy_plaintext_sealed_decision_keeps_its_original_provenance_and_hash(flight, tmp_path):
    flight.source = "fixture / historical provider"
    drafts = [review(flight, who) for who in ("legacy-A", "legacy-B", "legacy-decision")]
    for draft in drafts:
        draft["recording"].pop("source_sha256")
        draft["recording"]["source"] = flight.source
    sealed = adjudicate_review(flight, drafts[2], drafts[0], drafts[1])
    decision_hash = sealed["adjudication"]["decision_sha256"]
    output = tmp_path / "legacy.parquet"
    export_review(flight, sealed, output)
    result = load_flight(output)
    assert result.source == flight.source
    audit = result.metadata["processing"][-1]["review"]
    assert audit["recording"]["source"] == flight.source
    assert audit["adjudication"]["decision_sha256"] == decision_hash
    validate_review(result, audit)


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda d: d.update(version=True), "version"),
        (lambda d: d.update(extra="typo"), "structure"),
        (lambda d: d.update(reviewer=" "), "reviewer"),
        (lambda d: d["recording"].update(raw_sha256="a" * 64), "recording differs"),
        (lambda d: d["phases"].append(interval(14, 20, phase="approach")), "Overlapping"),
        (lambda d: d["phases"][0].update(phase="holding"), "Unsupported"),
        (lambda d: d["phases"][0].update(start_s=12), "observed sample"),
        (lambda d: d["phases"][0].update(end_s=True), "observed sample"),
        (lambda d: d["phases"][1].update(end_s=10), "ordered"),
        (lambda d: d["phases"][1].update(note=123), "note"),
        (lambda d: d["phases"][1].update(uncertain="yes"), "boolean"),
        (lambda d: d["phases"][1].update(evidence=["pitch", "pitch"]), "evidence"),
        (lambda d: d["phases"][1].update(evidence=["flight_phase"]), "evidence"),
        (lambda d: d.update(event_coverage="all"), "array"),
        (lambda d: d["event_coverage"][0].update(category="clear"), "Unknown field"),
        (lambda d: d["events"].append(5), "interval object"),
        (
            lambda d: d.update(
                events=[interval(10, 20, category="x"), interval(14, 20, category="x")]
            ),
            "Overlapping",
        ),
        (lambda d: d.update(events=[interval(10, 13, category="")]), "category"),
        (
            lambda d: d.update(
                event_coverage=[interval(13, 40)], events=[interval(10, 13, category="x")]
            ),
            "explicit event",
        ),
    ],
)
def test_invalid_annotations(flight, mutation, error):
    doc = review(flight, "A")
    mutation(doc)
    with pytest.raises(ValueError, match=error):
        validate_review(flight, doc)


def test_confusion_transitions_and_event_scope(flight):
    a = review(flight, "one")
    b = review(flight, "two")
    a["phases"] = [
        interval(10, 14, phase="ground"),
        interval(20, 29, phase="climb"),
        interval(38, 38, phase="cruise", uncertain=True),
    ]
    b["phases"] = [
        interval(10, 13, phase="ground"),
        interval(14, 29, phase="climb"),
        interval(38, 40, phase="descent"),
    ]
    b["event_coverage"] = [interval(10, 29)]
    a["events"] = [
        interval(20, 23, category="noise"),
        interval(38, 40, category="bias"),
        interval(13, 13, category="drift", uncertain=True),
    ]
    b["events"] = [
        interval(23, 29, category="noise"),
        interval(10, 10, category="noise"),
        interval(13, 13, category="drift"),
    ]
    out = compare_reviews(flight, a, b)
    ph, ev = out["phases"], out["events"]
    assert ph["joint_rows"] == 6 and ph["left_uncertain"] == 1
    assert ph["agreement"] == pytest.approx(5 / 6)
    assert ph["cohen_kappa"] == pytest.approx(2 / 3)
    assert ph["disagreements"] == [
        {"start_s": 14, "end_s": 14, "left": "ground", "right": "climb", "rows": 1}
    ]
    assert ph["transitions"]["right_minus_left_s"] == [-6]
    assert ev["jointly_reviewed_rows"] == 5
    assert ev["left_excluded"] == 2 and ev["right_excluded"] == 1
    assert ev["matched"] == 1
    assert ev["positive_agreement"] == pytest.approx(2 / 3)
    assert ev["matches"][0]["sample_iou"] == pytest.approx(1 / 3)
    assert ev["matches"][0]["start_difference_s"] == 3
    assert ev["right_unmatched"] == [b["events"][1]]
    assert {x["reason"] for x in ev["left_excluded_intervals"]} == {
        "uncertain",
        "outside_joint_coverage",
    }
    assert (
        compare_reviews(flight, a, b, transition_tolerance_s=5)["phases"]["transitions"]["matched"]
        == 0
    )
    with pytest.raises(ValueError, match="tolerance"):
        compare_reviews(flight, a, b, transition_tolerance_s=float("nan"))


def test_match_each_event_once_and_preserve_clean_agreement(flight):
    a, b = review(flight, "one"), review(flight, "two")
    a["phases"] = b["phases"] = [interval(10, 40, phase="ground")]
    a["events"] = [interval(13, 14, category="fuel"), interval(38, 40, category="fuel")]
    b["events"] = [interval(10, 10, category="fuel"), interval(13, 40, category="fuel")]
    out = compare_reviews(flight, a, b)
    assert out["phases"]["agreement"] == 1 and out["phases"]["cohen_kappa"] is None
    assert out["events"]["matched"] == 1
    assert out["events"]["left_unmatched"] == [a["events"][1]]
    assert out["events"]["right_unmatched"] == [b["events"][0]]
    assert out["events"]["positive_agreement"] == 0.5


def test_censored_positive_cannot_turn_into_an_unmatched_negative(flight):
    a, b = review(flight, "one"), review(flight, "two")
    b["event_coverage"] = [interval(14, 40)]
    a["events"] = [interval(10, 20, category="drift"), interval(38, 38, category="drift")]
    b["events"] = [interval(14, 20, category="drift"), interval(38, 40, category="drift")]
    result = compare_reviews(flight, a, b)["events"]
    assert result["left_excluded"] == result["right_excluded"] == 1
    assert result["right_excluded_intervals"][0]["reason"] == "overlaps_censored_event"
    assert result["positive_agreement"] == 1


def test_binding_checks_parent_conflicts_and_utc_clock(tmp_path):
    p = tmp_path / "partial.csv"
    p.write_text(
        "timestamp,pitch,parent_flight_id\n2025-01-01T00:00:00Z,0,sortie-1\n2025-01-01T00:00:02Z,2,sortie-1\n"
    )
    f = load_flight(p)
    with pytest.raises(ValueError, match="Conflicting parent"):
        new_review(f, "other", "A")
    d = new_review(f, "sortie-1", "A")
    f.frame["timestamp"] = f.frame.timestamp + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="recording differs"):
        validate_review(f, d)
    f.metadata["raw_sha256"] = "malformed"
    with pytest.raises(ValueError, match="source SHA"):
        new_review(f, "sortie-1", "A")


def test_adjudication_guards(flight, tmp_path):
    d, a, b = map(lambda s: review(flight, s), ("Judge", "X", "Y"))
    with pytest.raises(ValueError, match="adjudication"):
        export_review(flight, d, tmp_path / "f.parquet")
    with pytest.raises(ValueError, match="independent"):
        adjudicate_review(flight, d, a, {**b, "reviewer": "x"})
    with pytest.raises(ValueError, match="different parent"):
        compare_reviews(flight, a, {**b, "parent_flight_id": "other"})
    with pytest.raises(ValueError, match="same parent"):
        adjudicate_review(flight, {**d, "parent_flight_id": "other"}, a, b)
    with pytest.raises(ValueError, match="exceeds"):
        adjudicate_review(flight, d, a, {**b, "phases": []})
    adopted = adjudicate_review(flight, d, a, b)
    assert d["adjudication"] is None
    altered = deepcopy(adopted)
    altered["phases"][1]["phase"] = "landing"
    with pytest.raises(ValueError, match="decision has changed"):
        validate_review(flight, altered)
    for params in (
        {"inputs": []},
        {"inputs": [{}, {}]},
        {"inputs": [adopted["adjudication"]["inputs"][0]] * 2},
    ):
        malformed = deepcopy(adopted)
        malformed["adjudication"].update(params)
        with pytest.raises(ValueError, match="adjudication|Adjudication"):
            validate_review(flight, malformed)


def test_partial_adjudication_and_in_memory_export(flight, tmp_path):
    a, b, d = [review(flight, who) for who in ("X", "Y", "Judge")]
    d["events"] = [interval(23, 29, category="unknown deviation", uncertain=True)]
    final = adjudicate_review(flight, d, a, b)
    with pytest.raises(ValueError, match="certain"):
        export_review(flight, final, tmp_path / "partial.parquet")
    clean = normalize_flight(flight.frame, flight_id=flight.flight_id, source="measured")
    a, b, d = [review(clean, who) for who in ("X", "Y", "Judge")]
    with pytest.raises(ValueError, match="original source"):
        export_review(clean, adjudicate_review(clean, d, a, b), tmp_path / "unbound.parquet")


def test_export_and_manifest_are_usable_without_modifying_source(tmp_path):
    splits = {}
    for i, split in enumerate(("train", "validation", "test")):
        flight = recording(tmp_path, split, offset=i)
        a, b, d = [review(flight, who) for who in ("A", "B", "Judge")]
        if split != "train":
            d["events"] = [interval(14, 20, category="sensor_review")]
        final = adjudicate_review(flight, d, a, b)
        raw = tmp_path / (split + ".json")
        original = raw.read_bytes()
        path = tmp_path / (split + ".parquet")
        entry = export_review(flight, final, path)
        exported = load_flight(path)
        assert exported.metadata["raw_sha256"] == flight.metadata["raw_sha256"]
        validate_review(exported, a)
        assert exported.metadata["processing"][-1]["prior_events"] == flight.events
        assert exported.metadata["processing"][-1]["review"] == final
        assert exported.frame.source_source_flight_phase.eq("landing").all()
        assert exported.frame.source_flight_phase.eq("original").all()
        assert flight.frame.flight_phase.eq("landing").all()
        assert exported.frame.flight_phase.iloc[-1] == "climb"
        assert raw.read_bytes() == original
        assert exported.events == entry["events"]
        with pytest.raises(FileExistsError):
            export_review(flight, final, path)
        splits[split] = [entry]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"dataset": "measured", "splits": splits}))
    _, _, _, actual = prepare_manifest(manifest)
    assert actual["train"][0]["events"] == []
    assert actual["test"][0]["events"][0]["category"] == "sensor_review"
