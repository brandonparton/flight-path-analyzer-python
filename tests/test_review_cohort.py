import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from flight_analyzer.annotations import _digest, adjudicate_review, export_review, new_review
from flight_analyzer.curated_experiment import claim_recording, prepare_manifest
from flight_analyzer.review_cohort import materialize_manifest, reserve_cohort
from flight_analyzer.telemetry import load_flight, save_parquet


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(offset):
    return [{"time": t, "altitude": 100 * offset + t**2, "airspeed": 80 + t} for t in (0, 3, 5, 9)]


@pytest.fixture
def candidates(tmp_path):
    entries = []
    for i in range(5):
        name = f"track-{i}"
        raw = write(tmp_path / f"{name}.json", {"source": "synthetic", "records": records(i)})
        entries.append(
            {"path": raw.name, "flight_id": name, "parent_flight_id": f"sortie-{min(i, 3)}"}
        )
    return write(tmp_path / "candidates.json", {"dataset": "synthetic", "recordings": entries})


def reserve(candidates, output=None, **kwargs):
    opts = {"seed": 13, "validation_parents": 1, "test_parents": 1, **kwargs}
    path = output or candidates.parent / "assignment.json"
    return reserve_cohort(candidates, path, **opts)


def export_all(candidates, spec, *, abnormal_train=False, withhold=False):
    entries = {row["flight_id"]: row for row in read(candidates)["recordings"]}
    paths = []
    for split, members in spec["splits"].items():
        for member in members:
            name = member["flight_id"]
            src = entries[name]
            flight = load_flight(
                candidates.parent / src["path"], flight_id=name, sheet=src.get("sheet")
            )
            reviews = []
            for reviewer in ("fixture-A", "fixture-B", "fixture-decision"):
                doc = new_review(flight, member["parent_flight_id"], reviewer)
                doc["event_coverage"] = [{"start_s": 0, "end_s": 9}]
                doc["phases"] = [
                    {"phase": "ground", "start_s": 0, "end_s": 3},
                    {"phase": "climb", "start_s": 5, "end_s": 9},
                ]
                if (split == "train" and abnormal_train) or (split != "train" and not withhold):
                    doc["events"] = [{"start_s": 3, "end_s": 5, "category": "sensor"}]
                reviews.append(doc)
            decision = adjudicate_review(flight, reviews[2], reviews[0], reviews[1])
            path = candidates.parent / "exports" / f"{name}.parquet"
            export_review(flight, decision, path)
            paths.append(path)
    return paths


def test_assignment_is_portable_deterministic_label_independent_and_exclusive(candidates, tmp_path):
    opt = {"validation_parents": 2}
    a = reserve(candidates, **opt)
    groups = [{m["parent_flight_id"] for m in members} for members in a["splits"].values()]
    assert [len(g) for g in groups] == [1, 2, 1]
    assert set.intersection(*groups) == set() and len(set.union(*groups)) == sum(map(len, groups))
    assert "path" not in (tmp_path / "assignment.json").read_text()
    data = read(candidates)
    data["recordings"].reverse()
    origin = tmp_path / data["recordings"][0]["path"]
    origin.rename(tmp_path / "moved.json")
    data["recordings"][0]["path"] = "moved.json"
    write(candidates, data)
    assert reserve(candidates, tmp_path / "second.json", **opt) == a
    with pytest.raises(FileExistsError):
        reserve(candidates, **opt)
    assert read(tmp_path / "assignment.json") == a
    b = reserve(candidates, tmp_path / "other.json", seed=145, **opt)
    assert b["assignment_sha256"] != a["assignment_sha256"]


@pytest.mark.parametrize(
    "change,error",
    [
        ({"validation_parents": 0}, "positive integer"),
        ({"test_parents": True}, "positive integer"),
        ({"seed": -1}, "nonnegative"),
        ({"test_parents": 3}, "at least one"),
    ],
)
def test_parent_scope_counts(candidates, change, error):
    with pytest.raises(ValueError, match=error):
        reserve(candidates, **change)
    assert not (candidates.parent / "assignment.json").exists()


def test_candidate_identity_and_provenance(candidates):
    spec = read(candidates)
    row = spec["recordings"][1]
    row["path"] = spec["recordings"][0]["path"]
    write(candidates, spec)
    with pytest.raises(ValueError, match="Duplicate source"):
        reserve(candidates)
    row["path"] = "track-1.json"
    row["flight_id"] = spec["recordings"][0]["flight_id"]
    write(candidates, spec)
    with pytest.raises(ValueError, match="Duplicate candidate"):
        reserve(candidates)
    row["flight_id"] = "track-1"
    row["parent_flight_id"] = "incorrect"
    path = candidates.parent / row["path"]
    write(path, {**read(path), "parent_flight_id": "authoritative-parent"})
    write(candidates, spec)
    with pytest.raises(ValueError, match="Conflicting parent"):
        reserve(candidates)
    write(candidates, {**spec, "dataset": "measured"})
    with pytest.raises(ValueError, match="provenance"):
        reserve(candidates)


def test_overlapping_aircraft_across_declared_parents(candidates):
    for i in (0, 1):
        path = candidates.parent / f"track-{i}.json"
        raw = read(path)
        for row in raw["records"]:
            row["timestamp"] = f"2020-01-01T00:00:{row['time']:02}Z"
        raw["aircraft_id"] = f"N-{i or 1}"
        write(path, raw)
    with pytest.raises(ValueError, match="Overlapping UTC.*parent flights"):
        reserve(candidates)
    spec = read(candidates)
    spec["recordings"][1]["parent_flight_id"] = spec["recordings"][0]["parent_flight_id"]
    write(candidates, spec)
    reserve(candidates)


def test_workbook_sheets_flow_through_training_manifest(tmp_path):
    entries = []
    workbook = tmp_path / "data.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        for i in range(3):
            name = f"sortie-{i}"
            pd.DataFrame(records(i)).to_excel(writer, sheet_name=name, index=False)
            entries.append(
                {"flight_id": name, "parent_flight_id": name, "path": workbook.name, "sheet": name}
            )
    candidates = write(
        tmp_path / "candidates.json", {"dataset": "synthetic", "recordings": entries}
    )
    spec = reserve(candidates)
    paths = export_all(candidates, spec)
    output = tmp_path / "training" / "manifest.json"
    manifest = materialize_manifest(tmp_path / "assignment.json", reversed(paths), output)
    assert manifest["assignment_sha256"] == spec["assignment_sha256"]
    assert read(output) == manifest
    dataset, _, batches, record = prepare_manifest(output)
    assert dataset == "synthetic" and len(batches) == 3
    assert len({r["raw_sha256"] for group in record.values() for r in group}) == 1
    assert len({r["telemetry_sha256"] for group in record.values() for r in group}) == 3
    assert all(
        r["assignment_sha256"] == spec["assignment_sha256"]
        for rows in record.values()
        for r in rows
    )
    assert {r["archive_sha256"] for rows in record.values() for r in rows} == {
        e["archive_sha256"] for entries in manifest["splits"].values() for e in entries
    }
    assert all(
        not Path(m["path"]).is_absolute() for group in manifest["splits"].values() for m in group
    )
    with pytest.raises(FileExistsError):
        materialize_manifest(tmp_path / "assignment.json", paths, output)
    with paths[0].open("ab") as f:
        f.write(b"a replacement byte")
    with pytest.raises(ValueError, match="checksum"):
        prepare_manifest(output)


def test_workbook_duplicate_guards(candidates):
    f = load_flight(candidates.parent / "track-0.json")
    g = load_flight(candidates.parent / "track-1.json")
    g.metadata["raw_sha256"] = f.metadata["raw_sha256"]
    raws, normalized = {}, set()
    f.metadata["worksheet"] = "a"
    g.metadata["worksheet"] = "b"
    claim_recording(f, raws, normalized)
    for other in (None, "a"):
        g.metadata["worksheet"] = other
        with pytest.raises(ValueError, match="Duplicate source"):
            claim_recording(g, raws, normalized)
    f.metadata["worksheet"] = "b"
    with pytest.raises(ValueError, match="Duplicate source"):
        claim_recording(f, raws, normalized)
    f.metadata["worksheet"] = ""
    with pytest.raises(ValueError, match="worksheet identity"):
        claim_recording(f, raws, normalized)
    f.metadata["worksheet"] = None
    f.metadata["raw_sha256"] = "xyz"
    with pytest.raises(ValueError, match="Invalid source digest"):
        claim_recording(f, raws, normalized)


def test_plaintext_legacy_reservation_matches_the_original_archived_source(candidates, tmp_path):
    source = "fixture / historical outcome B"
    for entry in read(candidates)["recordings"]:
        path = tmp_path / entry["path"]
        write(path, {**read(path), "source": source})
    spec = reserve(candidates)
    assert source not in (tmp_path / "assignment.json").read_text()
    paths = export_all(candidates, spec)
    for members in spec["splits"].values():
        for member in members:
            identity = member["recording"]
            assert identity["source"] == "unknown"
            identity.pop("source_sha256")
            identity["source"] = source
    spec["assignment_sha256"] = _digest({k: v for k, v in spec.items() if k != "assignment_sha256"})
    original = write(tmp_path / "legacy.json", spec)
    manifest = materialize_manifest(original, paths, tmp_path / "training.json")
    assert manifest["assignment_sha256"] == spec["assignment_sha256"]
    assert load_flight(paths[0]).source == source


@pytest.mark.parametrize(
    "abnormal,withhold,error",
    [(True, False, "training member.*ineligible"), (False, True, "requires both normal")],
)
def test_ineligible_cohort_never_reallocates(candidates, tmp_path, abnormal, withhold, error):
    reservation = tmp_path / "assignment.json"
    spec = reserve(candidates)
    paths = export_all(candidates, spec, abnormal_train=abnormal, withhold=withhold)
    out = tmp_path / "manifest.json"
    with pytest.raises(ValueError, match=error):
        materialize_manifest(reservation, paths, out)
    assert read(reservation) == spec and not out.exists()


def test_missing_extra_unadjudicated_modified_archives(candidates, tmp_path):
    spec = reserve(candidates)
    assignment = tmp_path / "assignment.json"
    out = tmp_path / "manifest.json"
    paths = export_all(candidates, spec)
    with pytest.raises(ValueError, match="Missing adjudicated archives.*track-"):
        materialize_manifest(assignment, paths[1:], out)
    with pytest.raises(ValueError, match="Unexpected or duplicate"):
        materialize_manifest(assignment, [paths[0], paths[0]], out)
    with pytest.raises(ValueError, match="Parquet archives"):
        materialize_manifest(assignment, [candidates], out)
    member = spec["splits"]["train"][0]
    ident = member["flight_id"]
    flight = load_flight(tmp_path / f"{ident}.json", flight_id=ident)
    fresh = tmp_path / "raw.parquet"
    save_parquet(flight, fresh)
    with pytest.raises(ValueError, match="No final adjudication"):
        materialize_manifest(assignment, [fresh], out)
    source = load_flight(paths[0])
    cases = [
        (lambda f: f.metadata.update(raw_sha256="e" * 64), "Source recording differs"),
        (lambda f: f.frame.__setitem__("flight_phase", "landing"), "Stored phase or event"),
        (
            lambda f: f.events.append({"start_s": 0, "end_s": 0, "category": "copied"}),
            "Stored phase or event",
        ),
        (
            lambda f: f.metadata["processing"][-1].update(review_sha256="b" * 64),
            "adjudication digest",
        ),
    ]
    for i, (change, error) in enumerate(cases):
        f = deepcopy(source)
        change(f)
        altered = tmp_path / f"altered-{i}.parquet"
        save_parquet(f, altered)
        with pytest.raises(ValueError, match=error):
            materialize_manifest(assignment, [altered], out)
    assert not out.exists()
    # Prior adjudication on a candidate is detectable even when labels are unchanged.
    s = read(candidates)
    next(e for e in s["recordings"] if e["flight_id"] == source.flight_id)["path"] = str(paths[0])
    write(candidates, s)
    with pytest.raises(ValueError, match="already adjudicated"):
        reserve(candidates, tmp_path / "other.json")


def test_corrupt_and_misallocated_reservation(candidates, tmp_path):
    spec = reserve(candidates)
    spec["seed"] += 1
    path = write(tmp_path / "bad.json", spec)
    with pytest.raises(ValueError, match="assignment checksum mismatch"):
        materialize_manifest(path, [], tmp_path / "out.json")
    spec["seed"] -= 1
    splits = spec["splits"]
    splits["train"], splits["test"] = splits["test"], splits["train"]
    spec["assignment_sha256"] = _digest({k: v for k, v in spec.items() if k != "assignment_sha256"})
    write(path, spec)
    with pytest.raises(ValueError, match="seeded parent assignment"):
        materialize_manifest(path, [], tmp_path / "out.json")
