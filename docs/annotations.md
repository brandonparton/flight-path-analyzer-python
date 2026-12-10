# Independent telemetry reviews

A review records one person's reference labels for one recording and one parent sortie. Start each reviewer from a fresh template. Assign parent identifiers and any train, validation and test splits before inspecting predictions. Reviewers can mark intervals uncertain and leave observations unreviewed. Keep separate copies of their original sidecars for adjudication. [Reserve a study cohort and materialize its training manifest](review-cohorts.md)

## Review a recording

The local editor charts observed channels for manual review. Select a start and end observation, enter the phase or event category, and record the supporting channel and uncertainty. Use the event coverage control to affirm which observations you assessed for possible anomalies. Choose **Find unreviewed interval** to zoom to the earliest uncovered phase or event-review range. The selection stops at a gap longer than three median sampling intervals. Inspect or narrow the range before applying a label. The ledger counts uncertain intervals separately. Download the review as a new JSON file. Resume a draft by opening it against the same original recording.

```bash
flight-intel review start recording.csv reviewer-a.html --reviewer Analyst-A --parent sortie-001
flight-intel review start recording.csv reviewer-b.html --reviewer Analyst-B --parent sortie-001
flight-intel review check recording.csv a.json
flight-intel review resume recording.csv a.json a-next.html
flight-intel review compare recording.csv a.json b.json
```

Use a local recording or a normalized Parquet exported from it. For Excel, supply the same worksheet on each invocation. Treat downloaded reviewer files as study records. Use neutral flight identifiers, parent sortie identifiers, filenames and worksheet names in blinded studies. These identifiers are visible to analysts. A pseudonymous reviewer ID can be used where the research team keeps its own attribution register.

## Interval contract

Version 1 uses the recording's `time` in seconds, retaining any nonzero starting offset. Both endpoints are **inclusive** and must be actual observation times. A single-observation label has equal endpoints. An interval covers the recorded observations between its endpoints. It makes no claim about unobserved movement in a telemetry gap.

| Array | Fields | Interpretation |
| --- | --- | --- |
| `phases` | `start_s`, `end_s`, `phase` and optional `uncertain`, `evidence`, `note` | Use ground, takeoff, climb, cruise, descent, approach or landing. At most one phase interval can cover a row. Unassigned and uncertain rows both abstain from classification agreement. |
| `event_coverage` | `start_s`, `end_s` | Explicitly affirms assessment for events over these rows. Coverage periods may be adjacent and cannot overlap. An empty event list represents reviewed normal observations **only inside** these periods. |
| `events` | `start_s`, `end_s`, `category` and optional `uncertain`, `evidence`, `note` | The analyst supplies a nonempty category. Every affected observation must fall inside declared coverage. Different categories may coincide. Same-category intervals within a review must be disjoint. |

`evidence` is a list of distinct observed canonical telemetry columns such as `airspeed` or `pitch`. Notes accept free text. A new review starts with all three arrays empty. It records the flight ID, source identity, original file digest, worksheet, row count, clock endpoints and normalized telemetry digest. The telemetry digest covers canonical channel names, units, measurement provenance, numeric values, observation order, the UTC clock when present and aircraft/altitude conventions. Model predictions and existing reference labels are excluded from this digest. Reopening against different normalized measurements or a different worksheet fails validation. A normalized in-memory flight without an original source digest can be reviewed. Archival export requires an imported source with a raw digest.

Review files use the standard source classes `measured`, `simulated`, `synthetic` and `unknown`. A free-text provider source uses the neutral display class `unknown` and a `source_sha256` checksum of its exact UTF-8 declaration. The HTML and its downloadable draft carry that checksum. The original recording and archival Parquet retain the provider declaration. Opening an older plaintext draft against its original recording produces a redacted editor and download. Preserve the original sidecar if its digest already appears in an adjudication. Source checksums permit equality checks across recordings and cannot establish anonymity for easily guessed labels.

## Interpret reviewer agreement

`compare` validates the two reviews against the same recording and parent mission, and requires distinct reviewer IDs. Phase agreement weights each mutually certain observation equally. The confusion matrix has the first reviewer in rows and the second in columns. Cohen's κ adjusts agreement by the chance agreement from those row and column marginals. An empty overlap or a degenerate chance denominator yields an unavailable value. Contiguous disagreements retain both phase names, observed start/end times and observation counts.

Transition comparisons use a phase change between two adjacent, jointly certain samples. Match the same origin and destination phases, one-to-one, in chronological order within 15 seconds. Report signed timing differences (second reviewer minus first). Unreviewed or uncertain rows interrupt matching. Phase changes observed across a data gap have timing uncertainty bounded by the sampling interval.

Event comparison uses observations both reviewers covered and treats uncertain event rows as unscorable. To avoid penalizing a reviewer for censoring at a coverage boundary, a same-category group of overlapping intervals is excluded whenever any member extends outside the shared scorable rows. The comparison reports excluded intervals and reasons. Among eligible events, events of the same category match on at least one shared observation. The matching takes the earliest overlapping pair in chronological order, counting each event once. The output shows unmatched entries and the observation-based intersection-over-union and onset difference of each match. Positive agreement is twice the match count divided by the sum of both eligible counts. With no positive events it is unavailable. The coverage counts still distinguish reviewed normal observations from unreviewed data. These are agreement measures between people. Neither reviewer serves as independent ground truth for the other.

## Adjudicate and export

A designated analyst reviews the differences and creates a separate decision sidecar for the same recording and parent flight. Explicitly confirm the entire event review period for an event-free recording. Neither the agreement calculation nor adjudication chooses labels automatically. Each adjudicated observation must have received both independent reviews. Uncertain calls can be settled by the adjudicator.

```bash
flight-intel review reconcile recording.csv a.json b.json decision-editor.html --reviewer Adjudicator --open
# Download the adjudicator's decision as decision.json.
flight-intel review adjudicate recording.csv decision.json a.json b.json adjudicated.json
flight-intel review export recording.csv adjudicated.json reference.parquet
```

The adjudication record binds the original reviewers and canonical review hashes to the supplied final decision digest. Editing the decision invalidates this binding. Reviewer IDs are local research attribution rather than identity authentication. Retain the original review files to reproduce the hashes.

Export requires a certain adjudicated phase on every observation, complete event coverage and resolution of every uncertain event. The fresh Parquet keeps original measurements, raw source digest and parent mission. Any previous phase column is retained under an unused source-prefixed name. The processing history retains previous event labels, the decision, reviewers and review hashes. The archive's event list uses only adjudicated intervals. Export returns a manifest entry with the flight ID, parent ID, local path and explicit events array. Place the entry in the appropriate curated split and adjust the path if you move the archive. Ordinary curated manifests continue to accept externally supplied reference labels. [Curated training requirements](models.md)

`annotations.save_review` and `annotations.export_review` publish to new destinations atomically. An existing destination is protected even when another writer races to create it. The library API in `flight_analyzer.annotations` also provides `new_review`, `validate_review`, `load_review`, `compare_reviews` and `adjudicate_review` for local study tooling.

