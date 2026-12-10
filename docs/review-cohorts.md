# Reserve a cohort before reviewing flights

The reservation assigns entire parent sorties to training, validation and test before reference annotation. Use it when planning a study on local telemetry. Keep the original assignment alongside the reviewer sidecars, adjudicated archives and benchmark results.

## Choose the recordings

Create a local `candidates.json` with paths relative to the file or absolute paths. Declare the dataset as `measured`, `simulated` or `synthetic` according to its origin. Each candidate requires an explicit flight ID and a parent flight ID. Clips from the same underlying sortie share the parent ID. These example names illustrate the file format.

```json
{
  "dataset": "measured",
  "recordings": [
    {"path": "mission-a.csv", "flight_id": "a", "parent_flight_id": "mission-a"},
    {"path": "observations.xlsx", "sheet": "Mission B", "flight_id": "b", "parent_flight_id": "mission-b"},
    {"path": "observations.xlsx", "sheet": "Mission C", "flight_id": "c", "parent_flight_id": "mission-c"}
  ]
}
```

```bash
flight-intel review reserve candidates.json assignment.json --seed 42 --validation-parents 1 --test-parents 1
```

Choose a seed and parent counts before reviewing outcomes. Each holdout needs at least one parent and training needs at least one remaining parent. The version 1 procedure ranks distinct parents by the SHA-256 of canonical JSON `[seed, parent_id]`, breaking ties by parent ID. The first requested groups enter validation, the next enter test and the rest enter training. The assignment is reproducible across candidate order, filenames and directories. Data source, original bytes, worksheet, normalized instrument values and clock remain bound to each recording. Changing source bytes changes the recorded assignment digest.

The check rejects repeated signal content across containers and repeated workbook sheets. Distinct sheets with different signals can share a workbook. For a known aircraft with UTC timestamps, two distinct parents cannot occupy overlapping recording intervals, including a shared endpoint. Relative time alone cannot establish this relationship. The operator supplies reliable sortie IDs for fragmented or anonymized data. The reservation reads source records to validate telemetry and compute fingerprints. Phase and anomaly labels have no role in allocation. Previously adjudicated review exports are ineligible as candidates.

## Review and materialize

Use neutral flight IDs, parent mission IDs, filenames and worksheet names when allocating blinded studies. Give each reviewer the offline editor for their assigned recording. Use the candidate's `--flight-id` whenever an input lacks an embedded ID, and supply the same worksheet throughout the review. The review binds the source declaration returned by the importer. A new reservation identifies free-text provider sources by checksum. Older reservations remain valid against the original declaration and retain their original assignment digests. For a candidate with an unknown source declaration, keep the same declaration through export. The study's dataset origin is recorded separately in the manifest. [Review and adjudication commands](annotations.md)

After every reserved recording has an independently reviewed and adjudicated Parquet export, create a training manifest using all the archives. Their argument order is immaterial.

```bash
flight-intel review manifest assignment.json curated.json a.parquet b.parquet c.parquet
python -m flight_analyzer.curated_experiment curated.json local-run
python -m flight_analyzer.curated_experiment curated.json local-run --evaluate
```

Materialization verifies the saved assignment checksum and seeded group order, each archive's original source identity, its reviewed parent, the adjudication digest, complete certain coverage and agreement between the stored row labels, stored event intervals and adjudicated decision. The manifest records the assignment digest, an exact Parquet checksum and explicit event intervals for each recording. The training loader checks each supplied archive checksum before decoding it. A local benchmark retains the assignment and archive digests with its input records. Paths in the generated manifest are relative to its directory where the filesystem permits.

The curated experiment learns normal behavior from its training partition. A reserved training flight with an adjudicated event makes this cohort ineligible for that experiment. Training also requires at least two observed phases. Validation and test each need both positive and negative observations. Missing reviews, insufficient coverage or failed partition requirements prevent manifest publication. Save these study outcomes when reporting feasibility. Selecting a new seed after seeing the labels would bias a holdout assessment. Use a prospectively designed additional cohort or a separately documented experimental design when the original study cannot support its intended comparison.

The reservation and manifest commands create fresh local JSON files and refuse an existing destination. A checksum links local artifacts and detects accidental changes. Establishing independent review, the time when allocation was committed and a credible blinding protocol remains the study team's responsibility. The ordinary curated manifest format also supports previously labeled datasets. [Curated experiments](models.md)

