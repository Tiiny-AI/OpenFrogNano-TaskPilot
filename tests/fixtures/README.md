# Offline protocol fixtures

`bundle/` contains hand-authored fixtures for two revisions of one task, a shared environment and gold patch, separate grading and provenance manifests, and their solver JSONL rows. Revision 2 changes only the description and reuses the implementation and hidden tests. The provenance records no GLM calls or solver feedback.

All resource digests match the files. The repository `fixture/toy-calculator`, the all-ones commit, the `example.invalid` image and the all-zero image digest are placeholders for offline contract checks. Running these fixtures with a SWE agent would require real inputs and an adapter.

```bash
python3 -m taskpilot check-bundle tests/fixtures/bundle
python3 -m taskpilot show-solver-input tests/fixtures/bundle tasks/task-001/r1.json
```

`solver/tasks.jsonl` contains the approved solver fields for both historical revisions. Tests compare those rows with the manifests. Both revisions are retained for protocol testing and excluded from training releases.

`tests/offline_example.py` builds a linked checkpoint, profile, configuration and dataset in a new directory outside the repository. The weights are placeholder text and the validation and calibration records are synthetic. Run these checks offline. Keep real weights, trajectories and credentials outside this fixture directory.
