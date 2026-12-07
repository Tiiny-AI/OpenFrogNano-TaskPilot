# OpenFrogNano-TaskPilot

[![Dataset](https://img.shields.io/badge/Dataset-Tiiny%2FOpenFrogNano--Tasks-blue)](https://huggingface.co/datasets/Tiiny/OpenFrogNano-Tasks)
[![Model](https://img.shields.io/badge/HuggingFace-Tiiny%2FOpenFrogNano--4B-yellow)](https://huggingface.co/Tiiny/OpenFrogNano-4B)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**OpenFrogNano-TaskPilot** is the **Issue-First, Online Difficulty-Calibrated** software-engineering task synthesis pipeline developed for **OpenFrogNano** (*OpenFrogNano: Training 4B Coding Agents via Loop RL*, Tiiny AI).

Rather than synthesizing static bug-fix tasks offline or distilling teacher trajectories, TaskPilot pairs directly with the live RL policy at each Loop RL round to generate verified, real-repository coding tasks right at the policy's learning frontier.

---

## How TaskPilot Works

New rounds use the `issue_first` workflow. Each new task samples an environment uniformly from the pool with replacement. The round closes admission when it reaches `admission.target_task_count` selected tasks.

1. **Prepare an environment.** Project the repository, base commit, initialization recipe and public test inventory. Keep the original benchmark issue and answers out of the author inputs.
2. **Write the issue.** The issue author inspects the base repository and describes a change to its public behavior.
3. **Rewrite and freeze the statement.** The rewrite role removes implementation hints. The resulting statement is the input to both writers.
4. **Write and verify the patches.** Independent roles produce the hidden tests and the reference fix. The grader runs the baseline and the patched repository, and the pre-reviewer checks the task against the frozen statement.
5. **Calibrate difficulty.** Run the solver with the configured seeds. The example configuration uses eight attempts per task.
6. **Admit, repair or refine.** The round records the acceptance decision for each revision. When enabled, a post-review or a difficulty adjustment can produce another revision for verification and calibration.

---

## Repository Layout

```text
OpenFrogNano-TaskPilot/
├── taskpilot/               # Core pipeline: generation, validation, calibration, refinement, CLI
│   └── prompts/             # Default generation, refinement and review prompts
├── configs/                 # Generation and round configuration templates
├── scripts/                 # JSON Schema export and solver Hermes startup
└── tests/                   # Comprehensive unit & contract test suite
```

---

The [offline fixtures](tests/fixtures/README.md) cover task bundle validation and example solver inputs.

To use the TaskPilot JSON Schemas in another tool, run `python3 scripts/export_schemas.py dist/schemas` from this checkout.

## Installation

Requires Python 3.12+:

```bash
pip install -e ".[test]"
```

Solver feedback is enabled by default for new rounds. After a task completes calibration and passes the quality checks, its result can appear in `solver_feedback.json` for the next issue author. Inspect `solver-feedback/events.jsonl` under the pipeline output for `record`, `published`, and `snapshot_used` events.

The default feedback limit is 6000 UTF-8 bytes for the entire serialized file. To count teacher tokens instead, set `solver_feedback.tokenizer_path` to the local teacher tokenizer directory and install the `feedback` extra. Both modes use the limit in `solver_feedback.token_budget`. Disable feedback with `--no-solver_feedback.enabled` in the flag-based launcher or `enabled = false` under `[solver_feedback]` in the TOML template.

```bash
pip install -e ".[feedback,test]"
```

The `taskpilot` CLI uses the shared `openfrognano-swe-grader` client. For an SDK source install, install `packages/swe-grader` from the SDK first. Install its `server` extra together with `packages/swe-sandbox` and `packages/swe-harness` on grading hosts.

---

## Configure a round

Copy the two TOML templates and edit them for your deployment.

| Template | What to fill in |
| --- | --- |
| [generation.toml](configs/generation.toml) | Set the run ID, environment and issue prompt paths and their SHA-256 digests, allowed implementation directories, and teacher, Hermes and grader endpoints. |
| [run.toml](configs/run.toml) | Set the matching run ID and teacher settings, solver checkpoint, environment index, calibration budgets, service endpoints and concurrency. Bind the four issue-first prompts and the quality pre-review prompt by path and SHA-256. The draft includes a target of 300 admitted tasks. |

For a Responses teacher, update the existing generation settings in both files. Set the base URL and model ID to the values served by your deployment. With the reasoning settings below, remove the `[generation.sampling]` table from both files. Keep the separate calibration sampling settings for the solver.

```toml
[generation]
endpoint = "http://teacher-host:8322/v1"
request_model = "your-served-model-id"
api_mode = "responses"

[generation.reasoning]
effort = "medium"
summary = "auto"
```

The generator and solver hosts use OpenFrogNano-Hermes 0.2.0 or later (the optional `hermes` extra) with `trajectory_server.service`. The solver selects its strict XML policy through `service.run_solver`; the generator registers the artifact validator with the native runner.

If the teacher requires authentication, set `credential_env` under `[generation]` to the name of the environment variable holding the key on the Hermes host.

## CLI Overview

From a source checkout, use `python3 -m taskpilot` for the CLI and `python3 -m taskpilot.runner --help` for the flag-based round launcher. After installation, the CLI is also available as `taskpilot`.

```bash
taskpilot --help
```

Common workflow commands:

- **Validate configuration & contracts offline**:
  ```bash
  taskpilot check-generation-config "$GENERATION_CONFIG"
  taskpilot check-run-config "$RUN_TOML"          # List any missing fields
  taskpilot freeze-run-config "$RUN_TOML" "$RUN_CONFIG"  # Validate inputs and write the frozen JSON
  ```
- **Prepare shared repository environment pool**:
  ```bash
  taskpilot prepare-shared-generation-pool "$DATASET" "$POOL_DIR"
  ```
- **Run full online difficulty-calibrated synthesis + refinement round**:
  ```bash
  taskpilot run-taskpilot-round "$GENERATION_CONFIG" "$RUN_CONFIG" "$OUTPUT_DIR"
  ```
- **Inspect & verify exported dataset bundles**:
  ```bash
  taskpilot check-bundle <bundle-dir>
  taskpilot check-dataset <release-dir>
  ```

### Environment Variables

- `TASKPILOT_IMAGE_PREFIX`: Container image prefix for repository base images (default: `swerebench/`).
- `SWE_SANDBOX_CATALOG`: Optional default path to a prepared SWE sandbox catalog JSON.

---

## Prepare RL images

The training and Verified image producers run on their respective Docker hosts. Inspect the plan with `--dry-run`, then run the same command without that option to build and verify the images and publish the catalog.

```bash
python -m swe_sandbox prepare-training-images --data train.jsonl --catalog train-catalog.json --dry-run
python -m swe_sandbox prepare-verified-images --data eval.jsonl --recipes qualified-recipes.json --catalog eval-catalog.json --dry-run
```

Install the `grader` extra for Docker scoring. The grading service additionally consumes a pinned SWE harness and its source manifest.

## Running Tests

```bash
pytest -q
```

*(End-to-end tests that require an external Hermes `trajectory_server` are automatically skipped when `trajectory_server` is not installed.)*

---

## Citation

```bibtex
@article{zhang2026openfrognano,
  title   = {OpenFrogNano: Training 4B Coding Agents via Loop RL},
  author  = {Zhang, Shuhuai and Song, Yixin and Mi, Zeyu},
  year    = {2026},
  note    = {Tiiny AI Technical Report}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
