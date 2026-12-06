# OpenFrogNano-TaskPilot

[![Dataset](https://img.shields.io/badge/Dataset-Tiiny%2FOpenFrogNano--Tasks-blue)](https://huggingface.co/datasets/Tiiny/OpenFrogNano-Tasks)
[![Model](https://img.shields.io/badge/HuggingFace-Tiiny%2FOpenFrogNano--4B-yellow)](https://huggingface.co/Tiiny/OpenFrogNano-4B)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**OpenFrogNano-TaskPilot** is the **Issue-First, Online Difficulty-Calibrated** software-engineering task synthesis pipeline developed for **OpenFrogNano** (*OpenFrogNano: Training 4B Coding Agents via Loop RL*, Tiiny AI).

Rather than synthesizing static bug-fix tasks offline or distilling teacher trajectories, TaskPilot pairs directly with the live RL policy at each Loop RL round to generate verified, real-repository coding tasks right at the policy's learning frontier.

---

## How TaskPilot Works

Each TaskPilot round runs a six-stage verifiable synthesis and calibration pipeline over real open-source Python repositories:

1. **Repository & Test-Suite Environment Projection**: Prepares isolated Docker environments from target repositories without exposing any benchmark problem statements or solutions to the generator.
2. **Issue-First Proposal (Problem-First)**: A proposer agent explores the repository inside the container and authors a realistic issue specification before touching any code.
3. **Reference Patch & Authoring Verification**: A patch/test authoring stage produces a clean minimal fix and standalone verification tests, verified independently via `swe_grader` (baseline fails, gold patch passes, no regressions).
4. **Prompt Compression & Leakage Scrubbing**: Strips implementation hints and overly prescriptive instructions so the solver must genuinely diagnose the codebase.
5. **Online Solver Calibration (`N=8`)**: Evaluates the current RL policy checkpoint across `N=8` independent rollouts in the sandbox to measure live solve rate and filter out trivial (`8/8`) or unsolvable (`0/8`) tasks.
6. **Feedback-Guided Refinement & Admission**: Uses online solver failure traces to refine overly easy or underspecified tasks (hardening, relaxing, or discarding broken environments) and exports admitted tasks as RL-ready Parquet/JSONL datasets.

---

## Repository Layout

```text
OpenFrogNano-TaskPilot/
├── src/
│   ├── taskpilot/           # Core pipeline: planner, generation, validation, calibration, refinement, CLI
│   ├── swe_grader/          # Standalone container patch & authored-test verification library
│   └── swe_sandbox/         # Offline/online SWE sandbox catalog & workflow helpers
├── configs/                 # Example TOML/YAML run, generation, workspace, and solver configs
├── prompts/                 # System/role prompt templates for Issue-First authoring, auditing, and refinement
├── schemas/                 # JSON Schemas for task packages, calibration records, and batch plans
├── scripts/                 # Helper scripts for launching local synthesis/calibration services
└── tests/                   # Comprehensive unit & contract test suite
```

---

## Installation

Requires Python 3.12+:

```bash
pip install -e ".[test]"
```

Optional extras (`planner`, `feedback`) install `transformers` for tokenizer/length accounting:

```bash
pip install -e ".[planner,feedback,test]"
```

This installs the `taskpilot` CLI along with the bundled `swe_grader` and `swe_sandbox` packages.

---

## CLI Overview

Check available commands:

```bash
taskpilot --help
```

Common workflow commands:

- **Validate configuration & contracts offline**:
  ```bash
  taskpilot check-config --config configs/workspace.toml
  taskpilot check-generation-config --config configs/generation.toml
  taskpilot check-run-config --config configs/run.toml
  ```
- **Prepare shared repository environment pool**:
  ```bash
  taskpilot prepare-shared-generation-pool --config configs/generation.toml
  ```
- **Run Issue-First task generation & independent verification**:
  ```bash
  taskpilot generate-tasks --config configs/generation.toml
  ```
- **Run full online difficulty-calibrated synthesis + refinement round**:
  ```bash
  taskpilot run-taskpilot-round --config configs/run.toml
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
