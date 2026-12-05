"""Real Git artifact boundaries and bounded pipeline decisions; no GPU or network."""

import asyncio
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePath
import subprocess

import pytest

from taskpilot.contracts import ContractError, load_task_package, solver_row
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.environments import prepare_environment
from taskpilot.generation.exporter import collect
from taskpilot.generation.pipeline import prepare, run
from taskpilot.adapters.glm_hermes import render_prompt


@pytest.mark.parametrize('field', ['max_generation_calls', 'max_rollouts', 'max_time_seconds'])
def test_removed_round_limits_are_rejected_in_generation_config(author, tmp_path, field):
    from taskpilot.generation.config import load_config
    _, _, params = author
    path = make_config(tmp_path, params)
    config = json.loads(path.read_text())
    config.setdefault('limits', {})[field] = 1
    path.write_text(json.dumps(config))
    with pytest.raises(ContractError, match='未知字段'):
        load_config(path)


def simulate_pre39_pathlib(patch):
    # Python 3.12's relative_to itself calls is_relative_to. Restore the older
    # relative_to behavior too, instead of breaking an API that Python 3.8 has.
    def relative_to(path, root):
        root = type(path)(root)
        if path.parts[:len(root.parts)] != root.parts:
            raise ValueError('Path is outside root')
        return type(path)(*path.parts[len(root.parts):])
    patch.setattr(PurePath, 'relative_to', relative_to)
    patch.delattr(PurePath, 'is_relative_to')


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


@pytest.fixture
def author(tmp_path, monkeypatch):
    # Existing generation fixtures test author/validator behavior; the new
    # model-free gate is exercised independently with real pytest and Docker.
    async def source_pass(endpoint, body):
        from test_source_check import passed_response
        return passed_response(body)
    monkeypatch.setattr('taskpilot.generation.source_check.check_remote', source_pass)
    repo = tmp_path / "repo"
    (repo / "lib").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "lib/__init__.py").write_text("value = 1\n")
    (repo / "tests/test_existing.py").write_text("def test_existing():\n    assert True\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").decode().strip()
    output = tmp_path / "output"
    output.mkdir()
    candidate = dict(draft_version=1, problem_statement_file="problem_statement.md",
        implementation_files=["lib/__init__.py"], hidden_test_files=["tests/test_taskpilot_new.py"],
        f2p_tests=["tests/test_taskpilot_new.py::test_new"],
        category="feature_request", rationale="Observable feature", requirements_coverage=[dict(
        requirement="Expose value two", tests=["tests/test_taskpilot_new.py::test_new"])])
    (output / "problem_statement.md").write_text("Expose value two.\n")
    (output / "candidate.json").write_text(json.dumps(candidate))
    (repo / "lib/__init__.py").write_text("value = 2\n")
    (repo / "tests/test_taskpilot_new.py").write_text("def test_new():\n    from lib import value\n    assert value == 2\n")
    params = dict(cwd=str(repo), artifact_directory=str(output), base_commit=base,
        allowed_implementation_roots=["lib"], allowed_new_hidden_test_pattern="tests/test_taskpilot_*.py",
        existing_test_ids=["tests/test_existing.py::test_existing"], allowed_categories=["feature_request"],
        max_artifact_bytes=1048576, max_total_artifact_bytes=4194304)
    return repo, output, params


def test_export_includes_new_hidden_file_without_mutating_index(author):
    repo, output, params = author
    index_before = (repo / ".git/index").read_bytes()
    exported = collect(params)
    files = decode_export(dict(patch_export=dict(passed=True, status="passed", output=json.dumps(exported))), params)
    assert (repo / ".git/index").read_bytes() == index_before
    clean = repo.parent / "clean"
    subprocess.run(["git", "clone", "-q", str(repo), str(clean)], check=True)
    subprocess.run(["git", "apply", "-"], input=files["hidden-tests.patch"], cwd=clean, check=True)
    baseline = subprocess.run(["python", "-m", "pytest", "-q", "tests/test_taskpilot_new.py"], cwd=clean, capture_output=True)
    assert baseline.returncode == 1
    subprocess.run(["git", "apply", "-"], input=files["implementation.patch"], cwd=clean, check=True)
    gold = subprocess.run(["python", "-m", "pytest", "-q", "tests/test_taskpilot_new.py", "tests/test_existing.py"], cwd=clean, capture_output=True)
    assert gold.returncode == 0


def test_export_without_python39_pathlib_api(author, monkeypatch):
    _, _, params = author
    with monkeypatch.context() as patch:
        simulate_pre39_pathlib(patch)
        assert collect(params)['status'] == 'exported'


@pytest.mark.parametrize("count", [1282, 2225])
def test_large_p2p_inventory_exports_via_stdin_without_argv_growth(author, count):
    import shlex
    from taskpilot.adapters.glm_hermes import export_request
    repo, _, params = author
    labels = ["case-%04d-" % i + "x" * 100 for i in range(count)]
    existing = repo / "tests/test_existing.py"
    existing.write_text("import pytest\n@pytest.mark.parametrize('label', " + repr(labels) + ")\n"
                        "def test_existing(label):\n    assert label\n")
    git(repo, "add", "tests/test_existing.py")
    git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "large inventory")
    params = dict(params, base_commit=git(repo, "rev-parse", "HEAD").decode().strip(),
                  existing_test_ids=["tests/test_existing.py::test_existing[" + label + "]" for label in labels])
    request = export_request(params)
    small = export_request(dict(params, existing_test_ids=params["existing_test_ids"][:1]))
    assert request["command"] == small["command"]
    assert len(request["stdin_data"].encode()) > 128 * 1024
    assert max(len(arg.encode()) for arg in shlex.split(request["command"])) < 4096
    before = (repo / ".git/index").read_bytes()
    raw = subprocess.check_output(shlex.split(request["command"]), input=request["stdin_data"].encode(), cwd=repo)
    exported = json.loads(raw)
    assert exported["status"] == "exported"
    files = decode_export(dict(patch_export=dict(passed=True, output=raw.decode())))
    assert json.loads(files["candidate.json"])["p2p_tests"] == params["existing_test_ids"]
    assert (repo / ".git/index").read_bytes() == before
    # A truncated pipe must fail, rather than publish a successful partial export.
    broken = subprocess.run(shlex.split(request["command"]), input=request["stdin_data"][:-10].encode(),
                            cwd=repo, capture_output=True)
    assert broken.returncode != 0


@pytest.mark.parametrize("hidden_path", ["package/tests/test_taskpilot_new.py",
    "src/package/tests/test_taskpilot_new.py", "python3/tests/test_taskpilot_new.py",
    "checks/test_taskpilot_new.py"])
def test_hidden_test_layout_survives_export_bundle_and_pytest(author, tmp_path, hidden_path):
    import shlex
    from taskpilot.generation.config import load_config
    repo, output, params = author
    original = repo / "tests/test_taskpilot_new.py"
    destination = repo / hidden_path
    destination.parent.mkdir(parents=True)
    original.rename(destination)
    path = output / "candidate.json"
    candidate = json.loads(path.read_text())
    test_id = hidden_path + "::test_new"
    candidate.update(hidden_test_files=[hidden_path], f2p_tests=[test_id])
    candidate["requirements_coverage"][0]["tests"] = [test_id]
    path.write_text(json.dumps(candidate))
    # A legacy root-tests pattern must not prevent a package's own layout.
    assert params["allowed_new_hidden_test_pattern"] == "tests/test_taskpilot_*.py"
    exported = collect(params)
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(exported))))
    config, environment, inventory, prompt = load_config(make_config(tmp_path, params))
    rendered = render_prompt(prompt, environment, inventory, config["author_environment"])
    assert '"allowed_new_hidden_test_pattern": "test_taskpilot_*.py"' in rendered["user"]
    assert "not directories" in rendered["user"]
    bundle = tmp_path / "bundle"
    task_path = build_bundle(bundle, "test-layout-task", environment, inventory, config,
                             rendered, files, {})
    package = load_task_package(bundle, task_path)
    clean = tmp_path / "clean"
    subprocess.run(["git", "clone", "-q", str(repo), str(clean)], check=True)
    subprocess.run(["git", "apply", "-"], input=files["hidden-tests.patch"], cwd=clean, check=True)
    command = package.grading["commands"]["f2p"].replace("/tmp/f2p.xml", str(tmp_path / "f2p.xml"))
    baseline = subprocess.run(shlex.split(command), cwd=clean, capture_output=True)
    assert baseline.returncode == 1, baseline.stdout + baseline.stderr
    subprocess.run(["git", "apply", "-"], input=files["implementation.patch"], cwd=clean, check=True)
    gold = subprocess.run(shlex.split(command), cwd=clean, capture_output=True)
    assert gold.returncode == 0, gold.stdout + gold.stderr


def test_export_does_not_read_source_contents_to_check_paths(author, monkeypatch):
    repo, _, params = author
    source_paths = {repo / name for name in ("lib/__init__.py", "tests/test_taskpilot_new.py")}
    original = Path.read_bytes
    def read_bytes(path):
        assert path not in source_paths
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert collect(params)["status"] == "exported"


def test_export_preserves_prepared_baseline_without_ignoring_modified_artifacts(author, monkeypatch):
    from taskpilot.generation import exporter
    repo, output, params = author
    artifact = repo/'fixture.egg-info/PKG-INFO'
    artifact.parent.mkdir()
    artifact.write_text('Name: fixture\n')
    journal = output/'preparation.json'
    journal.write_text(json.dumps(dict(status='complete', after=dict(head=params['base_commit']),
        generated_untracked={'fixture.egg-info/PKG-INFO': dict(sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(), mode=artifact.stat().st_mode & 0o777)})))
    monkeypatch.setattr(exporter, 'PREPARATION_JOURNAL', journal)
    assert collect(params)['status'] == 'exported'
    artifact.write_text('Changed\n')
    with pytest.raises(ValueError, match='Preparation artifact changed'):
        collect(params)


@pytest.mark.parametrize("change", ["latin1", "binary", "large_source", "large_metadata"])
def test_generation_export_preserves_unbounded_patch_bytes(author, tmp_path, change):
    repo, output, params = author
    if change == "latin1":
        (repo / "lib/__init__.py").write_bytes(b"# coding: latin_1\n# Caf\xe9\nvalue = 2\n")
        hidden = repo / "tests/test_taskpilot_new.py"
        hidden.write_bytes(b"# coding: latin_1\n# Caf\xe9\n" + hidden.read_bytes())
    elif change == "binary":
        candidate = json.loads((output / "candidate.json").read_text())
        candidate["implementation_files"].append("lib/data.bin")
        (output / "candidate.json").write_text(json.dumps(candidate))
        (repo / "lib/data.bin").write_bytes(b"\x00\xe9\xff\n" * 1024)
    elif change == "large_source":
        (repo / "lib/__init__.py").write_bytes(b"# large source file\n" * 500000 + b"value = 2\n")
    else:
        (output / "problem_statement.md").write_text("Expose value two.\n" * 300000)
        candidate = json.loads((output / "candidate.json").read_text())
        candidate["rationale"] = "Observable feature. " * 70000
        (output / "candidate.json").write_text(json.dumps(candidate))
    exported = collect(params)  # Old configured caps must no longer apply.
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(exported))), params)
    if change == "latin1":
        for name in ("implementation.patch", "hidden-tests.patch"):
            with pytest.raises(UnicodeDecodeError):
                files[name].decode("utf-8")
    elif change == "binary":
        assert b"GIT binary patch" in files["implementation.patch"]
    elif change == "large_source":
        assert len(files["implementation.patch"]) > 8 * 1024 * 1024
    else:
        assert len(files["problem_statement.md"]) > 4 * 1024 * 1024
        assert len(files["candidate.json"]) > 1024 * 1024
    config_path = make_config(tmp_path, params)
    from taskpilot.generation.config import load_config
    config, environment, inventory, prompt = load_config(config_path)
    bundle = tmp_path / "generated-bundle"
    path = build_bundle(bundle, "byte-task", environment, inventory, config,
                        render_prompt(prompt, environment, inventory, config["author_environment"]), files, {})
    package = load_task_package(bundle, path)
    assert (bundle / package.gold["patch"]["path"]).read_bytes() == files["implementation.patch"]
    assert (bundle / package.grading["hidden_test_patch"]["path"]).read_bytes() == files["hidden-tests.patch"]
    clean = tmp_path / "clean"
    subprocess.run(["git", "clone", "-q", str(repo), str(clean)], check=True)
    for name in ("implementation.patch", "hidden-tests.patch"):
        subprocess.run(["git", "apply", "--check", "-"], input=files[name], cwd=clean, check=True)
        subprocess.run(["git", "apply", "-"], input=files[name], cwd=clean, check=True)
    candidate = json.loads((output / "candidate.json").read_text())
    for name in candidate["implementation_files"] + candidate["hidden_test_files"]:
        assert (clean / name).read_bytes() == (repo / name).read_bytes()


def test_generation_without_legacy_caps_loads_and_exports(author, tmp_path):
    from taskpilot.generation.config import load_config
    from taskpilot.adapters.glm_hermes import payload
    _, _, params = author
    config_path = make_config(tmp_path, params)
    config = json.loads(config_path.read_text())
    for name in ("max_artifact_bytes", "max_total_artifact_bytes"):
        config["author_environment"].pop(name)
        params.pop(name)
    config_path.write_text(json.dumps(config))
    config, environment, inventory, prompt = load_config(config_path)
    rendered = render_prompt(prompt, environment, inventory, config["author_environment"])
    assert payload(config, environment, inventory, rendered, "no-caps")["tasks"][0]["patch_export"]
    assert decode_export(dict(patch_export=dict(passed=True, output=json.dumps(collect(params)))))


def test_hermes_transport_reads_response_larger_than_16_mib():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from taskpilot.adapters.glm_hermes import send
    body = dict(results=[dict(metadata=dict(messages=[dict(role="tool", content="x" * (17 * 1024 * 1024))]))])
    raw = json.dumps(body).encode()
    received = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            received.append((self.headers["X-Request-ID"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        config = dict(generation=dict(hermes_endpoint=f"http://127.0.0.1:{server.server_port}", max_time_seconds=60),
                      author_environment=dict(tool_timeout_seconds=30))
        assert asyncio.run(send(config, {"tasks": []}, "large-response")) == body
        assert received == [("large-response", {"tasks": []})]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('fault', ['repository_output', 'nested_output', 'symlink'])
def test_old_python_export_preserves_path_boundaries(author, monkeypatch, fault):
    repo, output, params = author
    if fault == 'repository_output':
        params['artifact_directory'] = str(repo)
    elif fault == 'nested_output':
        params['artifact_directory'] = str(repo/'nested-output')
        Path(params['artifact_directory']).mkdir()
    else:
        (repo/'tests/test_taskpilot_new.py').unlink()
        (repo/'tests/test_taskpilot_new.py').symlink_to(output/'problem_statement.md')
    with monkeypatch.context() as patch:
        simulate_pre39_pathlib(patch)
        with pytest.raises(ValueError):
            collect(params)


def test_old_python_export_accepts_sibling_with_common_name_prefix(author, monkeypatch):
    repo, output, params = author
    sibling = repo.with_name(repo.name + '-output'); sibling.mkdir()
    for path in output.iterdir():
        (sibling/path.name).write_bytes(path.read_bytes())
    params['artifact_directory'] = str(sibling)
    with monkeypatch.context() as patch:
        simulate_pre39_pathlib(patch)
        assert collect(params)['status'] == 'exported'
@pytest.mark.parametrize("fault", ["undeclared", "protected", "symlink", "f2p_overlap", "head", "duplicate"])
def test_export_rejects_inconsistent_candidate(author, fault):
    repo, output, params = author
    if fault == "undeclared":
        (repo / "unexpected.txt").write_text("extra")
    elif fault == "protected":
        (repo / "tests/test_existing.py").write_text("weakened")
    elif fault == "symlink":
        (repo / "tests/test_taskpilot_new.py").unlink()
        (repo / "tests/test_taskpilot_new.py").symlink_to(output / "problem_statement.md")
    elif fault == "f2p_overlap":
        params["existing_test_ids"] = ["tests/test_taskpilot_new.py::test_new"]
    elif fault == "head":
        params["base_commit"] = "0" * 40
    else:
        raw = (output / "candidate.json").read_text()
        (output / "candidate.json").write_text(raw[:-1] + ',"draft_version":1}')
    with pytest.raises(ValueError):
        collect(params)


def test_environment_projection_omits_original_answer(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "selected").mkdir(parents=True)
    row = dict(instance_id="org__lib-1", image_ref="registry/image@sha256:" + "1" * 64,
        docker_init_command="true", official=dict(repo="org/lib", base_commit="1" * 40,
        PASS_TO_PASS=["tests/test_existing.py::test_existing"], problem_statement="DO NOT LEAK",
        patch="GOLD DO NOT LEAK", test_patch="HIDDEN DO NOT LEAK", FAIL_TO_PASS=["HIDDEN TEST"]))
    (dataset / "selected/manifest.json").write_text(json.dumps(dict(selection_status="selected", tasks=[row])))
    prepare_environment(dataset, row["instance_id"], tmp_path / "environment", "test-run")
    raw = "".join(p.read_text() for p in (tmp_path / "environment").rglob("*.json"))
    assert "DO NOT LEAK" not in raw and "HIDDEN TEST" not in raw


def legacy_prompt(tmp_path, role):
    """Synthetic protocol fixture; never load retired production author prompts."""
    placeholders = {
        'initial': ('ENVIRONMENT_JSON', 'CREATION_REQUEST'),
        'refinement': ('ENVIRONMENT_JSON', 'PARENT_CONTEXT_JSON',
                       'PARENT_PROBLEM_STATEMENT', 'CALIBRATION_FEEDBACK_JSON'),
    }
    path = tmp_path / ('fixture-' + role + '.json')
    path.write_text(json.dumps(dict(prompt_version='fixture-' + role,
        system='Synthetic offline protocol fixture; no model execution.',
        user_template='\n\n'.join(name + '\n{{' + name + '}}' for name in placeholders[role]))))
    return path


def make_config(tmp_path, params):
    root = tmp_path / "environment"
    (root / "environment").mkdir(parents=True)
    inventory = dict(schema_version=1, tests=params["existing_test_ids"])
    inventory_path = root / "environment/existing-tests.json"
    inventory_path.write_text(json.dumps(inventory))
    artifact = lambda p: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    env = dict(schema_version=1, environment_id="fixture-env", revision=1, repository="https://github.com/org/lib",
        base_commit=params["base_commit"], image_ref="registry/image@sha256:" + "1" * 64, cwd="/testbed", initialization=[],
        test_runner=dict(framework="pytest", default_command="python -m pytest -rA", result_parser="pytest-junit-v1"),
        existing_tests=dict(path="environment/existing-tests.json", sha256=artifact(inventory_path)["sha256"]),
        provenance=dict(source_dataset="filtered/selected", source_instance_id="org__lib-1", preparation_run_id="fixture"))
    env_path = root / "environment/manifest.json"
    env_path.write_text(json.dumps(env))
    prompt_path = legacy_prompt(tmp_path, 'initial')
    cfg = dict(config_version=2, run_id="fixture-generation", environment_ref=artifact(env_path),
        generation=dict(model_name="glm5.3 flash", endpoint="http://10.0.0.6:8000/v1/chat/completions",
        request_model="default", hermes_endpoint="http://example.invalid", prompt_ref=artifact(prompt_path),
        sampling=dict(temperature=.7, top_p=.95, top_k=0), max_tokens=128, max_total_tokens=1024,
        max_turns=3, max_time_seconds=60, timeout_seconds=10),
        author_environment=dict(allowed_categories=["feature_request"], allowed_implementation_roots=["lib"],
        allowed_new_hidden_test_pattern="tests/test_taskpilot_*.py", cpus=1, memory_mib=4096,
        command_timeout_seconds=30, tool_timeout_seconds=30, max_artifact_bytes=1048576, max_total_artifact_bytes=4194304),
        validation=dict(endpoint="http://example.invalid", timeout_seconds=60, cpus=1, memory_mb=4096),
        execution=dict(max_inflight_tasks=2),
        target_validated_tasks=1)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path


@pytest.mark.parametrize("coverage_warning", [False, True])
def test_pipeline_discards_infra_without_retry_and_binds_generated_bundle(author, tmp_path, coverage_warning):
    _, output, params = author
    if coverage_warning:
        path = output / "candidate.json"
        candidate = json.loads(path.read_text())
        candidate["requirements_coverage"].append(dict(requirement="Extra diagnostic",
            tests=["tests/test_taskpilot_new.py::test_unselected"]))
        path.write_text(json.dumps(candidate))
    config_path = make_config(tmp_path, params)
    run_root = tmp_path / "run"
    prepare(config_path, run_root)
    exported = collect(params)
    calls, validations = [], []

    async def transport(config, body, identity):
        calls.append(identity)
        await asyncio.sleep(.01)
        if identity.endswith("0001"):
            raise ConnectionError("simulated connection failure")
        return dict(results=[dict(task_id=identity, success=True, completed=True, partial=False,
            conversations=[dict(**{"from": "gpt", "value": '<think>author reasoning</think>\n{"status":"ready_for_export"}'})],
            metadata=dict(last_model_response=dict(content='{"status":"ready_for_export"}'),
                patch_export=dict(passed=True, status="passed", output=json.dumps(exported))))])

    async def validator(folder, task_path):
        validations.append(folder.name)
        package = load_task_package(folder / "bundle", task_path)
        assert package.task["environment_ref"]["environment_id"] == "fixture-env"
        assert "gold" not in solver_row(package)["task"]
        warnings_path = folder / "bundle/generation/warnings.json"
        assert warnings_path.exists() == coverage_warning
        if coverage_warning:
            warning = json.loads(warnings_path.read_text())["warnings"][0]
            assert warning["code"] == "undeclared_requirement_tests"
            assert warning["test_ids"] == ["tests/test_taskpilot_new.py::test_unselected"]
        await asyncio.sleep(.01)
        return dict(valid=True, error=None), dict(manual_review_required=["semantic coverage"])

    summary = asyncio.run(run(config_path, run_root, transport=transport, validator=validator))
    assert summary["target_met"] and len(calls) == len(set(calls))
    assert summary["error_counts"]["infra_error"] == 1 and summary["automatic_retries"] == 0
    assert calls[0] not in validations
    assert summary["concurrency_peaks"]["generation"] == 1  # Default G=W//2.
    assert summary['teacher_admission']['peak_active'] == 1
    for candidate in summary["validated"] + summary["surplus"]:
        package = load_task_package(Path(candidate["bundle_root"]), candidate["task_path"])
        assert package.provenance["creation_kind"] == "generated"
    with pytest.raises(FileExistsError):
        asyncio.run(run(config_path, run_root, transport=transport, validator=validator))


def test_corrupted_export_digest_rejected(author):
    _, _, params = author
    exported = collect(params)
    exported["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ContractError):
        decode_export(dict(patch_export=dict(passed=True, status="passed", output=json.dumps(exported))), params)


@pytest.mark.parametrize("legacy_p2p", [None, [], ["tests/test_existing.py::wrong_name"],
                                      ["tests/test_existing.py::test_existing", "tests/test_extra.py::test_extra"]])
def test_fixed_p2p_survives_export_bundle_and_real_test_selection(author, tmp_path, legacy_p2p):
    import shlex
    from taskpilot.generation.config import load_config
    repo, output, params = author
    candidate_path = output / "candidate.json"
    candidate = json.loads(candidate_path.read_text())
    if legacy_p2p is not None:
        candidate["p2p_tests"] = legacy_p2p
    # Existing tests may be cited in requirement coverage without repeating P2P.
    candidate["requirements_coverage"].append(dict(requirement="Existing behavior stays intact",
                                                  tests=params["existing_test_ids"]))
    candidate_path.write_text(json.dumps(candidate))
    config_path = make_config(tmp_path, params)
    config, environment, inventory, prompt = load_config(config_path)
    exported = collect(params)
    files = decode_export(dict(patch_export=dict(passed=True, status="passed", output=json.dumps(exported))))
    assert json.loads(candidate_path.read_text()) == candidate  # Leave the author's file intact.
    assert json.loads(files["candidate.json"])["p2p_tests"] == params["existing_test_ids"]
    bundle = tmp_path / "bundle"
    task_path = build_bundle(bundle, "fixed-p2p-task", environment, inventory, config,
                             render_prompt(prompt, environment, inventory, config["author_environment"]), files, {})
    package = load_task_package(bundle, task_path)
    assert package.grading["p2p_tests"] == params["existing_test_ids"]
    command = package.grading["commands"]["p2p"].replace("/tmp/p2p.xml", str(tmp_path / "p2p.xml"))
    result = subprocess.run(shlex.split(command), cwd=repo, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_legacy_p2p_reference_warns_without_expanding_selected_tests(author):
    _, output, params = author
    path = output / "candidate.json"
    candidate = json.loads(path.read_text())
    candidate["p2p_tests"] = ["tests/extra.py::test_extra"]
    candidate["requirements_coverage"][0]["tests"] = candidate["p2p_tests"]
    path.write_text(json.dumps(candidate))
    exported = collect(params)
    assert exported["status"] == "exported"
    assert exported["warnings"][0]["test_ids"] == candidate["p2p_tests"]
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(exported))))
    assert json.loads(files["candidate.json"])["p2p_tests"] == params["existing_test_ids"]


def test_unselected_coverage_exports_warning_and_preserves_real_grading_selection(author, tmp_path):
    import shlex
    from taskpilot.adapters.glm_hermes import export_request
    from taskpilot.generation.config import load_config
    repo, output, params = author
    path = output / "candidate.json"
    candidate = json.loads(path.read_text())
    guard_id = "tests/test_taskpilot_new.py::test_guard"
    candidate["requirements_coverage"].append(dict(requirement="Additional guard",
        tests=[*params["existing_test_ids"], guard_id]))
    path.write_text(json.dumps(candidate))
    with (repo / "tests/test_taskpilot_new.py").open("a") as stream:
        stream.write("\ndef test_guard():\n    assert False, 'Must not be silently selected'\n")
    # Exercise the exact embedded standalone collector; stdout remains valid JSON.
    export = export_request(params)
    raw = subprocess.check_output(shlex.split(export["command"]), input=export["stdin_data"].encode(), cwd=repo)
    exported = json.loads(raw)
    assert exported["status"] == "exported"
    expected = dict(level="warning", code="undeclared_requirement_tests",
        message="Requirement coverage references tests outside selected F2P/P2P",
        requirement_index=2, requirement="Additional guard", test_ids=[guard_id])
    assert exported["warnings"] == [expected]
    files = decode_export(dict(patch_export=dict(passed=True, output=raw.decode())))
    config, environment, inventory, prompt = load_config(make_config(tmp_path, params))
    bundle = tmp_path / "bundle"
    task_path = build_bundle(bundle, "coverage-warning-task", environment, inventory, config,
        render_prompt(prompt, environment, inventory, config["author_environment"]), files, {})
    package = load_task_package(bundle, task_path)
    warning_path = bundle / "generation/warnings.json"
    document = json.loads(warning_path.read_text())
    assert document["task_id"] == "coverage-warning-task" and document["warnings"] == [expected]
    assert dict(path="generation/warnings.json", sha256=hashlib.sha256(warning_path.read_bytes()).hexdigest()) in package.provenance["records"]
    assert json.loads((bundle / "generation/candidate.json").read_text())["requirements_coverage"] == candidate["requirements_coverage"]
    assert package.grading["f2p_tests"] == candidate["f2p_tests"]
    assert package.grading["p2p_tests"] == params["existing_test_ids"]
    for group in ("f2p", "p2p"):
        command = package.grading["commands"][group].replace("/tmp/" + group + ".xml", str(tmp_path / (group + ".xml")))
        result = subprocess.run(shlex.split(command), cwd=repo, capture_output=True)
        assert result.returncode == 0, result.stdout + result.stderr
    assert guard_id not in package.grading["commands"]["f2p"]
    assert "test_guard" not in (tmp_path / "f2p.xml").read_text()


def test_generator_server_disables_retry_and_rejects_active_background(monkeypatch):
    from types import SimpleNamespace as NS
    import sys
    from taskpilot.adapters.generator_server import install
    requests, exports = [], []
    def create(**kwargs):
        requests.append(kwargs)
        return "completion"
    client = NS(max_retries=2, chat=NS(completions=NS(create=create)))
    hermes = NS(_build_config=lambda body: dict(runner="openai_tool_call", reward_mode="none", request_timeout=180),
                _openai_client=lambda config: client,
                _run_patch_export=lambda *args, **kwargs: exports.append(args) or {"passed": True})
    registry = NS(has_active_processes=lambda identity: identity == "active")
    monkeypatch.setitem(sys.modules, "tools.process_registry", NS(process_registry=registry))
    install(hermes)
    config = hermes._build_config({"max_time_seconds": 60})
    api = hermes._openai_client(config)
    assert api.max_retries == 0 and api.chat.completions.create(model="default") == "completion"
    assert 0 < requests[0]["timeout"] <= 60
    rejected = hermes._run_patch_export({}, "active", 30)
    assert json.loads(rejected["output"])["status"] == "invalid_candidate" and not exports
    assert hermes._run_patch_export({}, "complete", 30)["passed"] and len(exports) == 1


def test_time_only_generation_config_and_payload(author, tmp_path):
    from taskpilot.generation.config import load_config
    from taskpilot.adapters.glm_hermes import payload
    _, _, params = author
    path = make_config(tmp_path, params)
    document = json.loads(path.read_text())
    for field in ("max_tokens", "max_total_tokens", "max_turns"):
        document["generation"][field] = None
    path.write_text(json.dumps(document))
    settings, environment, inventory, prompt = load_config(path)
    body = payload(settings, environment, inventory,
                   render_prompt(prompt, environment, inventory, settings["author_environment"]), "teacher")
    assert all(body[field] is None for field in ("max_tokens", "max_total_tokens", "max_turns"))
    assert body["max_time_seconds"] == 60
    for invalid in (None, 0, -1, False):
        document["generation"]["max_time_seconds"] = invalid
        path.write_text(json.dumps(document))
        with pytest.raises(ContractError):
            load_config(path)


def test_generator_deadline_counts_elapsed_tool_time(monkeypatch):
    from types import SimpleNamespace as NS
    from taskpilot.adapters import generator_server
    clock, requests = [100.0], []
    monkeypatch.setattr(generator_server.time, "monotonic", lambda: clock[0])
    client = NS(max_retries=2, chat=NS(completions=NS(create=lambda **kw: requests.append(kw))))
    hermes = NS(_build_config=lambda body: dict(runner="openai_tool_call", reward_mode="none", request_timeout=600),
                _openai_client=lambda cfg: client, _run_patch_export=lambda *args, **kwargs: None)
    generator_server.install(hermes)
    config = hermes._build_config(dict(max_time_seconds=60))
    api = hermes._openai_client(config)
    assert api._trajectory_deadline == 160
    clock[0] = 145  # Wall time between requests, including tools, consumes the budget.
    api.chat.completions.create(model="default")
    assert requests[0]["timeout"] == 15 and api.max_retries == 0
    clock[0] = 160
    with pytest.raises(TimeoutError, match="episode deadline exceeded"):
        api.chat.completions.create(model="default")
    assert len(requests) == 1


@pytest.mark.parametrize("final", ['[]', '{"status":"ready_for_export","status":"ready_for_export"}', '{"status":"ready_for_export","extra":true}'])
def test_pipeline_rejects_noncanonical_final_without_validation(author, tmp_path, final):
    _, _, params = author
    config_path = make_config(tmp_path, params)
    config = json.loads(config_path.read_text())
    config['execution']['max_inflight_tasks'] = 1
    config_path.write_text(json.dumps(config))
    root = tmp_path / 'run'
    prepare(config_path, root)
    calls = []
    stop = asyncio.Event()
    async def transport(config, body, identity):
        calls.append(identity)
        stop.set()
        return dict(results=[dict(task_id=identity, success=True, completed=True, partial=False,
                    conversations=[dict(**{'from':'gpt','value':final})], metadata={})])
    async def validator(*_):
        raise AssertionError('Invalid final must not enter validation')
    summary = asyncio.run(run(config_path, root, transport=transport, validator=validator, stop_event=stop))
    assert len(calls) == 1 and summary['error_counts'] == {'invalid_task': 1}
    assert summary['automatic_retries'] == 0 and not summary['validated']


@pytest.mark.parametrize('content', ['{"status":"ready_for_export"}', 'Files and checks complete.\n{"status":"ready_for_export"}', 'Summary has ordinary {braces}.\n{\n"status": "ready_for_export"\n}'])
def test_final_status_accepts_only_terminal_unique_object(content):
    from taskpilot.generation.final import read_status
    assert read_status(content) == {'status':'ready_for_export'}


@pytest.mark.parametrize('content', ['{"status":"ready_for_export"} trailing explanation', '{"status":"unable_to_complete","reason":"x"}\n{"status":"ready_for_export"}', '{"status":"ready_for_export","status":"ready_for_export"}', '[{"status":"ready_for_export"}]', '{"status":"ready_for_export","extra":true}'])
def test_final_status_rejects_trailing_or_ambiguous_status(content):
    from taskpilot.generation.final import read_status
    with pytest.raises(ContractError):
        read_status(content)


def test_window_holds_across_validation_and_refills_without_wave_barrier(author, tmp_path):
    _, _, params = author
    path = make_config(tmp_path, params)
    config = json.loads(path.read_text())
    config['target_validated_tasks'] = 2
    path.write_text(json.dumps(config))
    output = tmp_path / 'window'
    prepare(path, output)
    exported = collect(params)

    async def exercise():
        slow_started, third_started, release_slow = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls = []
        async def transport(config, body, identity):
            calls.append(identity)
            if identity.endswith('0002'):
                await slow_started.wait()
            if identity.endswith('0003'):
                third_started.set()
            return dict(results=[dict(task_id=identity, success=True, completed=True, partial=False,
                metadata=dict(last_model_response=dict(content='Summary\n{"status":"ready_for_export"}'),
                    patch_export=dict(passed=True, status='passed', output=json.dumps(exported))))])
        async def validator(folder, task_path):
            if folder.name.endswith('0001'):
                slow_started.set()
                await release_slow.wait()
            return dict(valid=True, error=None), {}
        future = asyncio.create_task(run(path, output, transport=transport, validator=validator))
        try:
            await asyncio.wait_for(third_started.wait(), 5)
            # task-1 still owns its place in validation; only task-2's final
            # release admits task-3, without waiting for a whole wave to finish.
            while not (output / 'candidates/fixture-generation-task-0003/result.json').exists():
                await asyncio.sleep(.001)
            assert not future.done()
            assert len(calls) == 3
        finally:
            release_slow.set()
        return await future

    summary = asyncio.run(exercise())
    assert summary['window'] == dict(max_inflight_tasks=2, peak=2, final_inflight=0)
    assert summary['stop_reason'] == 'target_reached'
    assert len(summary['validated']) == 2 and len(summary['surplus']) == 1
    assert summary['generation_calls'] == 3
    events = json.loads((output / 'window-events.json').read_text())
    assert all(0 <= e['inflight'] <= 2 for e in events)
    assert sum(e['action'] == 'released' for e in events) == 3
    third = next(i for i,e in enumerate(events) if e['task_id'].endswith('0003') and e['action']=='acquired')
    second_release = next(i for i,e in enumerate(events) if e['task_id'].endswith('0002') and e['action']=='released')
    first_release = next(i for i,e in enumerate(events) if e['task_id'].endswith('0001') and e['action']=='released')
    assert second_release < third < first_release


@pytest.mark.parametrize('change', ['v1', 'old_stages', 'zero_window', 'boolean_window'])
def test_generation_rejects_legacy_limits_and_invalid_window(author, tmp_path, change):
    from taskpilot.generation.config import load_config
    _, _, params = author
    path = make_config(tmp_path, params)
    cfg = json.loads(path.read_text())
    if change == 'v1': cfg['config_version'] = 1
    if change == 'old_stages': cfg['concurrency'] = dict(generation=1, validation=1, grading=1)
    if change == 'zero_window': cfg['execution']['max_inflight_tasks'] = 0
    if change == 'boolean_window': cfg['execution']['max_inflight_tasks'] = True
    path.write_text(json.dumps(cfg))
    with pytest.raises(ContractError): load_config(path)


def test_blocking_calls_are_not_queued_in_default_executor():
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from taskpilot.async_io import run_blocking
    release = threading.Event()
    entered = threading.Event()
    count, lock = 0, threading.Lock()
    def call():
        nonlocal count
        with lock:
            count += 1
            if count == 2: entered.set()
        assert release.wait(5)
        return 'done'
    async def exercise():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        futures = [asyncio.create_task(run_blocking(call)) for _ in range(2)]
        try:
            async with asyncio.timeout(3):
                while not entered.is_set(): await asyncio.sleep(.001)
        finally:
            release.set()
        return await asyncio.gather(*futures)
    assert asyncio.run(exercise()) == ['done', 'done']


def test_cleanup_409_does_not_close_generation_or_replace_business_result(author,tmp_path,monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks,ImageError
    _,_,params=author;path=make_config(tmp_path,params)
    config=json.loads(path.read_text());config['execution']['max_inflight_tasks']=1
    config['target_validated_tasks']=1;path.write_text(json.dumps(config))
    output=tmp_path/'nonfatal-cleanup';prepare(path,output);exported=collect(params);calls=[]
    async def cleanup(self,owner):raise ImageError('HTTP Error 409: still has containers')
    monkeypatch.setattr(ImageTasks,'release',cleanup)
    async def transport(config,body,identity):
        calls.append(identity)
        if identity.endswith('0001'):raise TimeoutError('original teacher timeout')
        return dict(results=[dict(task_id=identity,success=True,completed=True,partial=False,
            metadata=dict(last_model_response=dict(content='Summary\n{"status":"ready_for_export"}'),
                patch_export=dict(passed=True,status='passed',output=json.dumps(exported))))])
    async def validator(*args):return dict(valid=True,error=None),{}
    result=asyncio.run(run(path,output,transport=transport,validator=validator))
    assert result['target_met'] and result['generation_calls']==2
    assert not result['terminal_persistence_failures']
    records=[json.loads((output/'candidates'/tid/'result.json').read_text()) for tid in calls]
    assert 'original teacher timeout' in records[0]['error']['message']
    assert records[1]['error'] is None
    assert all('409' in r['image_cleanup']['errors'][0] for r in records)


def test_terminal_write_failure_closes_admission_and_drains_existing_chains(author, tmp_path, monkeypatch):
    import taskpilot.generation.pipeline as pipeline
    _, _, params = author
    path = make_config(tmp_path, params)
    config = json.loads(path.read_text())
    config['target_validated_tasks'] = 3
    path.write_text(json.dumps(config))
    output = tmp_path / 'failed-persistence'
    prepare(path, output)
    original = pipeline.write
    def write(root, name, content):
        if name == 'result.json' and Path(root).name.endswith('0001'):
            raise OSError('terminal write failed')
        return original(root, name, content)
    monkeypatch.setattr(pipeline, 'write', write)
    calls = []
    async def transport(config, body, identity):
        calls.append(identity)
        if identity.endswith('0002'): await asyncio.sleep(.02)
        raise ConnectionError('discard, no retry')
    with pytest.raises(ContractError, match='终态证据保存失败'):
        asyncio.run(run(path, output, transport=transport))
    summary = json.loads((output / 'summary.json').read_text())
    assert len(calls) == 2 and len(set(calls)) == 2
    assert summary['stop_reason'] == 'terminal_persistence_failure'
    assert summary['window']['final_inflight'] == 0 and not summary['target_met']
    assert (output / 'candidates/fixture-generation-task-0002/result.json').is_file()


def test_complete_policy_chain_uses_one_runtime_without_round_rollout_limit(author, tmp_path, monkeypatch):
    import importlib.util
    from taskpilot.adapters.interfaces import RolloutResult
    from taskpilot.adapters.molt_runtime import MoltRuntime
    from taskpilot.generation.policy import run_policy_round
    from taskpilot.calibration import reference
    _, _, params = author
    generation_path = make_config(tmp_path, params)
    gen = json.loads(generation_path.read_text())
    spec = importlib.util.spec_from_file_location('round_fixture', Path(__file__).parents[1]/'scripts/build_offline_example.py')
    builder = importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    fixture = builder.build(tmp_path/'policy-inputs')
    config = json.loads((fixture/'dataset/calibration/effective-config.json').read_text())
    config.update(run_id=gen['run_id'])
    config['execution'].update(max_inflight_tasks=2,grading_endpoint=gen['validation']['endpoint'])
    config['admission']['target_task_count']=2
    config_path=tmp_path/'run-config.json';config_path.write_text(json.dumps(config))
    output=tmp_path/'full-round';prepare(generation_path,output)
    exported=collect(params)
    instances=[]
    class Runtime(MoltRuntime):
        def __init__(self,*args,**kwargs):
            self.output=output/'rollouts';self.calls=[];self.starts=self.closes=0;instances.append(self)
        def start(self):self.starts+=1
        def close(self):self.closes+=1
        def ensure_ready(self):pass
        async def rollout(self,request):
            self.calls.append(request)
            trace=self.output/(request.attempt_id+'.json');trace.write_text('{}')
            patch=self.output/(request.attempt_id+'.patch');patch.write_text('fake patch\n')
            return RolloutResult(trace,patch,'final',None)
    class Grader:
        def __init__(self,*args,**kwargs):pass
        async def grade(self,request):
            success=request.attempt_id.endswith('-s101')
            return dict(schema_version=1,request_id=request.request_id,attempt_id=request.attempt_id,
                task_id=request.grading['task_id'],task_revision=request.grading['task_revision'],
                grading_id=request.grading['resource_id'],grading_revision=request.grading['revision'],
                patch_sha256=request.patch['sha256'],success=success,
                tests=[dict(test_id=t,outcome='pass' if success else 'fail') for t in request.grading['f2p_tests']+request.grading['p2p_tests']],logs=[])
    monkeypatch.setattr('taskpilot.adapters.molt_runtime.MoltRuntime',Runtime)
    monkeypatch.setattr('taskpilot.adapters.http_grader.HTTPGrader',Grader)
    async def transport(config,body,identity):
        await asyncio.sleep(.001)
        return dict(results=[dict(task_id=identity,success=True,completed=True,partial=False,
            metadata=dict(last_model_response=dict(content='{"status":"ready_for_export"}'),
                patch_export=dict(passed=True,status='passed',output=json.dumps(exported))))])
    async def validator(folder,task_path):
        from taskpilot.contracts.bundle import read_json_file
        package=load_task_package(folder/'bundle',task_path)
        task_sha=read_json_file(folder/'bundle'/task_path)[1]
        identities={kind:sha for kind,_,_,sha in package.identities}
        record=dict(schema_version=1,task_id=folder.name,task_revision=1,task_sha256=task_sha,
            environment_sha256=identities['environment'],gold_sha256=identities['gold'],grading_sha256=identities['grading'],valid=True,
            baseline=dict(f2p_failed=package.grading['f2p_tests'],p2p_passed=package.grading['p2p_tests']),
            gold=dict(f2p_passed=package.grading['f2p_tests'],p2p_passed=package.grading['p2p_tests']),logs=[],error=None)
        return record,dict(manual_review_required=['semantic coverage'])
    from taskpilot.contracts import runtime as runtime_contracts
    scans = []
    check = runtime_contracts.check_environment_index
    def scan(path):
        scans.append(path)
        return check(path)
    monkeypatch.setattr(runtime_contracts, 'check_environment_index', scan)
    result=asyncio.run(run_policy_round(generation_path,config_path,output,transport=transport,validator=validator))
    assert len(scans) == 0  # No full-pool scan during startup or calibration.
    assert list(output.rglob('calibration-context.json')) == [output / 'context/calibration-context.json']
    assert len(list(output.rglob('calibration-context-ref.json'))) == len(result['validated'])
    assert len(instances)==1 and instances[0].starts==instances[0].closes==1
    expected_rollouts = 2 * len(result['validated'])
    assert expected_rollouts >= 4
    assert len(instances[0].calls) == len({r.attempt_id for r in instances[0].calls}) == expected_rollouts
    assert result['scope']=='stage3_policy_target_check_only' and result['target_met']
    assert len(result['meets_target'])==2 and result['refinement_calls']==0 and not result['admitted']
    assert result['window']['final_inflight']==0
    assert json.loads((output/'policy-metrics.json').read_text())['rollouts_dispatched']==expected_rollouts


@pytest.fixture(autouse=True)
def offline_task_images(monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks
    monkeypatch.setattr(ImageTasks, 'request', lambda *args: {})
