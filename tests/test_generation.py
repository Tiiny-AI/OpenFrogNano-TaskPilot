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
from round_inputs import fixture_export as collect


@pytest.mark.parametrize('field', ['max_generation_calls', 'max_rollouts', 'max_time_seconds'])
def test_removed_round_limits_are_rejected_in_generation_config(author, tmp_path, field):
    from taskpilot.generation.config import load_config
    _, _, params = author
    path = make_config(tmp_path, params)
    config = json.loads(path.read_text())
    config.setdefault('limits', {})[field] = 1
    path.write_text(json.dumps(config))
    with pytest.raises(ContractError, match='(?i)unknown field'):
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
        existing_test_ids=["tests/test_existing.py::test_existing"], allowed_categories=["feature_request"])
    return repo, output, params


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
    rendered = dict(prompt_version=prompt["prompt_version"], system="Fixture", user="Fixture")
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


def test_hermes_transport_reads_response_larger_than_16_mib():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from taskpilot.adapters.teacher_hermes import send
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
    from taskpilot import PROMPT_ROOT
    prompt_path = PROMPT_ROOT / 'issue-first-issue.json'
    cfg = dict(config_version=2, run_id="fixture-generation", environment_ref=artifact(env_path),
        generation=dict(model_name="glm5.3 flash", endpoint="http://10.0.0.6:8000/v1/chat/completions",
        request_model="default", hermes_endpoint="http://example.invalid", prompt_ref=artifact(prompt_path),
        sampling=dict(temperature=.7, top_p=.95, top_k=0), max_tokens=128, max_total_tokens=1024,
        max_turns=3, max_time_seconds=60, timeout_seconds=10),
        author_environment=dict(allowed_categories=["feature_request"], allowed_implementation_roots=["lib"],
        allowed_new_hidden_test_pattern="tests/test_taskpilot_*.py", cpus=1, memory_mib=4096,
        command_timeout_seconds=30, tool_timeout_seconds=30),
        validation=dict(endpoint="http://example.invalid", timeout_seconds=60, cpus=1, memory_mb=4096),
        execution=dict(max_inflight_tasks=2),
        target_validated_tasks=1)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    return path


def test_corrupted_export_digest_rejected(author):
    _, _, params = author
    exported = collect(params)
    exported["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ContractError):
        decode_export(dict(patch_export=dict(passed=True, status="passed", output=json.dumps(exported))))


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
    from round_inputs import teacher_body
    _, _, params = author
    path = make_config(tmp_path, params)
    document = json.loads(path.read_text())
    for field in ("max_tokens", "max_total_tokens", "max_turns"):
        document["generation"][field] = None
    path.write_text(json.dumps(document))
    settings, environment, inventory, prompt = load_config(path)
    body = teacher_body(settings, environment)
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


@pytest.fixture(autouse=True)
def offline_task_images(monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks
    monkeypatch.setattr(ImageTasks, 'request', lambda *args: {})
