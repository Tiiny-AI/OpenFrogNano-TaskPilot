"""Bounded execution in fresh Docker containers; hidden assets are copied only here."""

import logging
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import tempfile
import time
import tarfile

from swe_grader.parsers import harness_function, parse_harness, parse_junit
from swe_grader.attribution import collection_command, collection_exception
from swe_grader.policy import ResultError, judge_completion
from swe_grader.protocol import binding, encode, sha, is_dataset_request
from swe_grader.preparation import JOURNAL, journal_command


logger = logging.getLogger(__name__)


def _docker_shell_request(cwd, name, script):
    if "\x00" in script:
        raise ValueError("embedded null byte")
    # Read to EOF before evaluating: tests must not consume the script's stdin.
    bootstrap = '_swe_grader_script=$(cat) || exit; eval "$_swe_grader_script"'
    return (["docker", "exec", "-i", "-w", cwd, name, "bash", "-lc", bootstrap],
            script.encode("utf-8"))


def selected_test_paths(grading):
    return tuple(dict.fromkeys(test_id.split("::", 1)[0]
                               for group in ("f2p_tests", "p2p_tests", "hidden_test_files")
                               for test_id in grading.get(group, ())))


def test_directory(path):
    parts = path.split("/")
    for index, part in enumerate(parts[:-1]):
        if part in {"tests", "test"}:
            return "/".join(parts[:index + 1])
    return None


def within_path(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def test_protection_paths(grading, configured, tracked_paths=()):
    paths = list(dict.fromkeys(configured))
    selected = selected_test_paths(grading)
    selected_set = set(selected)
    # Packaging controls the installation step; restore authoritative versions
    # before any project code is installed (including solver-added root files).
    for path in ('setup.py', 'setup.cfg', 'pyproject.toml', 'Pipfile', 'Pipfile.lock', 'poetry.lock'):
        if path not in paths:
            paths.append(path)
    for path in (*tracked_paths, *selected):
        if (Path(path).name.startswith('requirements') and path.endswith('.txt')
                or Path(path).name.startswith('environment') and path.endswith(('.yml', '.yaml'))):
            if path not in paths:
                paths.append(path)
        directory = test_directory(path)
        if directory and not any(within_path(directory, root) for root in paths):
            paths.append(directory)
        if directory or path in selected_set:
            # Pytest loads fixtures from each ancestor, even outside the test
            # directory. Include absent paths too so solver-added fixtures are
            # removed before collecting the authoritative tests.
            for parent in Path(path).parents:
                fixture = str(parent / 'conftest.py')
                if not any(within_path(fixture, root) for root in paths):
                    paths.append(fixture)
    # Unusual layouts remain executable, with the selected files protected.
    for path in selected:
        if not any(within_path(path, root) for root in paths):
            paths.append(path)
    return tuple(paths)


def restore_test_command(path):
    # Git pathspecs must also treat test filenames containing glob syntax literally.
    quoted = shlex.quote(":(literal)" + path)
    return (f"if git ls-files --error-unmatch -- {quoted} >/dev/null 2>&1; then "
            f"git restore --source=HEAD --staged --worktree -- {quoted}; fi\n"
            f"git clean -fd -- {quoted}")


class ExecutionError(RuntimeError):
    def __init__(self, code, message, *, category="infra_error", retryable=False):
        super().__init__(message)
        self.code, self.category, self.retryable = code, category, retryable


def pytest_execution_category(raw, *, has_patch):
    # Python reports indentation failures with their subclass names, not with
    # the literal SyntaxError name. Do not attribute a baseline failure to a solver.
    syntax = re.search(rb"(?m)^(?:E\s+)?(?:SyntaxError|IndentationError|TabError):", raw)
    return "protocol_failure" if has_patch and syntax else "unclassified"


PIP_MIRROR_ENVIRONMENT = (
    ("PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("PIP_DEFAULT_TIMEOUT", "120"),
    ("PIP_RETRIES", "5"),
    ("PIP_DISABLE_PIP_VERSION_CHECK", "1"),
)


class DockerExecutor:
    def __init__(self, output_root, local_root, harness_root, *, max_log_bytes=8*1024*1024,
                 protected_paths=("tests", "pytest.ini", "setup.cfg", "tox.ini", "pyproject.toml", "conftest.py"),
                 container_network="bridge", cleanup_timeout_s=120):
        if container_network not in ("bridge", "none"):
            raise ValueError("container_network must be bridge or none")
        self.output_root, self.local_root, self.harness_root = map(Path, (output_root, local_root, harness_root))
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.max_log_bytes, self.protected_paths = max_log_bytes, tuple(protected_paths)
        self.container_network = container_network
        if cleanup_timeout_s <= 0:
            raise ValueError('cleanup_timeout_s must be positive')
        self.cleanup_timeout_s = cleanup_timeout_s

    def container_create_args(self, name, image_ref, execution):
        args = ["docker", "create", "--pull=never", "--name", name,
                "--label", "swe-grader.job=" + name.removeprefix("swe-grader-"),
                "--network", self.container_network, "--cpus", str(execution["cpus"]),
                "--memory", f"{execution['memory_mb']}m", "--pids-limit", "512", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges"]
        # Package builds run with build isolation inside the grading container;
        # point pip at the reachable mirror and give the download a realistic
        # timeout instead of relying on the default PyPI CDN. Prepared images
        # keep their --no-index commands, where the index setting is inert.
        for key, value in PIP_MIRROR_ENVIRONMENT:
            args += ["-e", f"{key}={value}"]
        args += ["--entrypoint", "bash", image_ref, "-lc", "sleep infinity"]
        return args

    def orphan_job_ids(self):
        # Containers labelled by an earlier service that no longer owns this node.
        listed = subprocess.run(["docker", "ps", "-a", "--filter", "label=swe-grader.job",
                                 "--format", "{{.Label \"swe-grader.job\"}}"], capture_output=True, timeout=60)
        if listed.returncode:
            raise ExecutionError('docker_list_failed', listed.stderr.decode(errors='replace')[-2000:])
        return [value for value in listed.stdout.decode(errors='replace').split() if value]

    def cleanup_job(self, job_id, *, deadline=None):
        name = "swe-grader-" + job_id
        deadline = min(deadline, time.monotonic() + self.cleanup_timeout_s) if deadline is not None else time.monotonic() + self.cleanup_timeout_s
        last_error = 'Container remains'
        while time.monotonic() < deadline:
            try:
                removed = subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                                         timeout=min(60, max(0.1, deadline-time.monotonic())))
                last_error = removed.stderr.decode(errors='replace')[-2000:]
            except subprocess.TimeoutExpired:
                last_error = 'Docker removal timed out'
            # A timed-out removal can have succeeded, and an "already in
            # progress" removal can finish without a second delete request.
            while time.monotonic() < deadline:
                try:
                    checked = subprocess.run(["docker", "ps", "-a", "--filter", "name=^/"+name+"$", "--format", "{{.Names}}"],
                                             capture_output=True, timeout=min(10, max(0.1, deadline-time.monotonic())))
                    if checked.returncode == 0 and not checked.stdout.strip():
                        return
                    if checked.returncode:
                        last_error = checked.stderr.decode(errors='replace')[-2000:]
                        break
                except subprocess.TimeoutExpired:
                    last_error = 'Docker cleanup verification timed out'
                    break
                time.sleep(min(1, max(0, deadline-time.monotonic())))
        raise ExecutionError('cleanup_error', 'Could not confirm grading container cleanup: ' + last_error,
                             category='infra_error', retryable=False)

    def validate(self, snapshot):
        if os.environ.get("SWE_SANDBOX_WORKFLOW"):
            from swe_sandbox.consumer import ready_for_grader
            ready_for_grader(snapshot.environment)
        from swe_grader.protocol import ProtocolError
        for path in selected_test_paths(snapshot.grading):
            if (not path or path.startswith("/") or "\\" in path
                    or any(part in {"", ".", "..", ".git"} for part in path.split("/"))
                    or any(ord(char) < 32 or ord(char) == 127 for char in path)):
                raise ProtocolError("test_path", "Selected test path must be a safe repository-relative path", 422)
            if not test_directory(path) and not any(within_path(path, root) for root in self.protected_paths):
                logger.warning("Selected test path %s is outside configured authoritative paths; "
                               "continuing with per-file protection", path)

    def execute(self, job_id, request, snapshot, *, stop_event=None, _cleanup_deadline=None):
        directory = self.output_root / job_id
        directory.mkdir(parents=True, exist_ok=True)
        name = "swe-grader-" + job_id
        started = time.time()
        deadline = time.monotonic() + request["execution"]["timeout_s"]
        logs, steps = [], []
        report = dict(schema_version=1, job_id=job_id, binding=binding(request), execution=request["execution"],
                      patch_sha256=request["patch_ref"]["sha256"] if request["patch_ref"] else None,
                      success=None, outcome="execution_error", tests=[], error=None, logs=logs,
                      started_at=started, ended_at=None, container_name=name)

        def check_stopped():
            if stop_event is not None and stop_event.is_set():
                raise ExecutionError("service_interrupted", "Service stopped this execution", retryable=True)

        def run(args, *, allowed=(0,), label="step", operation_deadline=None, stdin_data=None):
            limit = min(deadline, operation_deadline) if operation_deadline is not None else deadline
            check_stopped()
            if time.monotonic() >= limit:
                raise ExecutionError("execution_timeout", "Execution deadline exceeded", retryable=True)
            log = directory / f"{len(logs):02d}-{label}.log"
            # Child stdout goes to local storage. A shared-FUSE reader can see
            # only a prefix immediately after child exit; never hash that view.
            local_log = stage / log.name
            with local_log.open("wb") as stream:
                pending = memoryview(stdin_data or b"")
                proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                        stdin=subprocess.PIPE if stdin_data is not None else None)
                try:
                    if stdin_data is not None:
                        os.set_blocking(proc.stdin.fileno(), False)
                    while proc.poll() is None:
                        check_stopped()
                        if time.monotonic() >= limit:
                            raise ExecutionError("execution_timeout", "Execution deadline exceeded", retryable=True)
                        if local_log.stat().st_size > self.max_log_bytes:
                            raise ExecutionError("log_limit", "Execution log size limit exceeded")
                        if pending:
                            # Keep cancellation/deadline/log checks live even if
                            # Docker stops reading. Writable pipes wake promptly.
                            if select.select([], [proc.stdin], [], 0.05)[1]:
                                try:
                                    sent = os.write(proc.stdin.fileno(), pending)
                                except BlockingIOError:
                                    continue
                                except BrokenPipeError as exc:
                                    raise ExecutionError("stdin_transfer", "Process closed script input early") from exc
                                pending = pending[sent:]
                                if not pending:
                                    proc.stdin.close()
                        else:
                            if stdin_data is not None and not proc.stdin.closed:
                                proc.stdin.close()
                            time.sleep(0.05)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=5)
                    if stdin_data is not None and not proc.stdin.closed:
                        proc.stdin.close()
                    stream.flush()
                    raw = local_log.read_bytes()
                    log.write_bytes(raw)
                    if log.read_bytes() != raw:
                        raise ExecutionError("log_publication", "Archived execution log differs from local bytes")
                    logs.append(dict(path=str(log.resolve()), sha256=sha(raw)))
                    steps.append(dict(label=label, returncode=proc.returncode))
                if pending:
                    raise ExecutionError("stdin_transfer", "Process exited before reading the complete script")
            check_stopped()
            raw = local_log.read_bytes()
            if len(raw) > self.max_log_bytes:
                raise ExecutionError("log_limit", "Execution log size limit exceeded")
            if proc.returncode not in allowed:
                raise ExecutionError(label + "_failed", raw.decode(errors="replace")[-2000:])
            return raw, proc.returncode

        env, grading = snapshot.environment, snapshot.grading
        prepared = None
        if os.environ.get("SWE_SANDBOX_WORKFLOW"):
            from swe_sandbox.consumer import ready_for_grader
            prepared = ready_for_grader(env)
        elif is_dataset_request(request):
            from swe_sandbox.offline_train import for_grader
            prepared, fallback_reason = for_grader(env)
            if fallback_reason:
                report['prepared_environment'] = dict(mode='original', fallback_reason=fallback_reason)
        if prepared is not None:
            report["prepared_environment"] = dict(key=prepared[0]["key"], image_id=prepared[0]["image_id"],
                                                  source_image_ref=env["image_ref"])
        cwd = env["cwd"]
        def shell(command, label, allowed=(0,), *, initialized=True, operation_deadline=None):
            prefix = "set -e\n" + ("source /tmp/swe-grader-env.sh\n" if initialized else "")
            args, stdin_data = _docker_shell_request(cwd, name, prefix + command)
            return run(args, stdin_data=stdin_data, allowed=allowed, label=label,
                       operation_deadline=operation_deadline)

        def attribute_collection(raw, code, command, group):
            exception = collection_exception(raw)
            control = collection_command(command)
            if snapshot.patch is None or exception is None or control is None:
                return None
            if report.get('preparation', {}).get('native_artifacts'):
                # Rebuild the baseline in a genuinely fresh container; an
                # ignored .so from patched code must not survive git reset.
                from copy import deepcopy
                from swe_grader.resources import Snapshot
                remaining = int(deadline - time.monotonic())
                if remaining <= 0:
                    return None
                control_request = deepcopy(request)
                control_request.update(mode='baseline', patch_ref=None,
                                       attempt_id=request['attempt_id'] + '-control')
                control_request['execution']['timeout_s'] = remaining
                control_grading = deepcopy(grading)
                control_grading['commands'][group] = control
                # Run this group first. A collect-only JUnit may have zero
                # cases; the exit code and log, not a score, are the evidence.
                if group == 'p2p':
                    control_grading['commands']['f2p'] = control
                    control_grading['f2p_tests'] = list(grading['p2p_tests'])
                patched_log = dict(logs[-1])
                diagnostic = self.execute(job_id + '-control', control_request,
                    Snapshot(env, control_grading, snapshot.inventory, snapshot.hidden_patch, None),
                    stop_event=stop_event, _cleanup_deadline=deadline)
                logs.extend(diagnostic['logs'])
                report['attribution_control'] = dict(container=diagnostic['container_name'], preparation=diagnostic.get('preparation'), error=diagnostic.get('error'))
                baseline_code = next((s['returncode'] for s in diagnostic.get('steps', []) if s['label'] == 'f2p-test'), None)
                unpatched = next((l for l in diagnostic['logs'] if l['path'].endswith('-f2p-test.log')), None)
                if baseline_code != 0 or unpatched is None or diagnostic.get('cleanup_error'):
                    return None
                return dict(method='unpatched_collection_succeeded', exception=exception,
                    test_group=group, patched_exit_code=code, unpatched_exit_code=0,
                    patched_log_ref=patched_log, unpatched_log_ref=unpatched)
            patched_log = dict(logs[-1])
            limit = min(deadline, time.monotonic() + 30)
            try:
                # This fresh grading container is no longer used for scoring:
                # remove the implementation patch, reapply exactly the same
                # frozen tests, and collect under the captured test environment.
                shell("git reset --hard " + shlex.quote(env["base_commit"]) +
                      "\ngit clean -fd", "attribution-reset", initialized=False, operation_deadline=limit)
                prepare_environment(operation_deadline=limit, label='attribution-prepare')
                shell('git apply /tmp/hidden.patch', 'attribution-hidden', operation_deadline=limit)
                _, baseline_code = shell(control, "attribution-collect", (0, 1, 2, 3, 4, 5),
                                         operation_deadline=limit)
            except ExecutionError as exc:
                if exc.code == "service_interrupted":
                    raise
                report["attribution_error"] = dict(code=exc.code, message=str(exc))
                return None
            if baseline_code != 0:
                return None
            return dict(method="unpatched_collection_succeeded", exception=exception,
                        test_group=group, patched_exit_code=code, unpatched_exit_code=baseline_code,
                        patched_log_ref=patched_log, unpatched_log_ref=dict(logs[-1]))

        def prepare_environment(*, operation_deadline=None, label='environment-prepare'):
            if prepared is None:
                init = '\n'.join(step['command'] for step in env['initialization'])
            else:
                from swe_sandbox.post_patch import offline_post_patch_steps
                init = '\n'.join(offline_post_patch_steps(prepared[2]['post_patch_steps']))
            # Restore the base journal before starting a new, patched-source
            # journal. Base-only session probes must not run against patched code.
            activation = ('rm -f -- ' + JOURNAL if prepared is None else
                          'source /opt/frognano-prepared/environment.sh\n'
                          'cp /opt/frognano-prepared/preparation.json ' + JOURNAL)
            # A generic wrapper also guards legacy/custom initialization commands.
            command = (activation + '\n' + journal_command('begin') + '\n' + init +
                       '\n' + journal_command('finish') + '\nexport -p > /tmp/swe-grader-env.sh')
            try:
                shell(command, label, initialized=False, operation_deadline=operation_deadline)
            except ExecutionError as exc:
                if exc.code == 'service_interrupted':
                    raise
                code = 'environment_prepare_timeout' if exc.code == 'execution_timeout' else 'environment_prepare_failed'
                try:
                    raw, _ = shell('cat ' + JOURNAL, label + '-failure-journal', initialized=False,
                                   operation_deadline=operation_deadline)
                    import json
                    detail = json.loads(raw)
                    report['preparation'] = detail
                    if detail.get('status') == 'source_modified':
                        code = 'environment_prepare_modified_source'
                except Exception:
                    pass
                raise ExecutionError(code, str(exc), category='infra_error', retryable=False) from exc
            raw, _ = shell('cat ' + JOURNAL, label + '-journal', operation_deadline=operation_deadline)
            import json
            detail = json.loads(raw)
            if detail['status'] != 'complete':
                raise ExecutionError('environment_prepare_modified_source', 'Preparation changed the working tree', category='infra_error', retryable=False)
            report['preparation'] = detail

        try:
            with tempfile.TemporaryDirectory(prefix=job_id + "-", dir=self.local_root) as stage:
                stage = Path(stage)
                # No implicit pulls; image must already be present by digest.
                budget = request["execution"]
                execution_image = prepared[0]['image_id'] if prepared else env['image_ref']
                run(["docker", "image", "inspect", execution_image], label="image")
                run(self.container_create_args(name, execution_image, budget), label="create")
                run(["docker", "start", name], label="start")
                shell(("" if prepared else "git reset --hard " + shlex.quote(env["base_commit"]) + "\ngit clean -fd\n") +
                      "git rev-parse HEAD\ngit diff --exit-code\ngit diff --cached --exit-code",
                      "initialize", initialized=False)
                head, _ = shell("git rev-parse HEAD", "base", initialized=False)
                if head.decode().strip() != env["base_commit"]:
                    raise ExecutionError("base_mismatch", "Working tree HEAD differs from requested base")
                # Discover package tests from the clean baseline, before a solver
                # patch can rename/delete them or create a new tests directory.
                tracked, _ = shell("git ls-files -z", "test-paths", initialized=False)
                protected_paths = test_protection_paths(
                    grading, self.protected_paths, tracked.decode().rstrip("\x00").split("\x00"))
                # Reuse the fixed harness's verified file-transfer primitive, without importing its full CLI.
                import docker
                from docker.models.containers import Container
                copier = harness_function(self.harness_root, "swebench/harness/docker_utils.py", "copy_to_container",
                                          dict(os=os, tarfile=tarfile, Path=Path, Container=Container))
                client = docker.from_env(timeout=min(10, max(1, deadline-time.monotonic())))
                try:
                    check_stopped()
                    container = client.containers.get(name)
                    for filename, raw in (("hidden.patch", snapshot.hidden_patch), ("implementation.patch", snapshot.patch)):
                        if raw is not None:
                            check_stopped()
                            src = stage / filename
                            src.write_bytes(raw)
                            copier(container, src, Path("/tmp") / filename)
                            check_stopped()
                finally:
                    client.close()
                if snapshot.patch is not None:
                    _, code = shell("git apply --check /tmp/implementation.patch", "patch-check", (0, 1, 128), initialized=False)
                    if code:
                        report.update(success=False, outcome="patch_rejected")
                        return report
                    shell("git apply /tmp/implementation.patch", "patch-apply", initialized=False)
                # Restore baseline tests/config, including deleted paths and untracked additions beneath them.
                for protected in protected_paths:
                    shell(restore_test_command(protected), "restore-tests", initialized=False)
                prepare_environment()
                _, code = shell("git apply --check /tmp/hidden.patch", "hidden-check", (0, 1, 128))
                if code:
                    raise ExecutionError("hidden_patch_invalid", "Frozen hidden tests cannot be applied", category="invalid_task")
                touched, _ = shell("git apply --numstat /tmp/hidden.patch", "hidden-paths")
                directories = [p for p in protected_paths if p.rsplit("/", 1)[-1] in {"tests", "test"}
                               or p in self.protected_paths and "." not in p]
                hidden_paths = set()
                for line in touched.decode().splitlines():
                    parts = line.split("\t", 2)
                    path = parts[2] if len(parts) == 3 else ""
                    if not path or not (path in selected_test_paths(grading)
                                        or any(within_path(path, selected) for selected in directories)):
                        raise ExecutionError("hidden_patch_scope", "Hidden patch must only change authoritative test directories", category="invalid_task")
                    hidden_paths.add(path)
                expected_hidden_files = grading.get('hidden_test_files')
                if expected_hidden_files is None and 'authored_tests' in grading:
                    expected_hidden_files = {t.split('::')[0] for t in grading['authored_tests']}
                if expected_hidden_files is not None and hidden_paths != set(expected_hidden_files):
                    raise ExecutionError('authored_inventory', 'Every hidden patch file must be represented in the authored inventory',
                                         category='invalid_task')
                shell("git apply /tmp/hidden.patch", "hidden-apply")
                authored = None
                if 'hidden_test_files' in grading or 'authored_tests' in grading:
                    from swe_grader.authored_tests import collection_command as authored_collection, check_collection
                    import json
                    inventory_path = '/tmp/swe-grader-authored-inventory.json'
                    shell('rm -f -- ' + inventory_path, 'authored-clear')
                    raw, code = shell(authored_collection(grading.get('hidden_test_files', grading.get('authored_tests')), inventory_path),
                                      'authored-collect', (0, 1, 2, 3, 4, 5))
                    if code:
                        files = dict.fromkeys(t.split('::')[0] for t in grading.get('hidden_test_files', grading.get('authored_tests')))
                        control = 'python -m pytest -q --junitxml=/tmp/swe-grader-authored-control.xml ' + ' '.join(shlex.quote(p) for p in files)
                        attribution = attribute_collection(raw, code, control, 'f2p')
                        if attribution is not None:
                            report.update(success=False, outcome='solver_failure', tests=[], error=None,
                                failure=dict(code='solver_patch_collection',
                                    message='Implementation patch broke complete hidden-test collection',
                                    attribution=attribution))
                            return report
                        raise ExecutionError('authored_collection', 'Cannot collect all authored tests', category='unclassified')
                    inventory_raw, _ = shell('cat ' + inventory_path, 'authored-inventory')
                    try:
                        authored = check_collection(grading, json.loads(inventory_raw))
                    except ValueError as exc:
                        raise ExecutionError('authored_inventory', str(exc), category='unclassified') from exc
                combined = {}
                for group in ("f2p", "p2p"):
                    command, expected = grading["commands"][group], grading[group + "_tests"]
                    if 'hidden_test_files' in grading:
                        expected = authored if group == 'f2p' else [t for t in expected if t not in set(authored)]
                    xml_path = None
                    if grading["result_parser"] == "pytest-junit-v1":
                        tokens = shlex.split(command)
                        for i, token in enumerate(tokens):
                            if token.startswith("--junitxml="):
                                xml_path = token.split("=", 1)[1]
                            elif token == "--junitxml" and i+1 < len(tokens):
                                xml_path = tokens[i+1]
                        if not xml_path or not xml_path.startswith("/tmp/") or ".." in Path(xml_path).parts:
                            raise ExecutionError("junit_path", "JUnit commands must specify an absolute /tmp report", category="invalid_task")
                        shell("rm -f -- " + shlex.quote(xml_path), group + "-clear")
                    raw, code = shell(command, group + "-test", (0, 1, 2, 3, 4, 5))
                    if b"XPASS" in raw:
                        raise ExecutionError("unexpected_xpass", "Unexpected-pass results are not explicit passed tests", category="invalid_task")
                    if code not in (0, 1):
                        attribution = attribute_collection(raw, code, command, group)
                        if attribution is not None:
                            report.update(success=False, outcome="solver_failure", tests=[], error=None,
                                          failure=dict(code="solver_patch_collection",
                                                       message=f"Implementation patch caused {attribution['exception']} during {group} collection",
                                                       attribution=attribution))
                            return report
                        category = pytest_execution_category(raw, has_patch=snapshot.patch is not None)
                        raise ExecutionError("test_execution", f"Pytest {group} exited {code}; see test log", category=category)
                    try:
                        if xml_path:
                            target = stage / (group + ".xml")
                            run(["docker", "cp", name + ":" + xml_path, str(target)], label=group + "-xml-copy")
                            xml_raw = target.read_bytes()
                            if len(xml_raw) > self.max_log_bytes:
                                raise ResultError("JUnit XML exceeds limit")
                            persisted = directory / (group + ".xml")
                            persisted.write_bytes(xml_raw)
                            logs.append(dict(path=str(persisted.resolve()), sha256=sha(xml_raw)))
                            results = parse_junit(xml_raw, expected, strict=('hidden_test_files' in grading and group == 'f2p'))
                        else:
                            results = parse_harness(raw, self.harness_root)
                        missing = set(expected) - results.keys()
                        if missing:
                            raise ResultError(f"Missing selected tests: {sorted(missing)}")
                        combined.update({test_id: results[test_id] for test_id in expected})
                    except ResultError as exc:
                        raise ExecutionError("test_results", str(exc), category="unclassified") from exc
                completion = judge_completion(f2p_tests=(authored if authored is not None and "authored_tests" not in grading else grading["f2p_tests"]), p2p_tests=grading["p2p_tests"], results=combined)
                report.update(success=completion.success, outcome="tests_complete",
                              tests=[dict(test_id=test_id, outcome=outcome) for test_id, outcome in completion.tests])
        except Exception as exc:
            if not isinstance(exc, ExecutionError):
                exc = ExecutionError("backend_error", str(exc), retryable=False)
            report["error"] = dict(code=exc.code, message=str(exc) or exc.code, category=exc.category, retryable=exc.retryable)
        finally:
            report['execution_ended_at'] = time.time()
            # Preserve the business verdict for diagnosis. Cleanup errors retain
            # their existing top-level error semantics and caller reward policy.
            report['grading_result'] = {key: report.get(key) for key in ('success', 'outcome', 'error')}
            report['cleanup_started_at'] = time.time()
            try:
                if _cleanup_deadline is None:
                    self.cleanup_job(job_id)
                else:
                    self.cleanup_job(job_id, deadline=_cleanup_deadline)
                report["cleanup_error"] = None
            except Exception as exc:
                report["cleanup_error"] = str(exc)
                report.update(success=None, outcome="execution_error", error=dict(code="cleanup_error", message=str(exc), category="infra_error", retryable=False))
            report["ended_at"] = time.time()
            report['cleanup_ended_at'] = report['ended_at']
            report["steps"] = steps
            (directory / "report.json").write_bytes(encode(report))
        return report
