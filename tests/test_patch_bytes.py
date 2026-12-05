"""Real Git/HTTP/storage/transfer checks, with Ray and Docker boundaries replaced."""

import asyncio
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import threading
from types import SimpleNamespace as NS

import pytest

from swe_grader.client import GraderClient
from swe_grader.parsers import harness_function
from swe_grader.protocol import sha
from swe_grader.resources import ResourceLoader
from swe_grader.service import JobManager, Server, failure_report
from taskpilot.adapters.http_grader import HTTPGrader
from taskpilot.adapters.molt_runtime import MoltRuntime, export_command


@pytest.mark.parametrize("harness_transfer", [False, True], ids=["portable", "harness-transfer"])
@pytest.mark.parametrize("change", ["latin1_modify", "latin1_delete", "binary_modify", "large_modify"])
def test_patch_bytes_survive_export_runtime_http_snapshot_and_git_apply(tmp_path, change, harness_transfer):
    copier = None
    if harness_transfer:
        harness_root = Path(__file__).resolve().parents[2] / "harness/swe-harness"
        if not (harness_root / "SOURCE_MANIFEST.json").is_file():
            pytest.skip("External pinned swe-harness is not part of this checkout: " + str(harness_root))
        copier = harness_function(harness_root, "swebench/harness/docker_utils.py", "copy_to_container",
                                  dict(os=os, tarfile=tarfile, Path=Path, Container=object))
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL)

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    filename = "data.bin" if change == "binary_modify" else "implementation.py"
    original = b"\x00\xe9\xff\n" if change == "binary_modify" else b"# coding: latin_1\nvalue = 'Caf\xe9'\n"
    source = repo / filename
    source.write_bytes(original)
    git("add", ".")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD").decode("ascii").strip()
    changed = b"\x00\xff\xe8\n" if change == "binary_modify" else original.replace(b"\xe9", b"\xe8")
    if change == "large_modify":
        changed = b"# large implementation change\n" * 320000
    if change == "latin1_delete":
        source.unlink()
    else:
        source.write_bytes(changed)
    # This is the command supplied to Hermes; its stdout is JSON/base64 ASCII.
    exported_output = subprocess.check_output(["bash", "-lc", export_command(base)], cwd=repo)
    exported_output.decode("ascii")
    exported = json.loads(exported_output)
    patch = base64.b64decode(exported["patch_b64"], validate=True)
    assert sha(patch) == exported["sha256"]
    if change.startswith("latin1"):
        with pytest.raises(UnicodeDecodeError):
            patch.decode("utf-8")
    elif change == "binary_modify":
        assert b"GIT binary patch" in patch
    else:
        assert len(patch) > 8 * 1024 * 1024

    runtime = MoltRuntime({}, "http://unused-hermes", tmp_path / "rollouts", runtime_env={}, ray_address="10.0.0.3:6379", control_node="10.0.0.3", solver_nodes=["10.0.0.5"])
    attempt = runtime.output_root / "attempt-bytes"
    attempt.mkdir(parents=True)
    trace = attempt / "trace.json"
    # Preserve the actual Hermes export representation in the response envelope.
    result = dict(task_id="attempt-bytes", end_reason="final",
                  conversations=[{"from": "system", "value": "fixed system"}],
                  metadata=dict(tools=[], patch_export=dict(passed=True, output=exported_output.decode("ascii"))))
    trace.write_text(json.dumps(dict(results=[result])))

    async def remote(_):
        return str(trace)

    runtime.worker = NS(rollout=NS(remote=remote))
    rollout = asyncio.run(runtime.rollout(NS(attempt_id="attempt-bytes", request_id="request-bytes",
                                            budget=dict(max_context_tokens=8192))))
    assert rollout.patch_path.read_bytes() == patch
    assert rollout.error is None

    bundle = tmp_path / "grading-bundle"
    shutil.copytree(Path(__file__).resolve().parents[1] / "examples/bundle", bundle)

    def apply_patch(received):
        assert received == patch
        subprocess.run(["git", "apply", "--check", "-"], input=received, cwd=repo, check=True)
        subprocess.run(["git", "apply", "-"], input=received, cwd=repo, check=True)

    class LocalContainer:
        def exec_run(self, _):
            pass

        def put_archive(self, destination, data):
            assert destination == "/tmp"
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                received = archive.extractfile("implementation.patch").read()
            apply_patch(received)

    class ApplyProbe:
        calls = 0

        def cleanup_job(self, _):
            pass

        def execute(self, job_id, request, snapshot, *, stop_event=None):
            self.calls += 1
            assert snapshot.patch == patch
            assert sha(snapshot.patch) == request["patch_ref"]["sha256"]
            git("reset", "--hard", base)
            git("clean", "-fd")
            staged = tmp_path / "implementation.patch"
            staged.write_bytes(snapshot.patch)
            if harness_transfer:
                copier(LocalContainer(), staged, Path("/tmp/implementation.patch"))
            else:
                apply_patch(staged.read_bytes())
            if change == "latin1_delete":
                assert not source.exists()
            else:
                assert source.read_bytes() == changed
            # This probe checks patch application, without fabricating test outcomes.
            return failure_report(job_id, request, "probe_complete", "Byte-preserving Git application verified")

    probe = ApplyProbe()
    manager = JobManager(ResourceLoader([bundle, runtime.output_root]), probe, workers=2,
                         max_timeout_s=20, max_cpus=1, max_memory_mb=256)
    server = Server(("127.0.0.1", 0), manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = GraderClient(f"http://127.0.0.1:{server.server_port}", poll_interval_s=0.01, wait_timeout_s=5)
        grader = HTTPGrader(bundle, "tasks/task-001/r1.json", client, tmp_path / "audit",
                            dict(timeout_s=10, cpus=1, memory_mb=256))
        job = grader.execute("attempt-bytes", dict(path=str(rollout.patch_path), sha256=sha(patch)))
        assert job["report"]["error"]["code"] == "probe_complete", job
        assert probe.calls == 1
        # The probe asserted the bytes it received; the service holds the same
        # submitted request and report without re-encoding either one. The probe
        # report carries an error, so the job is terminal in the error state.
        document = manager.document(job["job_id"])
        assert document["state"] == "error"
        assert document["report"] == job["report"]
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        thread.join()
