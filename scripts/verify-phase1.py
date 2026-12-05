#!/usr/bin/env python3
"""Run bounded real-container stage-1 acceptance through the HTTP API."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

from swe_grader.client import ClientError, GraderClient
from taskpilot.adapters.http_grader import HTTPGrader
from taskpilot.adapters.interfaces import AdapterError, GradeRequest
from taskpilot.contracts.bundle import read_json_file, solver_row
from taskpilot.validation.executable import ExecutableValidator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--label", default="initial")
    args = parser.parse_args()
    root = args.run_root.resolve()
    output = root / ("acceptance" if args.label == "initial" else "acceptance-" + args.label)
    output.mkdir(exist_ok=False)
    prefix = "accept-" + args.label + "-"
    checks = {}
    def save(name, value):
        (output/(name+".json")).write_text(json.dumps(value, indent=2)+"\n")
    def grader(variant, timeout=120):
        return HTTPGrader(root/"bundle", f"tasks/manual-munch-pick-{variant}/r1.json",
            GraderClient(args.endpoint, wait_timeout_s=300, poll_interval_s=0.2), output/(variant+"-http"),
            dict(timeout_s=timeout, cpus=2, memory_mb=4096))
    for variant in ("valid", "unapplicable-gold", "gold-regression", "skip", "xfail", "zero", "missing", "broken-test"):
        record, detail = ExecutableValidator(grader(variant)).validate_sync(prefix+variant)
        assert record["valid"] == (variant == "valid"), (variant, record["error"])
        save(variant, dict(validation=record, executions=detail))
        checks[variant] = dict(passed=True, valid=record["valid"], error=record["error"])
        print(variant+": passed", flush=True)
    current = grader("valid")
    second, detail = ExecutableValidator(current).validate_sync(prefix+"valid-repeat")
    assert second["valid"]
    first = json.loads((output/"valid.json").read_text())
    assert {j["job_id"] for j in first["executions"]["jobs"].values()}.isdisjoint({j["job_id"] for j in detail["jobs"].values()})
    save("valid-repeat", dict(validation=second, executions=detail))
    checks["fresh-repeat"] = dict(passed=True)
    patch = current.gold_artifact()
    attempt = prefix+"solver-good"
    request = GradeRequest("accept-grade-1", attempt, current.package.grading, current.package.environment, patch)
    result = asyncio.run(current.grade(request))
    assert result["success"]
    save("grade-record", result)
    job = current.execute(attempt, patch)
    checks["submission"] = dict(passed=True, job_id=job["job_id"])
    for filename, expected in (("solver-only-test-tampering.patch", False), ("solver-test-tampering.patch", True), ("solver-regression-test-tampering.patch", False)):
        path = root/"bundle"/filename
        artifact = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        test = current.execute(prefix+filename.removesuffix(".patch"), artifact)
        assert test["state"] == "completed", test["report"]["error"]
        assert test["report"]["success"] == expected
        if "regression" in filename:
            assert any(t["outcome"] == "fail" and t["test_id"] in current.package.grading["p2p_tests"] for t in test["report"]["tests"])
        save(filename, test)
        checks[filename] = dict(passed=True)
        print(filename+": passed", flush=True)
    syntax = root/"bundle/solver-syntax-error.patch"
    rejected = current.execute(prefix+"solver-syntax", dict(path=str(syntax), sha256=hashlib.sha256(syntax.read_bytes()).hexdigest()))
    assert rejected["state"] == "error" and rejected["report"]["error"]["category"] == "protocol_failure"
    save("syntax-error", rejected)
    checks["patch-caused-collection-error"] = dict(passed=True)
    for field, value in (("sha256", "0"*64), ("revision", 999)):
        body = current.request(prefix+"wrong-"+field, patch)
        body["grading_ref"][field] = value
        try:
            current.client.evaluate(body)
            raise AssertionError("Invalid resource request accepted")
        except ClientError as exc:
            checks["reject-"+field] = dict(passed=True, code=exc.code)
    timed = grader("valid", timeout=1).execute(prefix+"timeout", patch)
    assert timed["state"] == "error" and timed["report"]["error"]["category"] == "infra_error"
    assert timed["report"]["error"]["code"] == "execution_timeout"
    save("execution-timeout", timed)
    checks["execution-timeout"] = dict(passed=True)
    visible = solver_row(current.package)
    save("solver-input", visible)
    assert not any(key in visible["task"] for key in ("gold_patch_ref", "grading_ref", "provenance_ref"))
    name = "swe-grader-isolation-" + uuid.uuid4().hex[:12]
    hidden_path = str(root/"bundle"/current.package.grading["hidden_test_patch"]["path"])
    command = "test ! -e " + hidden_path + " && test ! -e /testbed/tests/test_taskpilot_pick.py && test ! -e /tmp/implementation.patch && test ! -e /tmp/hidden.patch"
    process = subprocess.run(["docker", "run", "--rm", "--name", name, "--network", "none", "--cpus", "1", "--memory", "1g",
                              "--entrypoint", "bash", visible["task"]["docker_image"], "-lc", command], capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr.decode()
    checks["solver-resource-isolation"] = dict(passed=True, container=name, mounts=[], hermes_session_verified=False)
    save("summary", dict(checks=checks, all_passed=True, manual_review=dict(
        gold_modifies_only_implementation=True, gold_disables_no_tests=True,
        hidden_covers=["requested order", "missing keys", "duplicates", "empty selection", "new object", "shared values", "source unchanged"],
        p2p_covers=["existing attribute access", "existing dict update"])))
    print(f"{len(checks)} acceptance checks passed: {output/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
