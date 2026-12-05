"""Versioned wire and resource checks, with no backend dependencies."""

import hashlib
import json
import math
from pathlib import Path
import re


class ProtocolError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProtocolError("duplicate_key", f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode(raw):
    def constant(value):
        raise ProtocolError("invalid_json", f"Nonfinite JSON value: {value}")
    try:
        return json.loads(raw, object_pairs_hook=_pairs, parse_constant=constant)
    except (ValueError, UnicodeError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError("invalid_json", str(exc)) from exc


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


TEXT = dict(type="string", minLength=1, pattern=r"\S")
ID = dict(type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
SHA = dict(type="string", pattern=r"^[0-9a-f]{64}\Z")
POS = dict(type="integer", minimum=1)
ABS = dict(type="string", pattern=r"^/(?!.*(?:^|/)\.\.?(?:/|$))(?!.*//)(?!.*\\)[^\x00-\x1f\x7f]+$")
ARTIFACT = obj(path=ABS, sha256=SHA)
EXECUTION = obj(timeout_s=POS, cpus=POS, memory_mb=POS)
REQUEST = obj(
    schema_version=dict(type="integer", const=1), attempt_id=ID,
    mode=dict(type="string", enum=["baseline", "patch"]), task_id=ID, task_revision=POS,
    environment_ref=obj(environment_id=ID, revision=POS, path=ABS, sha256=SHA),
    grading_ref=obj(resource_id=ID, revision=POS, path=ABS, sha256=SHA),
    patch_ref={**ARTIFACT, "type": ["object", "null"]}, execution=EXECUTION,
)
DATASET_REQUEST = obj(
    schema_version=dict(type="integer", const=1), dataset=ID, attempt_id=ID,
    mode=dict(type="string", enum=["baseline", "patch"]), task_id=ID,
    patch_ref={**ARTIFACT, "type": ["object", "null"]}, execution=EXECUTION,
)


def is_dataset_request(request):
    return isinstance(request, dict) and "dataset" in request


def shape(value, spec, location="document"):
    actual = {dict: "object", list: "array", str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}.get(type(value))
    types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
    if actual not in types and not (actual == "integer" and "number" in types):
        raise ProtocolError("invalid_shape", f"{location}: expected {types}")
    if "const" in spec and value != spec["const"] or "enum" in spec and value not in spec["enum"]:
        raise ProtocolError("invalid_shape", f"{location}: unsupported value/version")
    if actual == "object":
        if set(spec["required"]) - value.keys() or value.keys() - spec["properties"].keys():
            raise ProtocolError("invalid_shape", f"{location}: missing/unknown fields")
        for key in value:
            shape(value[key], spec["properties"][key], f"{location}.{key}")
    elif actual == "array":
        if len(value) < spec.get("minItems", 0):
            raise ProtocolError("invalid_shape", f"{location}: empty collection")
        for i, item in enumerate(value):
            shape(item, spec["items"], f"{location}[{i}]")
        if spec.get("uniqueItems") and any(item in value[:i] for i, item in enumerate(value)):
            raise ProtocolError("invalid_shape", f"{location}: duplicate entries")
    elif actual == "string":
        if len(value) < spec.get("minLength", 0) or "pattern" in spec and not re.search(spec["pattern"], value):
            raise ProtocolError("invalid_shape", f"{location}: invalid string")
    elif actual in {"integer", "number"}:
        if not math.isfinite(value) or value < spec.get("minimum", value) or value > spec.get("maximum", value):
            raise ProtocolError("invalid_shape", f"{location}: invalid number")


def check_request(request):
    shape(request, DATASET_REQUEST if is_dataset_request(request) else REQUEST, "request")
    if (request["mode"] == "baseline") != (request["patch_ref"] is None):
        raise ProtocolError("invalid_mode", "baseline requires null patch; patch mode requires an artifact")


def resource_shapes():
    return decode(Path(__file__).with_name("resource_shapes.json").read_bytes())


def binding(request):
    if is_dataset_request(request):
        return {key: request.get(key) for key in ("attempt_id", "mode", "dataset", "task_id", "patch_ref", "execution")}
    return {key: request.get(key) for key in ("attempt_id", "mode", "task_id", "task_revision", "environment_ref", "grading_ref", "patch_ref", "execution")}


def check_job(job, request):
    if not isinstance(job, dict) or type(job.get("schema_version")) is not int or job.get("schema_version") != 1 or job.get("binding") != binding(request):
        raise ProtocolError("response_identity", "Job response identity/content does not match submitted request", 502)
    shape(job.get("job_id"), ID, "job_id")
    if job.get("state") not in {"queued", "running", "completed", "error"}:
        raise ProtocolError("response_state", "Invalid job state", 502)
    report = job.get("report")
    if job["state"] in {"completed", "error"}:
        if not isinstance(report, dict) or report.get("binding") != binding(request) or report.get("job_id") != job["job_id"]:
            raise ProtocolError("response_identity", "Invalid completed report identity", 502)
        if report.get("schema_version") != 1 or report.get("execution") != request["execution"]:
            raise ProtocolError("response_identity", "Invalid report version/budget", 502)
        if report.get("patch_sha256") != (request["patch_ref"]["sha256"] if request["patch_ref"] else None):
            raise ProtocolError("response_identity", "Patch digest does not match", 502)
        if not isinstance(report.get("logs"), list):
            raise ProtocolError("response_shape", "Missing logs", 502)
        for log in report["logs"]:
            shape(log, ARTIFACT, "log")
        if job["state"] == "error":
            if report.get("success") is not None or not isinstance(report.get("error"), dict):
                raise ProtocolError("response_shape", "Invalid error report", 502)
        elif report.get("outcome") == "solver_failure":
            from swe_grader.attribution import COLLECTION_EXCEPTIONS
            failure = report.get("failure")
            if (request["mode"] != "patch" or report.get("success") is not False
                    or report.get("tests") != [] or report.get("error") is not None
                    or not isinstance(failure, dict) or set(failure) != {"code", "message", "attribution"}
                    or failure["code"] != "solver_patch_collection"
                    or not isinstance(failure["message"], str) or not failure["message"].strip()):
                raise ProtocolError("response_shape", "Invalid solver-failure report", 502)
            proof = failure["attribution"]
            fields = {"method", "exception", "test_group", "patched_exit_code", "unpatched_exit_code",
                      "patched_log_ref", "unpatched_log_ref"}
            if (not isinstance(proof, dict) or set(proof) != fields
                    or proof["method"] != "unpatched_collection_succeeded"
                    or proof["exception"] not in COLLECTION_EXCEPTIONS
                    or proof["test_group"] not in {"f2p", "p2p"}
                    or type(proof["patched_exit_code"]) is not int or proof["patched_exit_code"] not in {2, 3, 4, 5}
                    or type(proof["unpatched_exit_code"]) is not int or proof["unpatched_exit_code"] != 0):
                raise ProtocolError("response_shape", "Invalid solver-failure attribution", 502)
            for key in ("patched_log_ref", "unpatched_log_ref"):
                shape(proof[key], ARTIFACT, key)
                if proof[key] not in report["logs"]:
                    raise ProtocolError("response_shape", "Attribution log is absent from report logs", 502)
            if proof["patched_log_ref"] == proof["unpatched_log_ref"]:
                raise ProtocolError("response_shape", "Attribution requires two distinct observations", 502)
        elif report.get("outcome") == "patch_rejected":
            if request["mode"] != "patch" or report.get("success") is not False or report.get("tests") != []:
                raise ProtocolError("response_shape", "Invalid rejected patch report", 502)
        elif report.get("outcome") == "tests_complete":
            tests = report.get("tests")
            if not isinstance(tests, list) or not tests or any(type(t) is not dict or set(t) != {"test_id", "outcome"} for t in tests):
                raise ProtocolError("response_shape", "Invalid test results", 502)
            if len({t["test_id"] for t in tests}) != len(tests) or any(t["outcome"] not in {"pass", "fail", "skip", "xfail", "error"} for t in tests):
                raise ProtocolError("response_shape", "Invalid/duplicate test outcomes", 502)
            if type(report.get("success")) is not bool or report["success"] != all(t["outcome"] == "pass" for t in tests):
                raise ProtocolError("response_shape", "Completion disagrees with test outcomes", 502)
        else:
            raise ProtocolError("response_shape", "Unsupported report outcome", 502)
