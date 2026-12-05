"""Strict pytest result parsing and narrow reuse of the pinned harness."""

import ast
from enum import StrEnum
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from swe_grader.policy import ResultError
from swe_grader.protocol import decode, sha


class HarnessStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    XFAIL = "XFAIL"
    ERROR = "ERROR"


def harness_function(root, relative, name, namespace):
    """Load only a verified primitive, avoiding swebench's eager package imports."""
    root = Path(root)
    manifest = decode((root / "SOURCE_MANIFEST.json").read_bytes())
    raw = (root / relative).read_bytes()
    if sha(raw) != manifest["sha256"][relative]:
        raise ResultError(f"Harness source hash mismatch: {relative}")
    tree = ast.parse(raw, filename=str(root / relative))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(root / relative), "exec"), namespace)
    return namespace[name]


def parse_harness(raw, harness_root):
    text = raw.decode("utf-8", errors="replace")
    if re.search(r"(?m)^ERROR collecting |^INTERNALERROR|Interrupted:.*error.*collection", text):
        raise ResultError("Pytest collection/execution error")
    parser = harness_function(harness_root, "swebench/harness/log_parsers/python.py", "parse_log_pytest",
                              {"TestStatus": HarnessStatus, "TestSpec": object})
    results = parser(text, None)
    mapping = {"PASSED": "pass", "FAILED": "fail", "SKIPPED": "skip", "XFAIL": "xfail", "ERROR": "error"}
    observations = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in mapping:
            test_id, status = parts[1], mapping[parts[0]]
            if test_id in observations:
                raise ResultError(f"Duplicate test observation: {test_id}")
            observations[test_id] = status
    if set(results) != set(observations) or not results:
        raise ResultError("No complete interpretable harness results")
    return observations


def parse_junit(raw, expected, *, strict=False):
    try:
        if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            raise ResultError("JUnit entities/DOCTYPE not accepted")
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ResultError(f"Invalid JUnit XML: {exc}") from exc
    cases = list(root.iter("testcase"))
    if not cases:
        raise ResultError("Zero test cases")
    if strict and len(cases) != len(expected):
        raise ResultError('Executed hidden tests differ from the complete collected inventory')
    identities = {}
    for case in cases:
        key = (case.get("classname", ""), case.get("name", ""))
        if key in identities:
            raise ResultError(f"Duplicate JUnit testcase: {key}")
        identities[key] = case
    results = {}
    for test_id in expected:
        # Parametrization IDs may themselves contain '::'. Only the hierarchy
        # before the parameter suffix separates modules/classes/test names.
        path, separator, rest = test_id.partition('::')
        hierarchy, bracket, parameter = rest.partition('[')
        parts = [path, *hierarchy.split('::')] if separator else [path]
        if bracket:
            parts[-1] += '[' + parameter
        if len(parts) < 2:
            raise ResultError(f"Invalid pytest node ID: {test_id}")
        module = parts[0].removesuffix(".py").replace("/", ".")
        key = (".".join([module, *parts[1:-1]]), parts[-1])
        case = identities.get(key)
        if case is None:
            raise ResultError(f"Missing selected JUnit testcase: {test_id}")
        skips = case.findall("skipped")
        if skips:
            outcome = "xfail" if any("xfail" in s.get("type", "").lower() or "xfail" in s.get("message", "").lower() for s in skips) else "skip"
        elif case.find("error") is not None:
            outcome = "error"
        elif case.find("failure") is not None:
            outcome = "fail"
        else:
            outcome = "pass"
        results[test_id] = outcome
    # Collection errors may coexist with valid cases; do not accept partial output.
    if any(case.find("error") is not None and "collection" in case.find("error").get("message", "").lower() for case in cases):
        raise ResultError("JUnit collection error")
    return results
