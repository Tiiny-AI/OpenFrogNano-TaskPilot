"""Versioned environment identities; never connect to Docker at import time."""

import hashlib
import json
import re
from pathlib import PurePosixPath


class PreparationError(RuntimeError):
    pass


def session_script(spec):
    import shlex
    # Hermes mounts /tmp as tmpfs. Committed metadata must live outside it.
    return ("set -e\ncd -- " + shlex.quote(spec['cwd']) + "\n"
            "cp /opt/frognano-prepared/preparation.json /tmp/taskpilot-environment-preparation.json\n"
            "source /opt/frognano-prepared/environment.sh\n"
            "git update-ref refs/frognano/image-base " + shlex.quote(spec['base_commit']) + "\n" +
            "\n".join(spec["session_start"]))


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def resolve_spec(value):
    """Return a canonical recipe, rejecting unversioned or ambiguous preparation."""
    if not isinstance(value, dict):
        raise PreparationError("Preparation spec must be an object")
    required = {"source_image_ref", "base_commit", "prepare_steps", "session_start", "post_patch_steps"}
    optional = {"schema_version", "cwd", "platform", "git_policy", "filesystem_policy",
                "prepare_timeout_s", "cpus", "memory_mb", "eval_install_steps", "source_layout",
                "git_pack_threads", "git_pack_memory_mb"}
    if not required <= value.keys() or value.keys() - required - optional:
        raise PreparationError("Invalid preparation spec fields")
    if value.get("schema_version", 1) != 1:
        raise PreparationError("Unsupported preparation spec version")
    ref, base = value["source_image_ref"], value["base_commit"]
    if not isinstance(ref, str) or not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref):
        raise PreparationError("Require a pinned source image digest")
    if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}", base):
        raise PreparationError("Require an original full base commit")
    cwd = value.get("cwd", "/testbed")
    if not isinstance(cwd, str) or not cwd.startswith("/") or cwd == "/" or ".." in PurePosixPath(cwd).parts:
        raise PreparationError("Unsafe repository cwd")
    spec = dict(schema_version=1, source_image_ref=ref, base_commit=base, cwd=cwd,
                platform=value.get("platform", "linux/amd64"))
    if spec["platform"] != "linux/amd64":
        raise PreparationError("Only qualified linux/amd64 images are supported")
    spec['source_layout'] = value.get('source_layout', 'native')
    if spec['source_layout'] not in ('native', 'flatten-v1'):
        raise PreparationError('Unqualified source layout')
    for key in ("prepare_steps", "session_start", "post_patch_steps", "eval_install_steps"):
        steps = value.get(key, [])
        if not isinstance(steps, list) or any(not isinstance(s, str) or not s.strip() or "\x00" in s for s in steps):
            raise PreparationError(key + " must be an explicit list of commands")
        spec[key] = list(steps)
    # No arbitrary tags, submodule fetching, or recursive deletion policy by default.
    spec["git_policy"] = value.get("git_policy", {"version": 1, "tags": "none", "nested": "reject"})
    policy = spec['git_policy']
    if (not isinstance(policy, dict) or set(policy) != {'version','tags','nested'}
            or policy['version'] != 1):
        raise PreparationError("Unqualified Git policy")
    tags = policy['tags']
    if tags != 'none':
        if (not isinstance(tags, dict) or not tags or any(
                not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._+-]{0,63}', name)
                or not re.search(r'\d', name) or not isinstance(commit, str)
                or not re.fullmatch(r'[0-9a-f]{40}', commit) for name,commit in tags.items())):
            raise PreparationError('Version tags require explicit safe names and ancestor commit IDs')
    nested = policy['nested']
    if nested != 'reject':
        if (not isinstance(nested, list) or not nested or any(
                not isinstance(p, str) or p.startswith('/') or not p or not PurePosixPath(p).parts or p != str(PurePosixPath(p)) or
                any(part in ('.git','..') for part in PurePosixPath(p).parts) for p in nested)
                or len(set(nested)) != len(nested)):
            raise PreparationError('Nested Git removal requires explicit repository-relative directories')
    spec["filesystem_policy"] = value.get("filesystem_policy", {"version": 1, "remove": []})
    fs = spec["filesystem_policy"]
    if not isinstance(fs, dict) or set(fs) != {"version", "remove"} or fs["version"] != 1 or not isinstance(fs["remove"], list):
        raise PreparationError("Invalid filesystem policy")
    for path in fs["remove"]:
        if (not isinstance(path, str) or path.startswith("/") or ".." in PurePosixPath(path).parts
                or not path or ".git" in PurePosixPath(path).parts):
            raise PreparationError("Unsafe cleanup path")
    for key, default in (("prepare_timeout_s", 900), ("cpus", 3), ("memory_mb", 16384)):
        v = value.get(key, default)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise PreparationError("Invalid " + key)
        spec[key] = v
    for key, default in (("git_pack_threads", min(3, spec["cpus"])), ("git_pack_memory_mb", 512)):
        v = value.get(key, default)
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise PreparationError("Invalid " + key)
        spec[key] = v
    if spec["git_pack_threads"] > spec["cpus"]:
        raise PreparationError("Git pack threads exceed preparation CPU quota")
    if (spec["git_pack_threads"] + 1) * spec["git_pack_memory_mb"] >= spec["memory_mb"]:
        raise PreparationError("Git pack window/cache budget leaves no container memory headroom")
    # Source fingerprints automatically invalidate caches after preparation code changes.
    from pathlib import Path
    root = Path(__file__).parent
    fingerprint = hashlib.sha256(b"".join((root / n).read_bytes()
                                for n in ("spec.py", "git_history.py", "docker.py", "source_layout.py")) +
                                (root.parent / 'swe_grader/preparation.py').read_bytes()).hexdigest()
    identity = dict(schema_version=1, source_image_digest=ref.rsplit("@", 1)[1],
                    base_commit=base, cwd=cwd, platform=spec["platform"], source_layout=spec['source_layout'],
                    recipe_sha256=digest({k: spec[k] for k in ("prepare_steps", "session_start", "post_patch_steps", "eval_install_steps")}),
                    git_policy_sha256=digest(spec["git_policy"]),
                    filesystem_policy_sha256=digest(fs), preparer_fingerprint=fingerprint)
    return dict(spec=spec, identity=identity, key=digest(identity))
