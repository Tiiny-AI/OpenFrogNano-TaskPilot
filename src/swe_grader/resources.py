"""Freeze allowed bundle resources before submitting an execution."""

from dataclasses import dataclass
from pathlib import Path
import re

from swe_grader.protocol import ProtocolError, check_request, decode, is_dataset_request, resource_shapes, sha, shape


@dataclass(frozen=True)
class Snapshot:
    environment: dict
    grading: dict
    inventory: dict | None
    hidden_patch: bytes
    patch: bytes | None


class ResourceLoader:
    def __init__(self, roots=(), max_file_bytes=8 * 1024 * 1024, *, scopes=(), datasets=None, patch_roots=()):
        self.roots = tuple(Path(root).resolve(strict=True) for root in roots)
        if any(not root.is_dir() for root in self.roots):
            raise ValueError("Configure existing bundle roots")
        self.max_file_bytes = max_file_bytes
        self.root_set = frozenset(self.roots)
        self.scopes = []
        for scope in scopes:
            if (not isinstance(scope, dict) or set(scope) != {'root', 'run_id', 'layout', 'max_revisions'}
                    or not isinstance(scope['run_id'], str)
                    or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', scope['run_id'])
                    or scope['layout'] not in ('taskpilot_round', 'taskpilot_generation')
                    or type(scope['max_revisions']) is not int or scope['max_revisions'] < 1
                    or scope['layout'] == 'taskpilot_generation' and scope['max_revisions'] != 1
                    or not isinstance(scope['root'], str) or not Path(scope['root']).is_absolute()):
                raise ValueError('Invalid TaskPilot resource scope')
            anchor = Path(scope['root']).resolve(strict=True)
            if not anchor.is_dir():
                raise ValueError('Resource scope anchor must be an existing directory')
            self.scopes.append(dict(scope, root=anchor))
        self.dataset_loader = None
        if datasets:
            from swe_grader.datasets import DatasetResourceLoader
            self.dataset_loader = DatasetResourceLoader(datasets, patch_roots)
        if not self.roots and not self.scopes and self.dataset_loader is None:
            raise ValueError('Configure bundle roots, TaskPilot resource scopes or datasets')

    def _scope_bundle(self, path, identity):
        """Parse the exact run layout; never glob or enumerate candidate dirs."""
        for scope in self.scopes:
            if not path.is_relative_to(scope['root']):
                continue
            parts = path.relative_to(scope['root']).parts
            prefix = scope['run_id'] + '-task-'
            task = parts[0] if parts else ''
            number = task.removeprefix(prefix)
            if (not task.startswith(prefix) or not re.fullmatch(r'(?:[0-9]{4}|[1-9][0-9]{4,})', number)
                    or number == '0000'):
                raise ProtocolError('resource_path', 'Invalid run task directory', 403)
            revision = 1
            if scope['layout'] == 'taskpilot_generation':
                suffix = ('bundle',)
            elif len(parts) > 1 and parts[1] == 'initial':
                suffix = ('initial', 'bundle')
            else:
                revision_text = parts[2] if len(parts) > 2 else ''
                digits = revision_text.removeprefix('r')
                if (not re.fullmatch(r'r[1-9][0-9]*', revision_text)
                        or len(digits) > len(str(scope['max_revisions']))
                        or not 2 <= int(digits) <= scope['max_revisions']):
                    raise ProtocolError('resource_path', 'Invalid task revision directory', 403)
                revision = int(digits)
                suffix = ('revisions', revision_text, 'bundle')
            end = 1 + len(suffix)
            if tuple(parts[1:end]) != suffix or len(parts) <= end:
                raise ProtocolError('resource_path', 'Resource is outside a bundle', 403)
            if identity is not None and identity != (task, revision):
                raise ProtocolError('resource_identity', 'Bundle path differs from task/revision', 422)
            bundle = scope['root'].joinpath(task, *suffix)
            # A task/revision directory may not be replaced by a symlink, even
            # to another allowed bundle. Do not cache this check across reads.
            if bundle.resolve(strict=True) != bundle:
                raise ProtocolError('resource_path', 'Bundle directory symlink is not allowed', 403)
            return bundle
        return None

    def read(self, path, digest=None, *, root=None, patch=False, identity=None):
        try:
            lexical = Path(path)
            if not lexical.is_absolute() or '..' in lexical.parts:
                raise ProtocolError('resource_path', 'Require an absolute path without traversal', 403)
            scoped = self._scope_bundle(lexical, identity)
            resolved = lexical.resolve(strict=True)
            # The production pool has thousands of allowed roots. Walk the
            # resolved file's ancestors, preserving the deepest bundle anchor.
            matches = ([scoped] if scoped is not None else
                       [p for p in resolved.parents if p in self.root_set]) if root is None else [root]
            if not matches or root is not None and not resolved.is_relative_to(root) or not resolved.is_file():
                raise ProtocolError("resource_path", "Resource outside allowed bundle roots", 403)
            anchor = max(matches, key=lambda p: len(p.parts))
            if not resolved.is_relative_to(anchor):
                raise ProtocolError('resource_path', 'Resource outside allowed bundle roots', 403)
            with resolved.open("rb") as stream:
                # Patches are byte artifacts, not bounded JSON metadata.
                raw = stream.read() if patch else stream.read(self.max_file_bytes + 1)
            if not patch and len(raw) > self.max_file_bytes:
                raise ProtocolError("resource_size", "Resource exceeds size limit", 413)
            if digest is not None and sha(raw) != digest:
                raise ProtocolError("resource_hash", "Resource digest mismatch", 422)
            return raw, anchor
        except (OSError, RuntimeError) as exc:
            raise ProtocolError("resource_unavailable", str(exc), 503) from exc

    def load(self, request):
        check_request(request)
        if is_dataset_request(request):
            if self.dataset_loader is None:
                raise ProtocolError('dataset_unavailable', 'No datasets configured', 404)
            return self.dataset_loader.load(request)
        shapes = resource_shapes()
        er, gr = request["environment_ref"], request["grading_ref"]
        identity = (request['task_id'], request['task_revision'])
        env_raw, env_root = self.read(er["path"], er["sha256"], identity=identity)
        grading_raw, grading_root = self.read(gr["path"], gr["sha256"], identity=identity)
        env, grading = decode(env_raw), decode(grading_raw)
        shape(env, shapes["environment"], "environment")
        shape(grading, shapes["grading"], "grading")
        if (env["environment_id"], env["revision"]) != (er["environment_id"], er["revision"]) or (
            grading["resource_id"], grading["revision"], grading["task_id"], grading["task_revision"], grading["environment_id"], grading["environment_revision"]
        ) != (gr["resource_id"], gr["revision"], request["task_id"], request["task_revision"], er["environment_id"], er["revision"]):
            raise ProtocolError("resource_identity", "Task/environment/grading identity mismatch", 422)
        if grading["result_parser"] != env["test_runner"]["result_parser"] or grading["result_parser"] not in {"pytest-junit-v1", "pytest-harness-v1"}:
            raise ProtocolError("result_parser", "Mismatched or unsupported parser", 422)
        if set(grading["f2p_tests"]) & set(grading["p2p_tests"]):
            raise ProtocolError("test_selection", "F2P and P2P overlap", 422)
        ref = env["existing_tests"]
        inv_raw, _ = self.read(env_root / ref["path"], ref["sha256"], root=env_root, identity=identity)
        inventory = decode(inv_raw)
        shape(inventory, shapes["existing-tests"], "existing-tests")
        from swe_grader.authored_tests import check_selection
        check_selection(grading, inventory['tests'])
        ref = grading["hidden_test_patch"]
        hidden, _ = self.read(grading_root / ref["path"], ref["sha256"], root=grading_root, patch=True, identity=identity)
        patch = None
        if request["patch_ref"] is not None:
            ref = request["patch_ref"]
            patch, _ = self.read(ref["path"], ref["sha256"], patch=True, identity=identity)
        return Snapshot(env, grading, inventory, hidden, patch)
