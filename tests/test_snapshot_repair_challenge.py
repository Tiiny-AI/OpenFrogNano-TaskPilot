"""A shallow snapshot must not masquerade as a deep ownership repair."""
import json
import os
from pathlib import Path
import subprocess
import sys

from taskpilot.contracts import load_task_package
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from taskpilot.generation.environments import encoded
from round_inputs import fixture_export as collect
from taskpilot.generation.repair_challenges import replay
from swe_grader.parsers import parse_junit
from test_generation import author, git, make_config
from test_repair_challenges import ClientDouble, EXECUTION, HIDDEN, CONTROL, ORIGINAL


def test_deep_ownership_boundary_rejects_shallow_repairs_and_accepts_distinct_algorithm(author, tmp_path):
    repo, output, parameters = author
    git(repo, 'reset', '--hard', parameters['base_commit'])
    git(repo, 'clean', '-fd')
    source = repo/'lib/__init__.py'
    source.write_text('def snapshot(data):\n    return data.copy()\n')
    git(repo, 'add', 'lib/__init__.py')
    git(repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'shallow base')
    parameters = dict(parameters, base_commit=git(repo, 'rev-parse', 'HEAD').decode().strip())
    source.write_text('import copy\n\ndef snapshot(data):\n    return copy.deepcopy(data)\n')
    (repo/'tests/test_taskpilot_new.py').write_text(
        'def test_new():\n'
        '    from lib import snapshot\n'
        '    original = {"nested": {"items": [{"x": 1}]}}\n'
        '    result = snapshot(original)\n'
        '    result["nested"]["items"][0]["x"] = 99\n'
        '    assert original["nested"]["items"][0]["x"] == 1\n'
        '\ndef test_control():\n'
        '    from lib import snapshot\n'
        '    assert snapshot({"x": 1}) == {"x": 1}\n')
    candidate = json.loads((output/'candidate.json').read_text())
    candidate.update(rationale='Nested ownership is an explicit behavioral contract.',
        requirements_coverage=[dict(requirement='A nested JSON-like snapshot is independent.', tests=[HIDDEN, CONTROL])])
    (output/'candidate.json').write_bytes(encoded(candidate))
    (output/'problem_statement.md').write_text('Return an independent snapshot of nested JSON-like dictionaries and lists.\n')
    config, environment, inventory, _ = load_config(make_config(tmp_path, parameters))
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(collect(parameters)))))
    root = tmp_path/'ownership-bundle'
    task_path = build_bundle(root, 'ownership-task', environment, inventory, config,
        dict(prompt_version='fixture', system='fixture', user='fixture'), files, {})
    package = load_task_package(root, task_path)
    grading_path = root/package.task['grading_ref']['path']
    grading_path.write_bytes(encoded(dict(package.grading, authored_tests=[HIDDEN, CONTROL],
        hidden_test_files=['tests/test_taskpilot_new.py'], f2p_tests=[HIDDEN], p2p_tests=[ORIGINAL, CONTROL])))
    before = grading_path.read_bytes()
    variants = {
        'wrong-1': 'def snapshot(data):\n    return dict(data)\n',
        'wrong-2': 'def snapshot(data):\n    return {k: (v.copy() if isinstance(v, dict) else v) for k, v in data.items()}\n',
        'correct-1': 'import pickle\n\ndef snapshot(data):\n    return pickle.loads(pickle.dumps(data))\n',
    }
    patches = {}
    for name, code in variants.items():
        source.write_text(code)
        patches[name+'.patch'] = git(repo, 'diff', '--binary', '--', 'lib/__init__.py')
    challenges = [dict(id=name, kind='correct' if name == 'correct-1' else 'incorrect',
        patch_file=name+'.patch', requirement_ids=['current-ownership-contract'],
        explanation='Nested mutation, not top-level shape, defines independent ownership.', test_ids=[HIDDEN])
        for name in variants]

    class LocalExecution(ClientDouble):
        def evaluate(self, request):
            job = super().evaluate(request)
            snapshot = self.snapshots[-1]
            checkout = tmp_path/('ownership-execution-'+str(len(self.requests)))
            subprocess.run(['git', 'clone', '-q', '--shared', str(repo), str(checkout)], check=True, capture_output=True)
            git(checkout, 'reset', '--hard', snapshot.environment['base_commit'])
            for raw in (snapshot.patch, snapshot.hidden_patch):
                subprocess.run(['git', 'apply', '--binary', '-'], cwd=checkout, input=raw, check=True, capture_output=True)
            selected = snapshot.grading['f2p_tests'] + snapshot.grading['p2p_tests']
            xml = checkout/'results.xml'
            process = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                *selected, '--junitxml='+str(xml)], cwd=checkout, capture_output=True, timeout=30,
                env=dict(os.environ, PYTHONPATH=str(checkout), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                         PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0'))
            assert process.returncode in (0, 1), process.stderr + process.stdout
            results = parse_junit(xml.read_bytes(), selected, strict=True)
            job['report'].update(tests=[dict(test_id=t, outcome=results[t]) for t in selected],
                                 success=all(v == 'pass' for v in results.values()))
            return job

    result = replay(root, task_path, challenges, patches, root/'ownership-replay',
        'http://never-called.invalid', EXECUTION, client=LocalExecution(root))
    assert result['decision'] == 'supported'
    assert all(result['variants'][name]['witnessed_failed_test_ids'] == [HIDDEN] for name in ('wrong-1', 'wrong-2'))
    assert result['variants']['correct-1']['failed_test_ids'] == []
    assert grading_path.read_bytes() == before
